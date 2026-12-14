"""Aplica revisiones completas de LabelMe al inventario automático de 2023."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from functools import cache
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
from rasterio.windows import Window
import shapely

from paneles_solares.datos.anotaciones import excluida, leer_anotacion
from paneles_solares.datos.inventario import CAPA_REVISION, area_en_edificios, leer_inventario
from paneles_solares.geografia.catastro import relacionar
from paneles_solares.rutas import (
    EDIFICIOS_CATASTRO, PNOA, RAIZ, bloquear_ejecucion, huella_archivo, ruta_proyecto, ruta_registrada,
)


ANIO = 2023
CRS = "EPSG:25830"
POOL = ruta_proyecto("data/pool")
LIMITES = ["xmin", "ymin", "xmax", "ymax"]
CAMPOS_REVISION = ["tile_id", "estado", "anotacion_sha256", "mascara", "geometry"]


def partes_poligonales(geometria):
    """Descarta los contactos lineales y conserva los componentes con área."""
    if geometria.geom_type == "Polygon":
        if geometria.area > 0:
            yield geometria
    elif hasattr(geometria, "geoms"):
        for parte in geometria.geoms:
            yield from partes_poligonales(parte)


def georreferencia(fila, ortofotos, hojas, recursos):
    """Recupera la transformación nativa de la imagen revisada."""
    if fila.crs or any(getattr(fila, campo) != "" for campo in LIMITES):
        limites = tuple(float(getattr(fila, campo)) for campo in LIMITES)
        if (fila.crs != CRS or not np.isfinite(limites).all()
                or limites[0] >= limites[2] or limites[1] >= limites[3]):
            raise ValueError(f"Georreferencia inválida en {fila.tile_id}")
        return shapely.box(*limites), from_bounds(*limites, int(fila.ancho), int(fila.alto))
    if not fila.tif or Path(fila.tif).name != fila.tif:
        raise ValueError(f"Falta la ortofoto de referencia en {fila.tile_id}")
    if fila.tif not in hojas:
        hojas[fila.tif] = recursos.enter_context(rasterio.open(ortofotos / fila.tif))
    hoja = hojas[fila.tif]
    ventana = Window(int(fila.columna), int(fila.fila), int(fila.ancho), int(fila.alto))
    if (hoja.crs != CRS or min(ventana.col_off, ventana.row_off) < 0
            or ventana.col_off + ventana.width > hoja.width
            or ventana.row_off + ventana.height > hoja.height):
        raise ValueError(f"Ventana incompatible con el TIFF en {fila.tile_id}")
    return shapely.box(*hoja.window_bounds(ventana)), hoja.window_transform(ventana)


def cargar_revisiones(pool, ortofotos):
    """Selecciona solo máscaras válidas que LabelMe marca como revisadas."""
    filas = pd.read_csv(pool / "manifest.csv", keep_default_na=False, dtype=str)
    # Las filas de las primeras rondas omitían el año de las ortofotos de 2023.
    anios = pd.to_numeric(filas.anio.replace("", str(ANIO)))
    filas = filas.loc[anios.eq(ANIO) & filas.estado.eq("valida")].copy()
    if filas.tile_id.duplicated().any():
        raise ValueError("El pool contiene identificadores repetidos para 2023")
    filas["revision_nueva"] = filas.origen.eq("preetiquetado_unet")
    filas["positiva"] = filas.tipo.eq("positiva")
    filas = filas.sort_values(["revision_nueva", "positiva", "tile_id"], ascending=[False, False, True])
    registros = []
    with ExitStack() as recursos:
        hojas = {}
        for fila in filas.itertuples(index=False):
            if not fila.tile_id or Path(fila.tile_id).name != fila.tile_id:
                raise ValueError(f"Identificador de anotación inválido: {fila.tile_id}")
            ruta = pool / "annotations" / f"{fila.tile_id}.json"
            datos = leer_anotacion(ruta)
            if excluida(datos) or (datos.get("flags") or {}).get("revisada") is not True:
                continue
            if ((int(fila.ancho), int(fila.alto)) != (datos["imageWidth"], datos["imageHeight"])
                    or min(datos["imageWidth"], datos["imageHeight"]) <= 0
                    or fila.tipo not in ("positiva", "negativa")
                    or bool(datos["shapes"]) != fila.positiva):
                raise ValueError(f"La anotación revisada y el manifiesto difieren: {fila.tile_id}")
            ventana, afine = georreferencia(fila, ortofotos, hojas, recursos)
            formas = [shapely.make_valid(shapely.Polygon([afine * p for p in forma["points"]]))
                      for forma in datos["shapes"]]
            mascara = shapely.union_all([parte for forma in formas for parte in partes_poligonales(forma)])
            if fila.positiva and mascara.is_empty:
                raise ValueError(f"La anotación positiva carece de área: {fila.tile_id}")
            registros.append({
                "tile_id": fila.tile_id, "estado": "positiva" if fila.positiva else "ausente",
                "anotacion_sha256": huella_archivo(ruta), "mascara": mascara, "geometry": ventana,
            })
    return gpd.GeoDataFrame(registros, columns=CAMPOS_REVISION, crs=CRS)


def corregir(detecciones, cobertura, revisiones):
    """Sustituye solo el área revisada y conserva las partes exteriores de U-Net."""
    lado = 4096

    @cache
    def cobertura_local(xmin, ymin, xmax, ymax):
        # Los bloques se comparten entre recortes cercanos. El margen sitúa el
        # corte rápido fuera de todos los recortes que usan el mismo bloque.
        local = shapely.clip_by_rect(
            cobertura, xmin * lado - 1, ymin * lado - 1, xmax * lado + 1, ymax * lado + 1,
        )
        if local.is_valid:
            shapely.prepare(local)
            return local
        return None

    ventanas = revisiones.geometry.to_numpy()
    indice = shapely.STRtree(ventanas)
    shapely.prepare(cobertura)
    marcos, manuales = [], []
    for i, fila in enumerate(revisiones.itertuples(index=False)):
        if i and i % 2000 == 0:
            print(f"Recortes comprobados: {i}/{len(revisiones)}", flush=True)
        ventana = fila.geometry
        if not cobertura.covers(ventana):
            xmin, ymin, xmax, ymax = ventana.bounds
            local = cobertura_local(floor(xmin / lado), floor(ymin / lado),
                                    floor(xmax / lado) + 1, floor(ymax / lado) + 1)
            if local is None:
                local = shapely.clip_by_rect(cobertura, xmin - 1, ymin - 1, xmax + 1, ymax + 1)
                if not local.is_valid:
                    local = cobertura
            if not local.covers(ventana):
                ventana = ventana.intersection(local)
        if ventana.is_empty:
            continue
        anteriores = indice.query(ventana, predicate="intersects")
        zona = shapely.union_all(list(partes_poligonales(
            ventana.difference(shapely.union_all(ventanas[anteriores[anteriores < i]])),
        )))
        if zona.is_empty:
            continue
        marcos.append({"tile_id": fila.tile_id, "estado": fila.estado,
                       "anotacion_sha256": fila.anotacion_sha256, "geometry": zona})
        for parte in partes_poligonales(fila.mascara.intersection(zona)):
            huella = hashlib.sha256(fila.tile_id.encode() + parte.normalize().wkb).hexdigest()[:24]
            manuales.append({"id_deteccion": f"manual_{huella}", "tile_id": fila.tile_id,
                             "anio": ANIO, "area_m2": parte.area, "origen_deteccion": "manual",
                             "geometry": parte})
    campos = ["tile_id", "estado", "anotacion_sha256", "geometry"]
    cobertura_manual = gpd.GeoDataFrame(marcos, columns=campos, crs=CRS)
    indice_manual = cobertura_manual.sindex
    automaticas = detecciones[["id_deteccion", "tile_id", "anio", "area_m2", "geometry"]]
    salida = []
    for fila in automaticas.to_dict("records"):
        forma = fila["geometry"]
        posiciones = indice_manual.query(forma, predicate="intersects")
        if len(posiciones):
            forma = forma.difference(cobertura_manual.geometry.iloc[posiciones].union_all())
        if forma.equals(fila["geometry"]):
            salida.append({**fila, "origen_deteccion": "unet"})
            continue
        for parte in partes_poligonales(forma):
            huella = hashlib.sha256(fila["id_deteccion"].encode() + parte.normalize().wkb).hexdigest()[:24]
            salida.append({**fila, "id_deteccion": f"fv_{huella}", "origen_deteccion": "unet",
                           "area_m2": parte.area, "geometry": parte})
    campos_huellas = [*automaticas.columns, "origen_deteccion"]
    return gpd.GeoDataFrame(salida + manuales, columns=campos_huellas, crs=CRS), cobertura_manual


def guardar_contexto(detecciones, catastro, salida):
    """Regenera los vínculos cartográficos a partir de las huellas corregidas."""
    for capa, identificador in (("edificios", "id_edificio"), ("parcelas", "id_parcela")):
        entidades = gpd.read_file(catastro, layer=capa, columns=[identificador], bbox=tuple(detecciones.total_bounds))
        relaciones = relacionar(detecciones, entidades, "id_deteccion", identificador)
        relaciones.to_csv(salida / f"detecciones_{capa}.csv", index=False)
        if capa == "edificios":
            detecciones["area_en_edificios_m2"] = area_en_edificios(detecciones, entidades)


def ejecutar(archivo, pool, ortofotos, salida):
    if salida == RAIZ / "runs" or not salida.is_relative_to(RAIZ / "runs"):
        raise ValueError("La fusión necesita una salida dentro de runs/")
    with bloquear_ejecucion(salida), bloquear_ejecucion(pool):
        if salida.exists():
            raise FileExistsError(salida)
        huella = huella_archivo(archivo)
        detecciones, _, cobertura, registro = leer_inventario(archivo, ANIO)
        if "revision_manual" in registro:
            raise ValueError("Usa el GeoPackage automático como entrada de la fusión")
        print("Leyendo las revisiones confirmadas…", flush=True)
        revisiones = cargar_revisiones(pool, ortofotos)
        print(f"Aplicando {len(revisiones)} recortes a {len(detecciones)} huellas automáticas…", flush=True)
        fusion, marcos = corregir(detecciones, cobertura, revisiones)
        if marcos.empty or fusion.empty:
            raise ValueError("La fusión necesita recortes revisados dentro de la cobertura y huellas con área")
        catastro = ruta_proyecto(registro.get("catastro", EDIFICIOS_CATASTRO))
        if registro.get("catastro_sha256") and huella_archivo(catastro) != registro["catastro_sha256"]:
            raise ValueError("El catastro difiere del usado durante la inferencia")
        if huella_archivo(archivo) != huella:
            raise ValueError("El inventario automático cambió durante la fusión")
        revision = {
            "inventario_automatico": ruta_registrada(archivo), "inventario_automatico_sha256": huella,
            "manifiesto": ruta_registrada(pool / "manifest.csv"),
            "manifiesto_sha256": huella_archivo(pool / "manifest.csv"),
            "recortes": len(marcos), "recortes_ausentes": int(marcos.estado.eq("ausente").sum()),
            "cobertura_m2": float(marcos.area.sum()),
            "area_manual_m2": float(fusion.loc[fusion.origen_deteccion.eq("manual"), "area_m2"].sum()),
            "prioridad_en_solapes": "Revisiones nuevas, después positivas y finalmente orden por tile_id",
        }
        ficha = {**registro, "componentes": len(fusion), "area_m2": float(fusion.area.sum()),
                 "revision_manual": revision}
        print("Guardando el inventario corregido y sus vínculos catastrales…", flush=True)
        with TemporaryDirectory(dir=salida.parent) as temporal:
            preparada = Path(temporal) / salida.name
            preparada.mkdir()
            gpkg = preparada / "detecciones.gpkg"
            guardar_contexto(fusion, catastro, preparada)
            fusion.to_file(gpkg, layer="detecciones", index=False)
            gpd.GeoDataFrame(geometry=[cobertura], crs=CRS).to_file(gpkg, layer="cobertura_procesada", index=False)
            marcos.to_file(gpkg, layer=CAPA_REVISION, index=False)
            (preparada / "ejecucion.json").write_text(json.dumps(ficha, ensure_ascii=False, indent=2), encoding="utf-8")
            preparada.rename(salida)
    print(f"Inventario corregido: {salida}; {revision['recortes']} recortes, {len(fusion)} huellas", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventario", type=ruta_proyecto, required=True)
    parser.add_argument("--pool", type=ruta_proyecto, default=POOL)
    parser.add_argument("--ortofotos", type=ruta_proyecto, default=PNOA)
    parser.add_argument("--salida", type=ruta_proyecto, required=True)
    args = parser.parse_args()
    ejecutar(args.inventario, args.pool, args.ortofotos, args.salida.resolve())


if __name__ == "__main__":
    main()
