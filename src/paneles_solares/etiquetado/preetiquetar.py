"""Prepara lotes de LabelMe desde evidencia previa o teselas con detecciones."""

import argparse
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from affine import Affine
from PIL import Image
from rasterio.features import shapes
from rasterio.windows import Window
from shapely import STRtree, get_parts, make_valid
from shapely.geometry import LineString, Polygon, box, shape
from shapely.ops import split, triangulate

from paneles_solares.datos.anotaciones import CLASE
from paneles_solares.datos.coleccion import (
    LABELING, MANIFEST, MANIFEST_LABELING, cargar_manifest, guardar_manifest, nueva_fila,
)
from paneles_solares.geografia.ortofotos import (
    comprobar_metadatos, divisor_rgb, id_tesela, leer_rgb, rejilla_tesela, rgb_byte, validar_anio_indice,
)
from paneles_solares.modelos.indicadores_unet import probabilidades_lote
from paneles_solares.modelos.unet import UMBRAL, cargar_modelo
from paneles_solares.rutas import (
    PNOA, bloquear_ejecucion, carpeta_ejecucion, guardar_json_atomico, huella_archivo,
    pesos_unet_activos, ruta_proyecto, ruta_registrada,
)

SEGUIMIENTO = ruta_proyecto("data/datasets/seguimiento")
CAMPOS_LIMITES = ("xmin", "ymin", "xmax", "ymax")


def evidencia_visor(base, anio, revisadas):
    """Recupera observaciones sobre emplazamientos sin convertirlas en máscaras."""
    with closing(sqlite3.connect(base.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        filas = pd.read_sql_query("""
            SELECT v.id AS ventana, v.xmin, v.ymin, v.xmax, v.ymax, r.fuente,
                   SUM(o.decision = 'presente' AND e.activo = 1) AS presencias,
                   SUM(o.decision IN ('no_evaluable', 'dudosa', 'descartada', 'referencia_incorrecta')) AS descartes
            FROM observaciones o
            JOIN emplazamientos e ON e.id = o.emplazamiento
            JOIN ventanas v ON v.id = e.ventana
            JOIN recursos r ON r.ventana = v.id AND r.anio = o.anio
            WHERE o.anio = ? AND r.imagen <> ''
            GROUP BY v.id, r.fuente
            HAVING presencias > 0 OR descartes > 0
        """, db, params=(anio,))
    previas = revisiones_confirmadas(revisadas, anio)
    if not previas.empty:
        filas = filas.loc[~filas.ventana.isin(previas.ventana)]
    filas = filas.assign(anio=anio, crs="EPSG:25830",
                         evidencia=np.where(filas.presencias.gt(0), "presencia", "descarte"))
    filas["tile_id"] = filas.ventana + f"__{anio}_visor"
    return filas.sort_values(["presencias", "ventana"], ascending=[False, True])


def revisiones_confirmadas(manifiesto, anio):
    if not manifiesto.is_file():
        return pd.DataFrame()
    previas = pd.read_csv(manifiesto)
    finalizadas = previas.revision_completa.eq(True) & previas.estado.isin(("positiva", "ausente"))
    return previas.loc[finalizadas & previas.anio.eq(anio)]


def recortes_georreferenciados(filas, ortofotos, *, exigir=False):
    """Localiza los recortes por sus límites o por la ventana de su TIFF."""
    limites = []
    if filas.empty:
        return limites
    con_limites = filas[list(CAMPOS_LIMITES)].replace("", np.nan).notna().all(axis=1)
    for fila in filas.loc[con_limites].to_dict("records"):
        if fila["crs"] != "EPSG:25830":
            raise ValueError(f"CRS incompatible para el recorte {fila.get('tile_id', fila.get('ventana'))}")
        limites.append(box(*(float(fila[c]) for c in CAMPOS_LIMITES)))
    antiguas = filas.loc[~con_limites]
    if antiguas.empty:
        return limites
    if "tif" not in antiguas or exigir and antiguas.tif.eq("").any():
        raise ValueError("Hay muestras sin georreferencia ni hoja TIFF en el manifiesto")
    for tif, grupo in antiguas.loc[antiguas.tif.ne("")].groupby("tif"):
        with rasterio.open(ortofotos / tif) as hoja:
            if hoja.crs.to_epsg() != 25830:
                raise ValueError(f"CRS incompatible para el recorte {tif}")
            for fila in grupo.itertuples():
                ventana = Window(int(fila.columna), int(fila.fila), int(fila.ancho), int(fila.alto))
                limites.append(box(*hoja.window_bounds(ventana)))
    return limites


def ventanas_reservadas(pool, ortofotos):
    """Recupera las áreas de validación y test, incluidas las filas antiguas."""
    return STRtree(recortes_georreferenciados(pool.loc[pool.uso.isin(("val", "test"))], ortofotos, exigir=True))


def intersecta_recorte(zona, arbol):
    """Permite que dos teselas se toquen por el borde."""
    return any(zona.intersection(arbol.geometries[i]).area > 1e-6 for i in arbol.query(zona))


def ventanas_disponibles(filas, imagenes, ocupadas, reservadas):
    """Criba los recortes georreferenciados del visor antes de cargar el modelo."""
    for fila in filas:
        if not (imagenes / (fila["ventana"] + ".png")).is_file():
            continue
        zona = box(*(fila[campo] for campo in CAMPOS_LIMITES))
        if not intersecta_recorte(zona, ocupadas) and not intersecta_recorte(zona, reservadas):
            yield fila


def formas_labelme(mascara):
    """Convierte componentes en polígonos nativos, incluidos los que tienen huecos."""
    propuestas = []
    componentes = shapes(mascara.astype("uint8"), mask=mascara)
    for geometria, _ in componentes:
        for poligono in get_parts(make_valid(shape(geometria))):
            if poligono.geom_type != "Polygon":
                continue
            propuestas.extend({
                "label": CLASE, "points": list(pieza.exterior.coords)[:-1],
                "group_id": None, "shape_type": "polygon", "flags": {},
            } for pieza in separar_huecos(simplificar_contorno(poligono)))
    return propuestas


def simplificar_contorno(poligono):
    """Reduce los puntos editables conservando al menos el 95 % de IoU con la máscara."""
    for tolerancia in (2.5, 1.5, 0.65):
        candidato = poligono.simplify(tolerancia, preserve_topology=True)
        comun = candidato.intersection(poligono).area
        if comun >= 0.95 * (poligono.area + candidato.area - comun):
            return candidato
    return poligono


def separar_huecos(poligono):
    """Representa los huecos con cortes, ya que cada polígono LabelMe tiene un solo anillo."""
    pendientes = [poligono]
    while pendientes:
        pieza = pendientes.pop()
        if not pieza.interiors:
            yield pieza
            continue
        xmin, _, xmax, _ = pieza.bounds
        y = Polygon(pieza.interiors[0]).representative_point().y
        partes = list(get_parts(split(pieza, LineString(((xmin - 1, y), (xmax + 1, y))))))
        if len(partes) > 1:
            pendientes.extend(reversed(partes))
        else:
            for triangulo in triangulate(pieza):
                yield from (p for p in get_parts(triangulo.intersection(pieza)) if p.geom_type == "Polygon")


def muestras_del_indice(args):
    indice = pd.read_csv(args.indice)
    validar_anio_indice(indice, args.anio)
    if not indice.tile_id.is_unique:
        raise ValueError("El índice contiene identificadores repetidos")
    seleccion = []
    if args.detecciones:
        import geopandas as gpd

        detecciones = gpd.read_file(args.detecciones, layer="detecciones", columns=["tile_id", "anio"],
                                   ignore_geometry=True)
        if not detecciones.anio.eq(args.anio).all():
            raise ValueError("Las detecciones pertenecen a otra campaña")
        seleccion.append(detecciones[["tile_id"]].drop_duplicates().assign(evidencia="deteccion"))
    if args.seleccion:
        manual = pd.read_csv(args.seleccion)
        if not manual.evidencia.isin(("presencia", "discrepancia", "descarte")).all():
            raise ValueError("La selección admite evidencia presencia, discrepancia o descarte")
        seleccion.insert(0, manual[["tile_id", "evidencia"]])
    elegidas = pd.concat(seleccion).drop_duplicates("tile_id")
    filas = elegidas.merge(indice, on="tile_id", how="left", validate="one_to_one")
    if filas.tif.isna().any():
        raise ValueError("La selección contiene identificadores ajenos al índice")
    prioridad = {"discrepancia": 0, "presencia": 1, "descarte": 2, "deteccion": 3}
    return filas.sort_values("evidencia", key=lambda clase: clase.map(prioridad), kind="stable")


def leer_muestra(fila, args, metadatos):
    if args.visor:
        nombre = fila["ventana"]
        if Path(nombre).name != nombre or not re.fullmatch(r"[\w.-]+", nombre):
            raise ValueError(f"Identificador de ventana inválido: {nombre}")
        origen = args.visor.parent / "images" / str(args.anio) / f"{nombre}.png"
        with Image.open(origen) as archivo:
            imagen = np.asarray(archivo.convert("RGB"))
        # Los PNG ya fueron escalados al extraer su extensión de 76,8 m.
        return imagen, np.any(imagen != 0, axis=2), max(imagen.shape[:2]), ruta_registrada(origen)

    with rasterio.open(args.ortofotos / fila["tif"]) as hoja:
        if hoja.crs.to_epsg() != 25830:
            raise ValueError(f"Se requiere EPSG:25830: {hoja.name}")
        ventana = Window(fila["columna"], fila["fila"], fila["ancho"], fila["alto"])
        tam = rejilla_tesela(hoja)
        if (min(ventana.col_off, ventana.row_off) < 0 or min(ventana.width, ventana.height) < 1
                or ventana.col_off + ventana.width > hoja.width or ventana.row_off + ventana.height > hoja.height
                or max(ventana.width, ventana.height) > tam):
            raise ValueError(f"Ventana incompatible con el TIFF: {fila['tile_id']}")
        nativa = leer_rgb(hoja, ventana)
        valida = (hoja.read_masks(1, window=ventana) > 0) & np.any(nativa != 0, axis=2)
        fila.update(zip(CAMPOS_LIMITES, hoja.window_bounds(ventana)))
        fila.update(anio=args.anio, crs="EPSG:25830")
        fila["tile_id"] = id_tesela(fila["tif"], fila["fila"], fila["columna"], args.anio)
        origen = ruta_registrada(args.ortofotos / fila["tif"])
        return rgb_byte(nativa, divisor_rgb(hoja, metadatos.get(fila["tif"]))), valida, tam, origen


def preparar_lote(args):
    metadatos = (comprobar_metadatos(args.ortofotos, args.metadatos_ortofoto, args.anio)["hojas"]
                 if args.metadatos_ortofoto else {})
    filas = evidencia_visor(args.visor, args.anio, args.revisadas) if args.visor else muestras_del_indice(args)
    pool = cargar_manifest(MANIFEST)
    reservadas = ventanas_reservadas(pool, args.ortofotos_reservas)
    usadas = set(pool.tile_id)
    # Las teselas antiguas de PNOA se registraron sin año o con años decimales en el CSV.
    anios_pool = pd.to_numeric(pool.anio.replace("", "2023"), errors="raise")
    misma_campania = pool.loc[anios_pool.eq(args.anio)]
    for r in misma_campania.loc[misma_campania.tif.ne("")].itertuples():
        usadas.add(id_tesela(r.tif, r.fila, r.columna, args.anio))
    en_cola = pd.concat([cargar_manifest(MANIFEST_LABELING), *(
        cargar_manifest(manifiesto) for manifiesto in
        (LABELING / "lotes" / str(args.anio)).glob("*/manifest.csv")
    )], ignore_index=True)
    usadas.update(en_cola.tile_id)
    cola_anios = pd.to_numeric(en_cola.anio.replace("", "2023"), errors="raise")
    ocupadas = STRtree(recortes_georreferenciados(misma_campania, args.ortofotos_reservas)
                      + recortes_georreferenciados(en_cola.loc[cola_anios.eq(args.anio)], args.ortofotos_reservas)
                      + recortes_georreferenciados(revisiones_confirmadas(args.revisadas, args.anio),
                                                    args.ortofotos_reservas, exigir=True))
    filas = filas.loc[~filas.tile_id.isin(usadas)].to_dict("records")
    if args.visor:
        imagenes = args.visor.parent / "images" / str(args.anio)
        filas = list(ventanas_disponibles(filas, imagenes, ocupadas, reservadas))
    if args.contar:
        cantidades = Counter(fila["evidencia"] for fila in filas)
        print(f"Ventanas candidatas con PNG disponible: {cantidades['presencia']} con presencia "
              f"y {cantidades['descarte']} de descarte")
        return

    pesos = args.pesos or pesos_unet_activos()
    huella = huella_archivo(pesos)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = cargar_modelo(pesos, dispositivo)
    if huella_archivo(pesos) != huella:
        raise ValueError("Los pesos cambiaron al cargar el modelo")
    salida = args.salida or carpeta_ejecucion(LABELING / "lotes", args.anio)
    salida.mkdir(parents=True, exist_ok=False)
    (salida / "images").mkdir()
    muestras, zonas_lote, descartes, procesadas = [], [], 0, 0
    for fila in filas:
        es_descarte = fila["evidencia"] == "descarte"
        if len(muestras) >= args.limite or procesadas >= args.max_candidatas:
            break
        if (es_descarte and descartes >= args.cupo_descartes
                or args.solo_descartes and not es_descarte or fila["tile_id"] in usadas):
            continue
        try:
            imagen, valida, tam, origen = leer_muestra(fila, args, metadatos)
        except FileNotFoundError as error:
            print(f"Imagen anterior no disponible: {error.filename}")
            continue
        if fila["tile_id"] in usadas or not valida.any():
            continue
        zona = box(*(fila[campo] for campo in CAMPOS_LIMITES))
        if (not args.visor and (intersecta_recorte(zona, reservadas) or intersecta_recorte(zona, ocupadas))
                or any(zona.intersection(otra).area > 1e-6 for otra in zonas_lote)):
            continue
        procesadas += 1
        probabilidad, = probabilidades_lote(modelo, dispositivo, [imagen], tam)
        propuestas = formas_labelme((probabilidad >= UMBRAL) & valida)
        if not propuestas and fila["evidencia"] == "deteccion":
            continue
        tile_id = fila["tile_id"]
        png = salida / "images" / f"{tile_id}.png"
        Image.fromarray(imagen).save(png)
        guardar_json_atomico(png.with_suffix(".json"), {
            "version": "7.0.0", "flags": {"revisada": False, "dudosa": False, "descartar": False},
            "shapes": propuestas, "imagePath": png.name, "imageData": None,
            "imageHeight": imagen.shape[0], "imageWidth": imagen.shape[1],
        }, indent=2)
        fila.update(ancho=imagen.shape[1], alto=imagen.shape[0], modelo_sha256=huella,
                    propuesta_instancias=len(propuestas), fuente_imagen=origen, imagen_sha256=huella_archivo(png))
        muestras.append(nueva_fila(fila, "preetiquetado_unet"))
        zonas_lote.append(zona)
        usadas.add(tile_id)
        descartes += es_descarte
    if not muestras:
        (salida / "images").rmdir()
        salida.rmdir()
        raise ValueError("No se encontraron propuestas con los criterios del lote")
    guardar_manifest(pd.DataFrame(muestras), salida / "manifest.csv")
    fuentes = [ruta for ruta in (args.visor, args.revisadas if args.visor else args.indice,
                                 args.detecciones, args.seleccion, args.metadatos_ortofoto) if ruta and ruta.is_file()]
    guardar_json_atomico(salida / "lote.json", {
        "anio": args.anio, "pesos": ruta_registrada(pesos), "modelo_sha256": huella, "umbral": UMBRAL,
        "simplificacion_iou_minimo": 0.95,
        "fuentes": {ruta_registrada(ruta): huella_archivo(ruta) for ruta in fuentes},
        "candidatas": len(filas), "inferidas": procesadas, "propuestas": len(muestras), "descartes": descartes,
        "excluye_solapes": True,
    }, indent=2)
    print(f"{len(muestras)} propuestas en {salida / 'images'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anio", type=int, default=2023)
    fuentes = parser.add_mutually_exclusive_group(required=True)
    fuentes.add_argument("--visor", type=ruta_proyecto, help="Base seguimiento.sqlite con imágenes hermanas en images/AAAA")
    fuentes.add_argument("--indice", type=ruta_proyecto, help="Índice de teselas de la campaña")
    parser.add_argument("--revisadas", type=ruta_proyecto, default=SEGUIMIENTO / "labelme/manifest.csv")
    parser.add_argument("--detecciones", type=ruta_proyecto, help="GeoPackage de inferencia del índice")
    parser.add_argument("--seleccion", type=ruta_proyecto, help="CSV con tile_id y evidencia revisable")
    parser.add_argument("--ortofotos", type=ruta_proyecto, default=PNOA)
    parser.add_argument("--metadatos-ortofoto", type=ruta_proyecto)
    parser.add_argument("--ortofotos-reservas", type=ruta_proyecto, default=PNOA)
    parser.add_argument("--pesos", type=ruta_proyecto)
    parser.add_argument("--salida", type=ruta_proyecto)
    parser.add_argument("--limite", type=int, default=30)
    parser.add_argument("--max-candidatas", type=int, default=120)
    parser.add_argument("--cupo-descartes", type=int, default=0)
    parser.add_argument("--solo-descartes", action="store_true", help="Prepara un lote corto de casos descartados")
    parser.add_argument("--contar", action="store_true", help="Cuenta candidatas del visor sin inferir ni crear un lote")
    args = parser.parse_args()
    if bool(args.indice) != bool(args.detecciones or args.seleccion):
        parser.error("--indice requiere --detecciones o --seleccion y viceversa")
    if args.indice and args.anio != 2023 and not args.metadatos_ortofoto:
        parser.error("Indica --metadatos-ortofoto para comprobar la campaña")
    if args.contar and not args.visor:
        parser.error("--contar requiere --visor")
    if min(args.limite, args.max_candidatas) < 1 or not 0 <= args.cupo_descartes <= args.limite:
        parser.error("Revisa el límite, el máximo de candidatas y el cupo de descartes")
    if args.solo_descartes and not args.cupo_descartes:
        parser.error("--solo-descartes requiere un cupo positivo")
    with bloquear_ejecucion(LABELING / "lotes" / str(args.anio)):
        preparar_lote(args)


if __name__ == "__main__":
    main()
