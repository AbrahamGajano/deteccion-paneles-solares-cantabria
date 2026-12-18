"""Lee la detección regional y conserva su área al repartirla por municipio."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from paneles_solares.rutas import MUNICIPIOS_CANTABRIA


CAPA_REVISION = "recortes_revisados"


def filtrar_huellas(detecciones, area_minima):
    """Descarta huellas automáticas diminutas y aisladas antes de la agregación."""
    if not np.isfinite(area_minima) or area_minima < 0:
        raise ValueError("El área mínima debe ser finita y no negativa")
    automaticas = detecciones["origen_deteccion"].eq("unet") if "origen_deteccion" in detecciones else True
    areas = detecciones.area
    pequenas = detecciones.loc[areas.lt(area_minima) & automaticas]
    conservadas = detecciones.drop(pequenas.index)
    # Un milímetro de tolerancia cubre el redondeo de los bordes de teselas.
    tolerancia = 0.001
    contactos, _ = conservadas.sindex.query(pequenas.geometry, predicate="dwithin", distance=tolerancia)
    descartadas = pequenas.drop(pequenas.index[np.unique(contactos)])
    resultado = detecciones.drop(descartadas.index)
    return resultado, {
        "area_minima_automatica_m2": area_minima,
        "tolerancia_contacto_m": tolerancia,
        "componentes_descartados": len(descartadas),
        "area_bruta_descartada_m2": float(descartadas.area.sum()),
    }


def superficies_cubiertas(geometrias, cobertura) -> list[float]:
    """Mide la cobertura por unidad limitando cada intersección a su entorno."""
    superficies = []
    for geometria in geometrias:
        if geometria is None or geometria.is_empty:
            superficies.append(0.)
            continue
        local = shapely.clip_by_rect(cobertura, *geometria.bounds)
        superficies.append(geometria.intersection(local if local.is_valid else cobertura).area)
    return superficies


def densidad_municipal(municipios, cobertura):
    """Calcula m² de máscara por km² de terreno efectivamente procesado."""
    procesada = np.asarray(superficies_cubiertas(municipios.geometry, cobertura))
    municipal = municipios.geometry.area.to_numpy()
    return municipios.assign(
        cobertura_km2=procesada / 1e6,
        cobertura_pct=np.divide(100 * procesada, municipal, out=np.full(len(municipios), np.nan), where=municipal > 0),
        densidad_m2_km2=np.divide(1e6 * municipios.area_horizontal_m2.to_numpy(), procesada,
                                  out=np.full(len(municipios), np.nan), where=procesada > 0),
    )


def area_en_edificios(detecciones, edificios):
    """Calcula el solape con la unión de edificios, sin duplicar áreas compartidas."""
    indice = edificios.sindex
    interiores = []
    for geometria in detecciones.geometry:
        posiciones = indice.query(geometria, predicate="intersects")
        interiores.append(geometria.intersection(edificios.geometry.iloc[posiciones].union_all()).area)
    return pd.Series(interiores, index=detecciones.index, dtype=float).clip(
        lower=0, upper=detecciones.geometry.area,
    )


def publicar_geopackage(destino, cobertura, detecciones, indicadores, municipios, recortes=None):
    """Escribe las huellas de entrada con indicadores y cobertura de revisión."""
    huellas = detecciones.join(indicadores, on="id_deteccion", validate="one_to_one")
    with TemporaryDirectory(dir=destino.parent) as temporal:
        archivo = Path(temporal) / destino.name
        huellas.to_file(archivo, layer="detecciones", index=False)
        gpd.GeoDataFrame(geometry=[cobertura], crs=detecciones.crs).to_file(
            archivo, layer="cobertura_procesada", index=False)
        municipios.to_file(archivo, layer="municipios", index=False)
        if recortes is not None:
            recortes.to_file(archivo, layer=CAPA_REVISION, index=False)
        archivo.replace(destino)


def leer_inventario(archivo, anio):
    registro = json.loads(archivo.with_name("ejecucion.json").read_text(encoding="utf-8"))
    if registro["anio"] != anio:
        raise ValueError(f"El inventario corresponde a {registro['anio']}, se pidió {anio}")
    detecciones = gpd.read_file(archivo, layer="detecciones")
    if (
        detecciones.crs is None or detecciones.crs.to_epsg() != 25830
        or not detecciones.id_deteccion.is_unique or not detecciones.anio.eq(anio).all()
        or not detecciones.geom_type.isin(["Polygon", "MultiPolygon"]).all()
        or not detecciones.is_valid.all() or not detecciones.area.gt(0).all()
    ):
        raise ValueError("Detecciones inválidas o incompatibles con la campaña y EPSG:25830")
    if registro["componentes"] != len(detecciones) or not np.isclose(
        registro["area_m2"], detecciones.area.sum(), rtol=0, atol=0.01,
    ):
        raise ValueError("El GeoPackage no coincide con el registro de inferencia")
    # Leer el WKB evita la conversión reiterada de la colección rasterizada.
    with closing(sqlite3.connect(archivo.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        geometrias = db.execute("SELECT geom FROM cobertura_procesada").fetchmany(2)
        crs = db.execute(
            "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name = 'cobertura_procesada'"
        ).fetchone()
    if len(geometrias) != 1 or crs != (25830,):
        raise ValueError("Falta la geometría de cobertura efectiva en EPSG:25830")
    blob, = geometrias[0]
    encabezado = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
    cobertura = shapely.from_wkb(blob[encabezado:])
    municipios = gpd.read_file(MUNICIPIOS_CANTABRIA, layer="municipios").to_crs(25830)
    municipios["codigo"] = municipios.codigo.astype(str)
    if not municipios.codigo.is_unique:
        raise ValueError("Los municipios necesitan códigos únicos")
    return detecciones, municipios, cobertura, registro


def repartir_solapes(geometrias):
    """Distribuye por igual cada zona solapada entre sus detecciones."""
    areas = geometrias.area.to_numpy(copy=True)
    formas = geometrias.to_numpy()
    i, j = geometrias.sindex.query(geometrias, predicate="intersects")
    pares = i < j
    i, j = i[pares], j[pares]
    solapa = shapely.relate_pattern(formas[i], formas[j], "T********")
    indices = np.union1d(i[solapa], j[solapa])
    if len(indices):
        solapadas = formas[indices]
        lineas = shapely.union_all(shapely.boundary(solapadas))
        caras = shapely.get_parts(shapely.polygonize(shapely.get_parts(lineas)))
        cara, dueno = shapely.STRtree(solapadas).query(
            shapely.point_on_surface(caras), predicate="within",
        )
        pesos = shapely.area(caras)[cara] / np.bincount(cara)[cara]
        areas[indices] = np.bincount(dueno, weights=pesos, minlength=len(indices))
        if not np.isclose(areas[indices].sum(), shapely.union_all(solapadas).area, rtol=0, atol=0.01):
            raise ValueError("No se conserva el área de la unión de detecciones")
    return areas


def repartir_municipios(detecciones, municipios):
    """Cruza huellas con municipios y conserva las superficies exteriores."""
    campos = ["id_deteccion", "geometry"]
    limites = municipios[["codigo", "geometry"]]
    piezas = gpd.overlay(detecciones[campos], limites, how="intersection", keep_geom_type=True)
    territorio = municipios.union_all()
    shapely.prepare(territorio)
    fuera = detecciones.loc[~shapely.covers(territorio, detecciones.geometry), campos].copy()
    if not fuera.empty:
        fuera.geometry = fuera.geometry.difference(territorio)
        fuera["codigo"] = "fuera"
        piezas = pd.concat([piezas, fuera], ignore_index=True)
    piezas = piezas.loc[piezas.area > 0].reset_index(drop=True)
    original = detecciones.set_index("id_deteccion").area
    repartida = piezas.set_index("id_deteccion").area.groupby(level=0).sum()
    if not np.allclose(original, repartida.reindex(original.index), atol=1e-6, rtol=1e-9):
        raise ValueError("El cruce municipal no conserva el área original de cada detección")
    piezas["area_bruta_m2"] = piezas.area
    piezas["area_horizontal_m2"] = piezas.area
    for _, grupo in piezas.groupby("codigo"):
        piezas.loc[grupo.index, "area_horizontal_m2"] = repartir_solapes(grupo.geometry)
    if not np.isclose(piezas.area_horizontal_m2.sum(), detecciones.union_all().area, rtol=0, atol=0.01):
        raise ValueError("No se conserva el área regional de la unión")
    return piezas


def puntos_pvgis(piezas):
    """Una referencia por municipio, ponderada por área detectada sin solapes."""
    centro = piezas.geometry.centroid
    datos = piezas.assign(
        x=centro.x * piezas.area_horizontal_m2,
        y=centro.y * piezas.area_horizontal_m2,
    ).groupby("codigo")[["x", "y", "area_horizontal_m2"]].sum()
    xy = datos[["x", "y"]].div(datos.area_horizontal_m2, axis=0)
    puntos = gpd.GeoSeries(gpd.points_from_xy(xy.x, xy.y), index=xy.index, crs=25830).to_crs(4326)
    return pd.DataFrame({"latitud": puntos.y.round(6), "longitud": puntos.x.round(6)})
