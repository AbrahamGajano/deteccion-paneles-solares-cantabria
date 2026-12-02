"""Crea el índice PNOA de todo el territorio, incluidas zonas sin edificios."""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely import area, box, intersection, union_all

from paneles_solares.geografia.ortofotos import comprobar_metadatos, id_tesela, rejilla_tesela
from paneles_solares.rutas import (
    EDIFICIOS_CATASTRO,
    INDICE_TESELAS,
    MUNICIPIOS_CANTABRIA,
    PNOA,
    carpeta_ejecucion,
    huella_archivo,
    ruta_proyecto,
)



def obtener_teselas(tif, edificios, territorio=None, anio=2023, anio_catastro=2023) -> pd.DataFrame:
    """Describe ventanas de unos 76,8 m sin descartarlas por ausencia de edificios."""
    if edificios.crs != tif.crs:
        raise ValueError(f"Se espera EPSG:25830: {tif.name}")

    tam = rejilla_tesela(tif)
    filas, columnas = np.meshgrid(
        np.arange(0, tif.height, tam),
        np.arange(0, tif.width, tam),
        indexing="ij",
    )
    tabla = pd.DataFrame({"fila": filas.ravel(), "columna": columnas.ravel()})
    tabla["ancho"] = np.minimum(tam, tif.width - tabla.columna)
    tabla["alto"] = np.minimum(tam, tif.height - tabla.fila)

    transformacion = tif.transform
    xmin = transformacion.c + tabla.columna * transformacion.a
    ymax = transformacion.f + tabla.fila * transformacion.e
    geometrias = box(
        xmin, ymax + tabla.alto * transformacion.e,
        xmin + tabla.ancho * transformacion.a, ymax,
    )
    if territorio is not None:
        activas = area(intersection(geometrias, territorio)) > 0
        tabla = tabla.loc[activas].reset_index(drop=True)
        geometrias = geometrias[activas]

    parejas = edificios.sindex.query(geometrias, predicate="intersects")
    tabla["num_edificios"] = np.bincount(parejas[0], minlength=len(tabla))
    nombre = Path(tif.name)
    tabla["tile_id"] = [
        id_tesela(nombre, fila, columna, anio)
        for fila, columna in zip(tabla.fila, tabla.columna)
    ]
    tabla["tif"] = nombre.name
    tabla["anio"] = anio
    tabla["prioridad"] = np.where(
        tabla.num_edificios > 0, "edificaciones", "resto_territorio"
    )
    tabla["anio_catastro"] = anio_catastro
    return tabla[[
        "tile_id", "tif", "fila", "columna", "ancho", "alto",
        "num_edificios", "prioridad", "anio_catastro", "anio",
    ]]


def preparar(
    salida: Path = INDICE_TESELAS, bbox=None, ortofotos: Path = PNOA, anio: int = 2023,
    *, sustituir=False, catastro=EDIFICIOS_CATASTRO,
) -> pd.DataFrame:
    """Guarda el índice y las capas de cobertura nominal de las ortofotos locales."""
    if not sustituir and any(salida.with_suffix(sufijo).exists() for sufijo in (".csv", ".gpkg", ".json")):
        raise FileExistsError(f"Ya existe un índice en {salida.parent}. Indica otra salida.")
    edificios = gpd.read_file(catastro, layer="edificios")
    anio_catastro = anio_referencia(edificios)
    region = union_all(gpd.read_file(MUNICIPIOS_CANTABRIA, layer="cantabria").geometry)
    if bbox is not None:
        region = region.intersection(box(*bbox))

    registros, hojas = [], []
    tifs = sorted(ruta for ruta in ortofotos.iterdir()
                  if ruta.is_file() and ruta.suffix.lower() in (".tif", ".tiff"))
    for numero, ruta in enumerate(tifs, 1):
        with rasterio.open(ruta) as tif:
            zona = region.intersection(box(*tif.bounds))
            if zona.is_empty:
                continue
            # Los solapes se resuelven al inferir: otra hoja puede cubrir bordes negros.
            tabla = obtener_teselas(tif, edificios, zona, anio, anio_catastro)
            registros.append(tabla)
            hojas.append({
                "tif": ruta.name,
                "teselas": len(tabla),
                "area_nominal_m2": zona.area,
                "geometry": zona,
            })
            print(f"[{numero}/{len(tifs)}] {ruta.name}: {len(tabla)} teselas")

    if not registros or not any(len(tabla) for tabla in registros):
        raise ValueError(f"No hay teselas en la zona solicitada dentro de {ortofotos}")
    indice = pd.concat(registros, ignore_index=True)
    salida.parent.mkdir(parents=True, exist_ok=True)
    indice.to_csv(salida, index=False, mode="w" if sustituir else "x")
    cobertura = union_all([hoja["geometry"] for hoja in hojas])
    sin_cobertura = region.difference(cobertura)

    gpkg = salida.with_suffix(".gpkg")
    if sustituir:
        gpkg.unlink(missing_ok=True)
    gpd.GeoDataFrame(hojas, crs=25830).to_file(gpkg, layer="hojas", index=False)
    for nombre, geometria in (("cobertura_pnoa", cobertura), ("sin_ortofoto", sin_cobertura)):
        gpd.GeoDataFrame(geometry=[geometria], crs=25830).to_file(
            gpkg, layer=nombre, index=False
        )

    resumen = {
        "anio": anio,
        "bbox": bbox,
        "teselas": len(indice),
        "con_edificaciones": int(indice.num_edificios.gt(0).sum()),
        "sin_edificaciones": int(indice.num_edificios.eq(0).sum()),
        "hojas_locales": len(tifs),
        "hojas_utilizadas": len(hojas),
        "sin_ortofoto_m2": sin_cobertura.area,
        "anio_catastro": anio_catastro,
        "referencia_sha256": huella_archivo(catastro),
    }
    salida.with_suffix(".json").write_text(
        json.dumps(resumen, indent=2), encoding="utf-8"
    )
    return indice


def anio_referencia(edificios):
    """Identifica el año único declarado por la cartografía de referencia."""
    if "anio_fuente" not in edificios or edificios.anio_fuente.isna().any():
        raise ValueError("La cartografía de edificios debe declarar anio_fuente")
    anios = edificios.anio_fuente.unique()
    if len(anios) != 1:
        raise ValueError("La cartografía de referencia requiere un único año")
    return int(anios[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox", type=float, nargs=4)
    parser.add_argument("--anio", type=int, default=2023)
    parser.add_argument("--ortofotos", type=ruta_proyecto, default=PNOA)
    parser.add_argument("--metadatos-ortofoto", type=ruta_proyecto)
    parser.add_argument("--catastro", type=ruta_proyecto, default=EDIFICIOS_CATASTRO)
    parser.add_argument("--salida", type=ruta_proyecto)
    args = parser.parse_args()
    if args.anio != 2023 and not args.metadatos_ortofoto:
        parser.error("Indica --metadatos-ortofoto para verificar la campaña")
    if args.metadatos_ortofoto:
        comprobar_metadatos(args.ortofotos, args.metadatos_ortofoto, args.anio)
    salida = args.salida or carpeta_ejecucion(ruta_proyecto("runs/indices"), args.anio) / "teselas.csv"
    preparar(salida, args.bbox, args.ortofotos, args.anio, catastro=args.catastro)


if __name__ == "__main__":
    main()
