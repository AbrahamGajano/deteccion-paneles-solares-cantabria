"""Actualiza el índice y el contexto de los manifiestos de aprendizaje."""

from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from shapely.geometry import box

from paneles_solares.datos.coleccion import MANIFEST, MANIFEST_LABELING
from paneles_solares.geografia.teselas import preparar
from paneles_solares.rutas import EDIFICIOS_CATASTRO, MUNICIPIOS_CANTABRIA, PNOA


def contar_edificios(manifest: Path, edificios: gpd.GeoDataFrame) -> None:
    """Actualiza el recuento de edificios sin cambiar las muestras ni sus etiquetas."""
    tabla = pd.read_csv(manifest, keep_default_na=False, dtype={"anio": str})
    legado = tabla.get("anio", pd.Series("", index=tabla.index)).isin(("", "2023"))
    for nombre, grupo in tabla.loc[legado & tabla.tif.ne("")].groupby("tif"):
        geometrias = []
        with rasterio.open(PNOA / nombre) as tif:
            for fila in grupo.itertuples():
                ventana = Window(fila.columna, fila.fila, fila.ancho, fila.alto)
                geometrias.append(box(*tif.window_bounds(ventana)))

        parejas = edificios.sindex.query(geometrias, predicate="intersects")
        tabla.loc[grupo.index, "num_edificios"] = np.bincount(
            parejas[0], minlength=len(grupo)
        )
    tabla.to_csv(manifest, index=False)


def main():
    if not MUNICIPIOS_CANTABRIA.exists():
        from paneles_solares.geografia.municipios import main as preparar_municipios
        preparar_municipios()
    edificios = gpd.read_file(EDIFICIOS_CATASTRO, layer="edificios")
    preparar(sustituir=True)
    for manifiesto in (MANIFEST, MANIFEST_LABELING):
        if manifiesto.exists():
            contar_edificios(manifiesto, edificios)
    print("Índice y manifiestos actualizados. Los inventarios publicados conservan su procedencia.")


if __name__ == "__main__":
    main()
