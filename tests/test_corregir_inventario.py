import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import geopandas as gpd
import pandas as pd
from shapely import box

from paneles_solares.datos.corregir_inventario import CAMPOS_REVISION, cargar_revisiones, corregir
from paneles_solares.datos.inventario import CAPA_REVISION, publicar_geopackage


class CorregirInventario(unittest.TestCase):
    def test_sustitucion_espacial_con_negativo_y_solape_manual(self):
        crs = 25830
        detecciones = gpd.GeoDataFrame({
            "id_deteccion": ["cruza", "lejos"], "tile_id": ["a", "b"], "anio": [2023, 2023],
            "area_m2": [20., 2.],
        }, geometry=[box(0, 0, 10, 2), box(12, 0, 13, 2)], crs=crs)
        revisiones = gpd.GeoDataFrame([
            ["vacia", "ausente", "a", box(0, 0, 0, 0), box(2, 0, 5, 3)],
            ["positiva", "positiva", "b", box(4, 0, 7, 1), box(4, 0, 8, 3)],
        ], columns=CAMPOS_REVISION, crs=crs)
        cobertura = box(0, 0, 13, 3)
        fusion, marcos = corregir(detecciones, cobertura, revisiones)
        autos = fusion.loc[fusion.origen_deteccion.eq("unet")]
        manual = fusion.loc[fusion.origen_deteccion.eq("manual")]
        self.assertIn("lejos", autos.id_deteccion.values)
        self.assertEqual(len(autos), 3)
        self.assertEqual(autos.area.sum(), 10.)
        self.assertEqual(manual.area.sum(), 2.)
        self.assertEqual(marcos.loc[marcos.estado.eq("ausente")].area.sum(), 9.)
        self.assertTrue(fusion.id_deteccion.is_unique)
        self.assertEqual(autos.union_all().intersection(marcos.union_all()).area, 0.)
        with TemporaryDirectory() as base:
            gpkg = Path(base) / "inventario.gpkg"
            municipios = gpd.GeoDataFrame({"codigo": ["39"]}, geometry=[cobertura], crs=crs)
            publicar_geopackage(gpkg, cobertura, fusion, pd.DataFrame(), municipios, marcos)
            self.assertEqual(len(gpd.read_file(gpkg, layer=CAPA_REVISION)), 2)
            self.assertEqual(set(gpd.read_file(gpkg, layer="detecciones").origen_deteccion), {"unet", "manual"})

    def test_solo_mascaras_confirmadas_del_mismo_vuelo(self):
        with TemporaryDirectory() as base:
            pool = Path(base)
            anotaciones = pool / "annotations"
            anotaciones.mkdir()
            ficha = dict(anio=2023, estado="valida", origen="preetiquetado_unet", tipo="negativa",
                         crs="EPSG:25830", xmin=0, xmax=10, ymin=0, ymax=10, ancho=10, alto=10)
            filas = []
            for tile_id, campos, flags in (
                ("vacio", {}, {"revisada": True}),
                ("pendiente", {}, {"revisada": False}),
                ("dudosa", {}, {"revisada": True, "dudosa": True}),
                ("descartada", {"estado": "descartada"}, {"revisada": True}),
                ("historia", {"anio": 2020}, {"revisada": True}),
            ):
                filas.append({**ficha, **campos, "tile_id": tile_id})
                datos = dict(imageWidth=10, imageHeight=10, shapes=[], flags=flags)
                (anotaciones / f"{tile_id}.json").write_text(json.dumps(datos), encoding="utf-8")
            pd.DataFrame(filas).to_csv(pool / "manifest.csv", index=False)
            revisiones = cargar_revisiones(pool, pool)
            self.assertEqual(revisiones.tile_id.tolist(), ["vacio"])
            self.assertEqual(revisiones.estado.tolist(), ["ausente"])

    def test_recorte_local_respeta_agujeros_y_bordes_de_cobertura(self):
        crs = 25830
        cobertura = box(4090, 0, 4101, 10).difference(box(4095, 3, 4098, 8))
        ventana = box(4094, 2, 4103, 9)
        revisiones = gpd.GeoDataFrame([
            ["cruce", "positiva", "a", ventana, ventana],
        ], columns=CAMPOS_REVISION, crs=crs)
        detecciones = gpd.GeoDataFrame(columns=["id_deteccion", "tile_id", "anio", "area_m2", "geometry"],
                                       geometry="geometry", crs=crs)
        fusion, marcos = corregir(detecciones, cobertura, revisiones)
        esperado = ventana.intersection(cobertura)
        self.assertTrue(marcos.geometry.iloc[0].equals(esperado))
        self.assertTrue(fusion.geometry.iloc[0].equals(esperado))


if __name__ == "__main__":
    unittest.main()
