"""Regresiones de la conservación de área y la estimación regional."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod, Transformer
from shapely import GeometryCollection, box

from paneles_solares.datos.inventario import filtrar_huellas, repartir_municipios
from paneles_solares.rutas import huella_archivo
from paneles_solares.visualizacion.estimar_energia import azimut_geografico, estimar, preparar_energia, publicar
from paneles_solares.visualizacion.geometria_fv import aplicar_geometria


class PruebasEnergiaRegional(unittest.TestCase):

    def setUp(self):
        self.huellas = gpd.GeoDataFrame(
            {"id_deteccion": ["a", "b"], "anio": [2023, 2023]},
            geometry=[box(450000, 4800000, 450002, 4800002), box(450001, 4800000, 450003, 4800002)],
            crs=25830,
        )
        self.municipios = gpd.GeoDataFrame(
            {"codigo": ["1", "2"]},
            geometry=[box(449999, 4799999, 450001.5, 4800003), box(450001.5, 4799999, 450002.5, 4800003)],
            crs=25830,
        )

    def test_filtra_solo_huellas_automaticas_pequenas_y_aisladas(self):
        huellas = gpd.GeoDataFrame(
            {"id_deteccion": ["grande", "borde", "ruido", "manual", "umbral"],
             "origen_deteccion": ["unet", "unet", "unet", "manual", "unet"]},
            geometry=[box(0, 0, 2, 2), box(2, 0, 2.1, .2), box(5, 0, 5.1, .2),
                      box(8, 0, 8.1, .2), box(10, 0, 11, .5)],
            crs=25830,
        )
        filtradas, ficha = filtrar_huellas(huellas, .5)
        self.assertEqual(filtradas.id_deteccion.tolist(), ["grande", "borde", "manual", "umbral"])
        self.assertEqual(ficha["componentes_descartados"], 1)
        self.assertAlmostEqual(ficha["area_bruta_descartada_m2"], .02)
        self.assertEqual(len(filtrar_huellas(huellas, 0)[0]), len(huellas))
        with self.assertRaises(ValueError):
            filtrar_huellas(huellas, -1)

    def test_solapes_y_exterior_conservan_la_union(self):
        piezas = repartir_municipios(self.huellas, self.municipios)
        self.assertAlmostEqual(piezas.area_bruta_m2.sum(), 8)
        self.assertAlmostEqual(piezas.area_horizontal_m2.sum(), 6)
        self.assertEqual(piezas.groupby("codigo").area_horizontal_m2.sum().to_dict(),
                         {"1": 3., "2": 2., "fuera": 1.})
        self.assertEqual(piezas.groupby("id_deteccion").area_horizontal_m2.sum().to_dict(),
                         {"a": 3., "b": 3.})

    def test_azimut_utm_concuerda_con_el_rumbo_geodesico(self):
        centros = self.huellas.geometry.centroid
        transformador = Transformer.from_crs(25830, 4258, always_xy=True)
        lon, lat = transformador.transform(centros.x, centros.y)
        lon_este, lat_este = transformador.transform(centros.x + 1, centros.y)
        anterior, _, _ = Geod(ellps="GRS80").inv(lon, lat, lon_este, lat_este)
        normales = np.array([[.5, 0., .866], [-.5, 0., -.866]])
        calculado = azimut_geografico(self.huellas, normales)
        np.testing.assert_allclose(calculado, anterior, atol=1e-4, rtol=0)

    def test_lidar_no_redistribuye_area_y_falla_si_cambia_inventario(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inventario = base / "detecciones.gpkg"
            inventario.touch()
            ajustes = base / "ajustes.csv"
            ajustes.write_text("id_panel,anio,origen,motivo,inclinacion_estimada,normal_x,normal_y,normal_z\n"
                               "a,2023,estimada,compatible,30,0,-0.5,0.866\n", encoding="utf-8")
            ajustes.with_suffix(".procedencia.json").write_text(json.dumps({
                "anio": 2023, "inicio_lidar": "2023-09", "fin_lidar": "2023-12",
                "inventario_sha256": huella_archivo(inventario), "resumen_sha256": huella_archivo(ajustes),
            }), encoding="utf-8")
            calculo, _ = preparar_energia(self.huellas, self.municipios, inventario, ajustes, 2023, .2, 14)
            self.assertAlmostEqual(calculo.area_horizontal_m2.sum(), 6)
            self.assertAlmostEqual(calculo.area_lidar_m2.sum(), 3)
            self.assertAlmostEqual(calculo.potencia_kwp.sum(), .2 * (3 + 3 / np.cos(np.pi / 6)))
            self.assertTrue(calculo.loc[calculo.id_deteccion.eq("a"), "aspecto_pvgis"].eq(0).all())
            self.assertTrue(calculo.loc[calculo.id_deteccion.eq("b"), "inclinacion_pvgis"].eq(0).all())
            inventario.write_bytes(b"otro")
            with self.assertRaises(ValueError):
                preparar_energia(self.huellas, self.municipios, inventario, ajustes, 2023, .2, 14)

    def test_mensual_y_anual_misma_potencia_sin_aplicar_dos_veces_las_perdidas(self):
        tabla, _ = preparar_energia(self.huellas, self.municipios, None, None, 2023, .2, 14)

        def cultivar(datos, *_args, **_kwargs):
            from paneles_solares.visualizacion.pvgis import CLAVES_PVGIS
            for clave in datos[CLAVES_PVGIS].drop_duplicates().itertuples(index=False, name=None):
                yield clave, (np.full(12, 100.), (2005, 2023))

        with patch("paneles_solares.visualizacion.estimar_energia.consultar", cultivar):
            detalle, mensual, clima = estimar(tabla, Path("."))
        self.assertEqual(clima, (2005, 2023))
        self.assertAlmostEqual(detalle.produccion_kwh.sum(), 1440)
        self.assertAlmostEqual(mensual.produccion_kwh.sum(), 1440)

    def test_densidad_historica_pondera_epocas_y_conserva_comparacion_uniforme(self):
        x, y = 450000, 4800000
        huellas = self.huellas.iloc[[0]].copy()
        municipios = gpd.GeoDataFrame({"codigo": ["1"]}, geometry=[box(x, y, x + 3, y + 3)], crs=25830)
        referencias = {
            "positivos": [(2014, box(x, y, x + .5, y + 2)),
                          (2017, box(x, y, x + 1, y + 2)),
                          (2020, box(x, y, x + 1.5, y + 2))],
            "revisados": huellas.geometry.iloc[0],
            "ausencia_marcada": GeometryCollection(),
        }
        tabla, _ = preparar_energia(huellas, municipios, None, None, 2023, .2, 14,
                                    referencias=referencias, densidad_historica=True)
        self.assertAlmostEqual(tabla.potencia_kwp.sum(), .163 + .177 + .2 + .2)
        self.assertAlmostEqual(tabla.potencia_kwp_uniforme.sum(), .8)

        def cultivar(datos, *_args, **_kwargs):
            from paneles_solares.visualizacion.pvgis import CLAVES_PVGIS
            for clave in datos[CLAVES_PVGIS].drop_duplicates().itertuples(index=False, name=None):
                yield clave, (np.full(12, 100.), (2005, 2023))

        with patch("paneles_solares.visualizacion.estimar_energia.consultar", cultivar):
            detalle, mensual, _ = estimar(tabla, Path("."))
        self.assertAlmostEqual(detalle.produccion_kwh.sum(), 888.)
        self.assertAlmostEqual(mensual.produccion_kwh_uniforme.sum(), 960.)

    def test_distribucion_conserva_huellas_y_solamente_se_aplica_a_cubiertas(self):
        tabla = pd.DataFrame({
            "id_deteccion": list("abcd"), "codigo": ["A", "B", "B", "B"],
            "en_cubierta": [True, True, True, False],
            "inclinacion_lidar": [30., 4., np.nan, np.nan],
            "azimut_lidar": [180., np.nan, np.nan, np.nan],
            "area_horizontal_m2": [2., 1., 12., 8.], "area_bruta_m2": [3., 1., 15., 9.],
        })
        piezas, perfiles = aplicar_geometria(tabla, "cubiertas")
        self.assertEqual(len(perfiles), 2)
        por_huella = piezas.groupby("id_deteccion")
        for area in ["area_horizontal_m2", "area_bruta_m2"]:
            np.testing.assert_allclose(por_huella[area].sum(), tabla[area])
        np.testing.assert_allclose(por_huella.proporcion_geometria.sum(), 1.)
        self.assertEqual(por_huella.origen_geometria.first()["d"], "referencia_plana")
        self.assertEqual(por_huella.inclinacion_pvgis.first()["b"], 0)
        self.assertEqual(por_huella.inclinacion_aplicada.first()["b"], 4)
        cubierta = piezas.loc[piezas.id_deteccion.eq("c")]
        estimada = (cubierta.area_horizontal_m2 / np.cos(np.deg2rad(cubierta.inclinacion_aplicada))).sum()
        self.assertAlmostEqual(estimada, 4 * (2 / np.cos(np.deg2rad(30)) + 1 / np.cos(np.deg2rad(4))))

    def test_publicar_protege_el_detalle_de_series_horarias_persistidas(self):
        tabla, _ = preparar_energia(self.huellas, self.municipios, None, None, 2023, .2, 14)
        tabla["produccion_kwh"] = 0.
        municipios = self.municipios.assign(municipio=["A", "B"])
        with tempfile.TemporaryDirectory() as carpeta:
            salida = Path(carpeta)
            detalle = salida / "energia_paneles.csv"
            detalle.write_text("detalle previo", encoding="utf-8")
            horas = salida / "horarias" / "2023"
            horas.mkdir(parents=True)
            (horas / "procedencia.json").write_text(json.dumps({"detalle_sha256": huella_archivo(detalle)}))
            with self.assertRaisesRegex(ValueError, "series de otro cálculo"):
                publicar(tabla, pd.DataFrame(), municipios, self.huellas, self.huellas.union_all(),
                         {"anio": 2023, "alcance": "prueba"}, salida, None, None, None, .2, 14, None)
            self.assertEqual(detalle.read_text(encoding="utf-8"), "detalle previo")
