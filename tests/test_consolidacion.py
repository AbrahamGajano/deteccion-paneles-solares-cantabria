import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import geopandas as gpd
import pandas as pd
from shapely import box
from pyproj import CRS

from paneles_solares.datos.inventario import area_en_edificios, densidad_municipal
from paneles_solares.datos.tecnologia import aplicar_tecnologia, fracciones_previas, referencias_previas, resumen_observado
from paneles_solares.rutas import huella_archivo
from paneles_solares.visualizacion.estimar_energia import potencias_para_energia
from paneles_solares.visualizacion.panel_indicadores import regenerar_panel


class Consolidacion(unittest.TestCase):
    def test_area_sobre_edificios_con_solapes(self):
        crs = 25830
        huellas = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(12, 0, 13, 1)], crs=crs)
        edificios = gpd.GeoDataFrame(geometry=[box(0, 0, 3, 10), box(1, 0, 5, 10)], crs=crs)
        self.assertEqual(area_en_edificios(huellas, edificios).tolist(), [50., 0.])

    def test_densidad_usa_terreno_procesado_y_distingue_sin_cobertura(self):
        municipios = gpd.GeoDataFrame({"area_horizontal_m2": [100., 0., 0.]},
                                      geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000),
                                                box(2000, 0, 3000, 1000)], crs=25830)
        medidas = densidad_municipal(municipios, box(500, 0, 1800, 1000))
        self.assertEqual(medidas.cobertura_km2.tolist(), [.5, .8, 0.])
        self.assertEqual(medidas.cobertura_pct.tolist(), [50., 80., 0.])
        self.assertEqual(medidas.densidad_m2_km2.iloc[:2].tolist(), [200., 0.])
        self.assertTrue(pd.isna(medidas.densidad_m2_km2.iloc[2]))

    def test_panel_rechaza_series_de_una_publicacion_distinta(self):
        with TemporaryDirectory() as base:
            raiz = Path(base)
            horarias = raiz / "horarias" / "2023"
            horarias.mkdir(parents=True)
            (raiz / "resumen_regional.json").write_text(json.dumps({"anio": 2023}), encoding="utf8")
            (raiz / "procedencia.json").write_text(json.dumps({"detalle_sha256": "vigente"}), encoding="utf8")
            (horarias / "procedencia.json").write_text(
                json.dumps({"detalle_sha256": "anterior", "anio_meteo": 2023}), encoding="utf8",
            )
            with self.assertRaisesRegex(ValueError, "no corresponden"):
                regenerar_panel(raiz)

    def test_totales_manuales_por_union_y_por_vuelo(self):
        total = resumen_observado([
            (SimpleNamespace(anio=2014, estado="positiva"), box(0, 0, 5, 5), [box(1, 1, 3, 3)]),
            (SimpleNamespace(anio=2014, estado="positiva"), box(2, 0, 7, 5), [box(2, 1, 4, 3)]),
            (SimpleNamespace(anio=2017, estado="ausente"), box(0, 0, 5, 5), []),
        ])
        self.assertEqual(total[2014], {"recortes": 2, "positivos": 2, "cobertura_m2": 35, "area_m2": 6})
        self.assertEqual(total[2017], {"recortes": 1, "positivos": 0, "cobertura_m2": 25, "area_m2": 0})

    def test_anotacion_manual_georreferenciada_y_ausencia(self):
        with TemporaryDirectory() as base:
            raiz = Path(base)
            ficha = dict(anio=2014, xmin=0, ymin=0, xmax=10, ymax=10, ancho=10, alto=10,
                         revision_completa=True, crs="EPSG:25830")
            filas = []
            for nombre, formas in (("positiva", [{"label": "panel_solar", "points": [[1,1],[3,1],[3,3],[1,3]]}]),
                                   ("ausente", [])):
                origen = raiz / f"{nombre}.json"
                origen.write_text(json.dumps(dict(imageWidth=10, imageHeight=10, shapes=formas)), encoding="utf8")
                filas.append(dict(ficha, ventana=nombre, estado=nombre, anotacion=origen.name,
                                  anotacion_sha256=huella_archivo(origen)))
            manifiesto = raiz / "manifest.csv"
            pd.DataFrame(filas).to_csv(manifiesto, index=False)
            referencias, info = referencias_previas(manifiesto, 2023, CRS.from_epsg(25830))
            self.assertEqual(referencias["positivos"][0][1].bounds, (1., 7., 3., 9.))
            self.assertEqual(referencias["ausencia_marcada"].area, 100)
            self.assertEqual(info["recortes_revisados"], 2)
            origen.write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Contenido distinto"):
                referencias_previas(manifiesto, 2023, CRS.from_epsg(25830))

    def test_ampliacion_no_hereda_antiguedad_del_area_antigua(self):
        piezas = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 1), box(15, 0, 17, 1)], crs=25830)
        fracciones = fracciones_previas(piezas, [(2014, box(0, 0, 4, 1)), (2020, box(2, 0, 7, 1))])
        self.assertEqual(fracciones.to_numpy().tolist(), [[.4, .3], [0, 0]])
        tabla = pd.DataFrame({"area_modulos_estimada_m2": [10., 2.], "area_horizontal_m2": [10., 2.],
                              "potencia_kwp": [2., .4], "perdidas_pct": [14., 14.],
                              "fraccion_revisada_previa": [.8, 0.], "fraccion_ausencia_marcada": [.1, 0.]})
        aplicar_tecnologia(tabla, 2023, fracciones)
        self.assertAlmostEqual(tabla.nominal_kwp_persistencia_alta.iloc[0], 4 * .163 + 3 * .200 + 3 * .218)
        efectiva = 4 * .163 * .995**9 + 3 * .200 * .995**3 + 3 * .218
        self.assertAlmostEqual(tabla.efectiva_kw_persistencia_alta.iloc[0], efectiva)
        self.assertAlmostEqual(potencias_para_energia(tabla)["produccion_kwh_persistencia_alta"].iloc[0], efectiva / .95)
        self.assertAlmostEqual(tabla.nominal_kwp_persistencia_baja.iloc[1], 2 * .147)
        self.assertAlmostEqual(tabla.nominal_kwp_persistencia_alta.iloc[1], 2 * .218)
        self.assertAlmostEqual(tabla.area_sin_fecha_inferida_m2.iloc[1], 2)
        self.assertAlmostEqual(tabla.area_ausencia_marcada_m2.iloc[0], 1)
        self.assertAlmostEqual(tabla.nominal_kwp_renovacion_alta.iloc[0], 10 * .218)
        self.assertEqual(tabla.potencia_kwp.tolist(), [2., .4])
