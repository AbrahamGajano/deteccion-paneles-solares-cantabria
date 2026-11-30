"""Pruebas de unidades, calendario y agregación horaria regional."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from paneles_solares.visualizacion.pvgis import CLAVES_PVGIS, normalizar_serie_horaria
from paneles_solares.visualizacion.series_temporales import series


class PruebasSeries(unittest.TestCase):

    def test_bisiesto_en_utc_y_conversion_de_w(self):
        horas = pd.date_range("2020-01-01", "2021-01-01", freq="h", inclusive="left", tz="UTC")
        respuesta = {"outputs": {"hourly": [{"time": h.strftime("%Y%m%d:%H11"), "P": 500} for h in horas]}}
        serie = normalizar_serie_horaria(respuesta, 2020)
        self.assertEqual(len(serie), 8784)
        self.assertEqual(serie.sum(), 4392)
        respuesta["outputs"]["hourly"][-1] = respuesta["outputs"]["hourly"][0]
        with self.assertRaises(ValueError):
            normalizar_serie_horaria(respuesta, 2020)

    def test_series_regional_y_municipal_concilian(self):
        datos = pd.DataFrame([
            ("A", 43., -4., 0, 0, 14., 2.),
            ("B", 43., -4., 0, 0, 14., 3.),
        ], columns=["codigo", *CLAVES_PVGIS, "potencia_kwp"])
        horas = pd.date_range("2023-01-01", periods=8760, freq="h", tz="UTC", name="fecha_utc")
        curva = pd.Series(.5, index=horas)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            datos.to_csv(base / "energia_paneles.csv", index=False)
            destino = base / "horarias"
            with patch("paneles_solares.visualizacion.series_temporales.consultar",
                       return_value=[((43., -4., 0, 0, 14.), curva)]):
                total = series(datos, destino, base / "cache", 2023, detalle_entrada=base / "energia_paneles.csv")
            self.assertAlmostEqual(total, 8760 * 2.5)
            anual = pd.read_csv(destino / "anual_municipal.csv")
            self.assertEqual(dict(zip(anual.codigo, anual.produccion_kwh)), {"A": 8760., "B": 13140.})
