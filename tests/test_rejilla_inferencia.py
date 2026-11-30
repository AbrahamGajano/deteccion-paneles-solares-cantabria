"""Rejilla física y tamaño de máscara después de deshacer el remuestreo."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from affine import Affine

from paneles_solares.geografia.ortofotos import rejilla_tesela
from paneles_solares.modelos.indicadores_unet import predecir_lote, vectorizar_mascara
from shapely.geometry import box


class PruebasRejilla(unittest.TestCase):

    def test_rejillas_admitidas_conservan_el_area_del_pixel_nativo(self):
        class ModeloSimple(torch.nn.Module):
            def forward(self, x):
                assert x.shape[-2:] == (512, 512)
                return torch.ones_like(x[:, :1])

        for paso, esperado in ((.15, 512), (.20, 384), (.25, 307)):
            with self.subTest(paso=paso):
                afine = Affine(paso, 0, 450000, 0, -paso, 4800000)
                tam = rejilla_tesela(SimpleNamespace(transform=afine, name="tif"))
                self.assertEqual(tam, esperado)
                rgb = np.zeros((60, 100, 3), dtype=np.uint8)
                mascara, = predecir_lote(ModeloSimple(), torch.device("cpu"), [rgb], tam)
                self.assertEqual(mascara.shape, rgb.shape[:2])
                zona = box(450000, 4800000 - 60 * paso, 450000 + 100 * paso, 4800000)
                registro = SimpleNamespace(tile_id="t", tif="t", num_edificios=0)
                poligono, = vectorizar_mascara(mascara, afine, zona, registro, zona.boundary, 2023)
                self.assertAlmostEqual(poligono["area_m2"], 60 * 100 * paso**2, places=6)
                self.assertEqual(poligono["anio"], 2023)
