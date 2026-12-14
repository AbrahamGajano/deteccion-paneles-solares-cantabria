"""Revisión explícita, radiometría y protección de las muestras georreferenciadas."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from shapely import STRtree, unary_union
from shapely.geometry import Polygon, box

from paneles_solares.datos.coleccion import cargar_manifest, guardar_manifest, nueva_fila
from paneles_solares.datos.decidir_dataset import decidir_dataset
from paneles_solares.etiquetado.abrir_revision import primera_pendiente
from paneles_solares.etiquetado.guardado_labelme import ArchivosLabelMe
from paneles_solares.etiquetado.incorporar_labeling import incorporar
from paneles_solares.etiquetado.preetiquetar import (
    formas_labelme, recortes_georreferenciados, ventanas_disponibles, ventanas_reservadas,
)
from paneles_solares.geografia.ortofotos import id_tesela, leer_tesela, rejilla_tesela, validar_anio_indice


class Preetiquetado(unittest.TestCase):
    def test_solo_incorpora_anotaciones_confirmadas_y_preserva_negativo_dificil(self):
        with TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            lote, pool = raiz / "lote", raiz / "pool"
            imagenes = lote / "images"
            imagenes.mkdir(parents=True)
            (lote / "lote.json").write_text("{}", encoding="utf-8")
            propuestas = []
            for tile_id, revisada, instancias in (("pendiente", False, 1), ("falso_positivo", True, 1),
                                                  ("negativa_facil", True, 0), ("texto", "true", 1)):
                Image.new("RGB", (4, 4)).save(imagenes / f"{tile_id}.png")
                (imagenes / f"{tile_id}.json").write_text(json.dumps({
                    "imagePath": f"{tile_id}.png", "imageWidth": 4, "imageHeight": 4,
                    "flags": {"revisada": revisada}, "shapes": [],
                }), encoding="utf-8")
                propuestas.append(nueva_fila({"tile_id": tile_id, "propuesta_instancias": instancias},
                                             "preetiquetado_unet"))
            guardar_manifest(pd.DataFrame(propuestas), lote / "manifest.csv")
            self.assertEqual(incorporar(lote, pool, preetiquetadas=True), (2, 2))
            self.assertEqual(incorporar(lote, pool, preetiquetadas=True), (0, 2))
            resultado = cargar_manifest(pool / "manifest.csv").set_index("tile_id")
            self.assertEqual(resultado.uso.to_dict(), {"falso_positivo": "pendiente", "negativa_facil": "no_usar"})
            decidido = decidir_dataset(resultado.reset_index()).set_index("tile_id")
            self.assertEqual(decidido.uso.to_dict(), {"falso_positivo": "train", "negativa_facil": "no_usar"})
            self.assertTrue((imagenes / "pendiente.json").exists())

    def test_tiff_16_bits_conserva_rejilla_y_reserva_del_dataset(self):
        with TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            tif = raiz / "vuelo.tif"
            rgb = np.arange(60, dtype=np.uint16).reshape(3, 4, 5) * 257
            with rasterio.open(tif, "w", driver="GTiff", width=5, height=4, count=3,
                               dtype="uint16", crs=25830, transform=from_origin(400000, 4800000, .32, .32)) as hoja:
                hoja.write(rgb)
                self.assertEqual(rejilla_tesela(hoja), 240)
            registro = {"tif": tif.name, "fila": 0, "columna": 1, "ancho": 3, "alto": 2}
            leida = leer_tesela(registro, raiz, {tif.name: {"divisor_rgb": 257}})
            np.testing.assert_array_equal(leida, np.moveaxis(rgb[:, :2, 1:4] // 257, 0, -1))
            with self.assertRaises(ValueError):
                leer_tesela(registro, raiz)
            reserva = nueva_fila(registro, "legado")
            reserva["uso"] = "test"
            reservadas = ventanas_reservadas(pd.DataFrame([reserva]), raiz)
            self.assertAlmostEqual(reservadas.geometries[0].area, 6 * .32**2, places=7)
            self.assertNotEqual(id_tesela(tif, 0, 1, 2023), id_tesela(tif, 0, 1, 2026))
            with self.assertRaises(ValueError):
                validar_anio_indice(pd.DataFrame({"anio": [2023]}), 2026)

    def test_los_poligonos_preservan_los_huecos_de_la_propuesta(self):
        mascara = np.ones((5, 6), dtype=bool)
        mascara[1:4, 1:4] = False
        poligonos = [Polygon(forma["points"]) for forma in formas_labelme(mascara)]
        self.assertEqual(len(poligonos), 2)
        self.assertAlmostEqual(unary_union(poligonos).area, mascara.sum())

    def test_simplifica_un_borde_escalonado_sin_perder_la_huella(self):
        mascara = np.zeros((50, 50), dtype=bool)
        mascara[5:45, 5:45] = True
        mascara[4, 5:45:2] = True
        propuesta, = formas_labelme(mascara)
        poligono = Polygon(propuesta["points"])
        pixeles = [Polygon([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)])
                   for y, x in zip(*np.nonzero(mascara))]
        original = unary_union(pixeles)
        self.assertLessEqual(len(propuesta["points"]), 8)
        self.assertGreaterEqual(original.intersection(poligono).area / original.union(poligono).area, .95)

    def test_reanuda_en_orden_natural_y_salta_las_revisadas(self):
        with TemporaryDirectory() as temporal:
            carpeta = Path(temporal)
            for orden, revisada in ((1, True), (2, False), (10, False)):
                png = carpeta / f"tesela_{orden}.png"
                png.touch()
                png.with_suffix(".json").write_text(json.dumps({"flags": {"revisada": revisada}}), encoding="utf-8")
            self.assertEqual(primera_pendiente(carpeta).name, "tesela_2.png")

    def test_descarta_solapes_con_otro_identificador_y_permite_tocar_por_el_borde(self):
        anterior = pd.DataFrame([{
            "tile_id": "tesela_antigua", "crs": "EPSG:25830",
            "xmin": 0, "ymin": 0, "xmax": 8, "ymax": 8,
        }])
        with TemporaryDirectory() as temporal:
            carpeta = Path(temporal)
            ocupadas = STRtree(recortes_georreferenciados(anterior, carpeta))
            reservadas = STRtree([box(30, 0, 38, 8)])
            candidatas = [
                {"ventana": "solapada", "xmin": 6, "ymin": 0, "xmax": 14, "ymax": 8},
                {"ventana": "borde", "xmin": 8, "ymin": 0, "xmax": 16, "ymax": 8},
                {"ventana": "sin_png", "xmin": 16, "ymin": 0, "xmax": 24, "ymax": 8},
                {"ventana": "reserva", "xmin": 26, "ymin": 0, "xmax": 34, "ymax": 8},
            ]
            for nombre in ("solapada", "borde", "reserva"):
                (carpeta / f"{nombre}.png").touch()
            self.assertEqual(list(ventanas_disponibles(candidatas, carpeta, ocupadas, reservadas)), [candidatas[1]])

    def test_recupera_el_guardado_de_labelme_si_falla_el_reemplazo_de_windows(self):
        with TemporaryDirectory() as temporal:
            imagenes = Path(temporal) / "images"
            imagenes.mkdir()
            destino = imagenes / "tesela.json"
            temporal_labelme = imagenes / "tesela.json.tmp"
            anterior = b'{"flags":{"revisada":false},"shapes":[]}'
            actualizado = b'{"flags":{"revisada":true},"shapes":[]}'
            destino.write_bytes(anterior)
            temporal_labelme.write_bytes(actualizado)
            error = FileNotFoundError("Windows no pudo reemplazar el archivo")
            error.winerror = 3
            archivos = ArchivosLabelMe(imagenes)

            with patch("os.replace", side_effect=error), patch.object(
                archivos, "_aplicar", side_effect=OSError("interrupción"),
            ):
                with self.assertRaises(OSError):
                    archivos.replace(temporal_labelme, destino)
            self.assertEqual(destino.read_bytes(), anterior)

            destino.write_bytes(b'{"flags":')
            ArchivosLabelMe(imagenes).recuperar()
            self.assertEqual(destino.read_bytes(), actualizado)

            with patch("os.replace", side_effect=error):
                with self.assertRaises(FileNotFoundError):
                    archivos.replace(temporal_labelme, Path(temporal) / destino.name)
