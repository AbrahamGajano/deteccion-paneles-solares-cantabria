"""Lectura de las ventanas RGB descritas en los manifiestos PNOA."""

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


def leer_tesela(registro: Mapping, carpeta_pnoa: Path) -> np.ndarray:
    """Lee solamente el recorte indicado por una fila del índice de teselas.

    Args:
        registro: Diccionario o fila del manifest con tif, fila, columna, ancho y alto.
        carpeta_pnoa: Carpeta que contiene las ortofotos originales.

    Returns:
        np.ndarray: Imagen RGB con dimensiones alto × ancho × canales.
    """

    ruta = carpeta_pnoa / str(registro["tif"])

    ventana = Window(
        col_off=int(registro["columna"]),
        row_off=int(registro["fila"]),
        width=int(registro["ancho"]),
        height=int(registro["alto"]),
    )

    with rasterio.open(ruta) as ortofoto:
        imagen = ortofoto.read([1, 2, 3], window=ventana)

    # Rasterio devuelve canales × alto × ancho; las imágenes usan los canales al final.
    return np.moveaxis(imagen, 0, -1)


def rejilla_tesela(tif):
    """Mantiene unos 76,8 m de contexto y la afín original de la ortofoto."""
    a, b, _, d, e, _, *_ = tif.transform
    resolucion = next((r for r in (0.15, 0.20, 0.25) if np.allclose((a, -e), (r, r))), None)
    if b != 0 or d != 0 or resolucion is None:
        raise ValueError(f"Ortofoto sin rejilla norte-arriba compatible (15, 20 o 25 cm): {tif.name}")
    return round(76.8 / resolucion)


def comprobar_metadatos(ortofotos, documento, anio):
    """Valida que el manifiesto de adquisición identifique todos los TIFF del año."""
    metadatos = json.loads(documento.read_text(encoding="utf-8-sig"))
    hojas = {p.name for p in ortofotos.iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff")}
    if metadatos["anio"] != anio or not hojas or hojas != set(metadatos["hojas"]):
        raise ValueError("Los metadatos deben identificar el año y cada TIFF de la carpeta")
    for fechas in metadatos["hojas"].values():
        desde, hasta = (date.fromisoformat(fechas[campo]) for campo in ("desde", "hasta"))
        if desde.year != anio or hasta.year != anio or desde > hasta:
            raise ValueError("Las fechas de adquisición deben corresponder a la campaña")
    return metadatos


def divisor_rgb(tif, metadatos=None):
    """Acepta RGB byte o RGB de 16 bits con escalado explícito de rango completo."""
    divisor = (metadatos or {}).get("divisor_rgb", 1)
    tipo = ("uint8",) * 3 if divisor == 1 else ("uint16",) * 3
    if divisor not in (1, 257) or tif.count < 3 or tif.dtypes[:3] != tipo:
        raise ValueError(f"Radiometría RGB incompatible en {tif.name}. Use divisor_rgb 1 (8 bits) o 257 (16 bits de rango completo).")
    return divisor
