"""Lectura de las ventanas RGB descritas en los manifiestos PNOA."""

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


def leer_tesela(registro: Mapping, carpeta_pnoa: Path, metadatos=None) -> np.ndarray:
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
        divisor = divisor_rgb(ortofoto, (metadatos or {}).get(str(registro["tif"])))
        return rgb_byte(leer_rgb(ortofoto, ventana), divisor)


def leer_rgb(tif, ventana):
    return np.moveaxis(tif.read([1, 2, 3], window=ventana), 0, -1)


def rgb_byte(rgb, divisor):
    return np.rint(rgb / divisor).astype(np.uint8) if divisor != 1 else rgb


def rejilla_tesela(tif):
    """Mantiene unos 76,8 m de contexto y la afín original de la ortofoto."""
    a, b, _, d, e, _, *_ = tif.transform
    if b != 0 or d != 0 or not np.isfinite(a) or a <= 0 or not np.isclose(a, -e, atol=0):
        raise ValueError(f"Se requieren píxeles cuadrados en una rejilla norte-arriba: {tif.name}")
    return max(1, round(76.8 / a))


def id_tesela(tif, fila, columna, anio):
    """Identifica una ventana con el año del vuelo y la hoja TIFF completa."""
    return f"{Path(tif).name}__{anio}_f{fila}_c{columna}"


def validar_anio_indice(indice, anio):
    """El índice anterior al cambio de formato corresponde a la campaña 2023."""
    if "anio" in indice:
        correcto = indice.anio.eq(anio).all()
    else:
        correcto = anio == 2023
    if not correcto:
        raise ValueError(f"El índice de teselas no corresponde a la campaña {anio}")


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
