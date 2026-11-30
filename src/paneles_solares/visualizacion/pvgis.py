"""Consultas reproducibles de PVGIS para una referencia de 1 kWp."""

import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL_PVGIS = "https://re.jrc.ec.europa.eu/api/v5_3"
BASE_RADIACION = "PVGIS-SARAH3"
CLAVES_PVGIS = ["latitud", "longitud", "inclinacion_pvgis", "aspecto_pvgis", "perdidas_pct"]


def parametros(fila, anio_meteo=None):
    datos = dict(
        lat=float(fila.latitud), lon=float(fila.longitud),
        angle=int(fila.inclinacion_pvgis), aspect=int(fila.aspecto_pvgis),
        loss=float(fila.perdidas_pct), peakpower=1, pvtechchoice="crystSi",
        mountingplace="free", usehorizon=1, outputformat="json", raddatabase=BASE_RADIACION,
    )
    if anio_meteo is not None:
        datos.update(startyear=anio_meteo, endyear=anio_meteo, pvcalculation=1, trackingtype=0)
    return datos


def mensual(respuesta):
    registros = respuesta["outputs"]["monthly"]["fixed"]
    meses = {int(fila["month"]): float(fila["E_m"]) for fila in registros}
    if len(registros) != 12 or set(meses) != set(range(1, 13)):
        raise ValueError("PVGIS no devolvió los doce meses")
    valores = np.array([meses[m] for m in range(1, 13)])
    if not np.isfinite(valores).all() or np.any(valores < 0):
        raise ValueError("Energía mensual de PVGIS inválida")
    meteo = respuesta["inputs"]["meteo_data"]
    if meteo["radiation_db"] != BASE_RADIACION:
        raise ValueError("La respuesta usa otra base de radiación")
    return valores, (int(meteo["year_min"]), int(meteo["year_max"]))


def normalizar_serie_horaria(respuesta, anio_meteo):
    """Potencia en kW por 1 kWp, sobre horas UTC de un año completo."""
    datos = pd.DataFrame(respuesta["outputs"]["hourly"])
    fechas = pd.to_datetime(datos.time, format="%Y%m%d:%H%M", utc=True).dt.floor("h")
    serie = pd.Series(datos.P.to_numpy(dtype=float) / 1000, index=pd.DatetimeIndex(fechas)).sort_index()
    serie.index.name = "fecha_utc"
    esperadas = pd.date_range(
        f"{anio_meteo}-01-01", f"{anio_meteo + 1}-01-01", freq="h", inclusive="left", tz="UTC",
    )
    if not serie.index.equals(esperadas):
        raise ValueError("PVGIS no devolvió un año horario completo y sin duplicados")
    if not np.isfinite(serie).all() or serie.lt(0).any():
        raise ValueError("Potencias horarias de PVGIS inválidas")
    return serie


def referencia(cache, servicio, consulta, solo_cache=False):
    clave = json.dumps([URL_PVGIS, servicio, consulta], sort_keys=True)
    ruta = cache / f"{hashlib.sha256(clave.encode()).hexdigest()}.json.gz"
    valida = mensual if servicio == "PVcalc" else (
        lambda datos: normalizar_serie_horaria(datos, consulta["startyear"])
    )
    if ruta.is_file():
        with gzip.open(ruta, "rt", encoding="utf-8") as entrada:
            datos = json.load(entrada)
        if datos["clave"] != clave:
            raise ValueError(f"Clave de caché incompatible en {ruta}")
        return valida(datos["respuesta"])
    if solo_cache:
        raise FileNotFoundError(f"Falta consulta PVGIS en caché: {clave}")
    with requests.Session() as sesion:
        reintentos = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        sesion.mount("https://", HTTPAdapter(max_retries=reintentos))
        respuesta = sesion.get(f"{URL_PVGIS}/{servicio}", params=consulta, timeout=(12, 60))
        respuesta.raise_for_status()
        datos = respuesta.json()
    resultado = valida(datos)
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as archivo:
        temporal = ruta.parent / archivo.name
    try:
        with gzip.open(temporal, "wt", encoding="utf-8") as salida:
            json.dump({"clave": clave, "respuesta": datos}, salida)
        temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)
    return resultado


def consultar(tabla, cache, anio_meteo=None, solo_cache=False, trabajadores=4):
    """Comparte respuestas idénticas entre piezas y devuelve sus claves completas."""
    unicas = tabla[CLAVES_PVGIS].drop_duplicates()
    servicio = "PVcalc" if anio_meteo is None else "seriescalc"
    filas = list(unicas.itertuples(index=False))
    print(f"PVGIS {servicio}: {len(filas)} referencias", flush=True)

    def obtener(fila):
        return referencia(cache, servicio, parametros(fila, anio_meteo), solo_cache)

    with ThreadPoolExecutor(max_workers=trabajadores) as ejecutor:
        for n, (fila, rendimiento) in enumerate(zip(filas, ejecutor.map(obtener, filas)), 1):
            if n % 50 == 0:
                print(f"PVGIS {n}/{len(filas)}", flush=True)
            yield tuple(fila), rendimiento
