"""Escala las respuestas horarias de PVGIS con las potencias del mismo inventario."""

import numpy as np
import pandas as pd

from paneles_solares.rutas import guardar_json_atomico, huella_archivo
from paneles_solares.visualizacion.estimar_energia import potencias_para_energia
from paneles_solares.visualizacion.pvgis import CLAVES_PVGIS, consultar


def publicar_curvas(acumuladas, salida):
    salida.mkdir(parents=True, exist_ok=True)
    indice = acumuladas.index
    regional = acumuladas.sum(axis=1).rename("potencia_kw")
    regional.to_frame().assign(energia_kwh=regional).to_csv(salida / "horaria_regional.csv")
    if len(acumuladas.columns):
        detalle = acumuladas.rename_axis(columns="codigo").stack().rename("potencia_kw").reset_index()
    else:
        detalle = pd.DataFrame({"fecha_utc": indice[:0], "codigo": pd.Series(dtype=str),
                                "potencia_kw": pd.Series(dtype=float)})
    detalle["energia_kwh"] = detalle.potencia_kw
    detalle.to_csv(salida / "horaria_municipal.csv.gz", index=False)
    mensual = detalle.groupby(["codigo", detalle.fecha_utc.dt.month.rename("mes")]).energia_kwh.sum()
    anual = mensual.groupby("codigo").sum()
    if not np.isclose(anual.sum(), regional.sum(), atol=1e-5, rtol=0):
        raise ValueError("Los agregados horarios, mensuales y anuales no concilian")
    mensual.rename("produccion_kwh").to_csv(salida / "mensual_municipal.csv")
    anual.rename("produccion_kwh").to_csv(salida / "anual_municipal.csv")
    return float(regional.sum())


def series(tabla, salida, cache, anio_meteo, solo_cache=False, *, detalle_entrada):
    """Escribe las series UTC de ambos escenarios a partir de las mismas referencias."""
    indice = pd.date_range(
        f"{anio_meteo}-01-01", f"{anio_meteo + 1}-01-01",
        freq="h", inclusive="left", tz="UTC", name="fecha_utc",
    )
    potencias_referencia = potencias_para_energia(tabla)
    tabla = tabla.assign(**potencias_referencia)
    campos = {n: salida / n.removeprefix("produccion_kwh_") for n in potencias_referencia}
    campos["produccion_kwh"] = salida
    municipios = sorted(tabla.codigo.unique())
    acumuladas = {n: pd.DataFrame(0., index=indice, columns=municipios) for n in campos}
    potencias = tabla.groupby(CLAVES_PVGIS + ["codigo"])[list(campos)].sum()
    for clave, curva in consultar(tabla, cache, anio_meteo, solo_cache):
        if not curva.index.equals(indice):
            raise ValueError("La referencia horaria no coincide con el eje UTC común")
        for codigo, fila in potencias.loc[clave].iterrows():
            for nombre in campos:
                acumuladas[nombre][codigo] += curva * fila[nombre]
    totales = {n: publicar_curvas(acumuladas[n], destino) for n, destino in campos.items()}
    guardar_json_atomico(salida / "procedencia.json", {
        "anio_meteo": anio_meteo, **totales,
        "n_horas": len(indice), "tiempo": "UTC. La potencia de referencia se escala por escenario. Muestra de una hora.",
        "detalle_sha256": huella_archivo(detalle_entrada),
    }, indent=2)
    return totales["produccion_kwh"]
