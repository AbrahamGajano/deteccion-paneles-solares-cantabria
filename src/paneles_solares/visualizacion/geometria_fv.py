"""Escenarios de geometría para superficies sin un plano LiDAR aceptado."""

import numpy as np
import pandas as pd


def perfiles_cubiertas(tabla):
    """Resume la distribución conjunta observada en cubiertas por sector.

    Los pesos son por proyección horizontal. La potencia de cada sector suma
    las secantes individuales. Para PVGIS se usa la inclinación media,
    ponderada por el área inclinada, en el centro del sector de 90 grados.
    """
    donantes = tabla[tabla.en_cubierta & tabla.inclinacion_lidar.notna()].copy()
    if donantes.codigo.nunique() < 2:
        return []
    azimut = donantes.azimut_lidar.fillna(0)
    sector = (np.floor((azimut + 45) / 90) % 4).astype(int)
    donantes["sector"] = sector.where(donantes.azimut_lidar.notna(), -1)
    donantes["modulos"] = donantes.area_horizontal_m2 / np.cos(np.deg2rad(donantes.inclinacion_lidar))
    registros = []
    for sentido, grupo in donantes.groupby("sector"):
        area = grupo.area_horizontal_m2.sum()
        factor = grupo.modulos.sum() / area
        media = np.average(grupo.inclinacion_lidar, weights=grupo.modulos)
        registros.append({
            "sector": int(sentido), "proporcion_geometria": float(area / donantes.area_horizontal_m2.sum()),
            "inclinacion_aplicada": float(np.rad2deg(np.arccos(min(1., 1 / factor)))),
            "inclinacion_pvgis": int(5 * np.floor(media / 5 + .5)) if sentido >= 0 else 0,
            "aspecto_pvgis": int(90 * sentido - 180) if sentido >= 0 else 0,
            "n_donantes": int(grupo.id_deteccion.nunique()),
            "area_donante_m2": float(area),
        })
    return registros


def aplicar_geometria(tabla, metodo):
    """Conserva la proyección y separa planos observados y escenarios."""
    if metodo not in ("cubiertas", "plana"):
        raise ValueError("Método de geometría desconocido")
    tabla = tabla.copy()
    medido = tabla.inclinacion_lidar.notna()
    tabla["origen_geometria"] = np.where(medido, "lidar", "referencia_plana")
    tabla["proporcion_geometria"] = 1.
    tabla["inclinacion_aplicada"] = tabla.inclinacion_lidar.fillna(0.)
    orientado = tabla.azimut_lidar.notna()
    pasos = 5 * np.floor(tabla.inclinacion_aplicada / 5 + .5)
    tabla["inclinacion_pvgis"] = pasos.where(orientado, 0).astype(int)
    aspecto = ((15 * np.floor((tabla.azimut_lidar.fillna(180) - 180) / 15 + .5) + 180) % 360) - 180
    tabla["aspecto_pvgis"] = aspecto.where(tabla.inclinacion_pvgis.gt(0), 0).astype(int)

    perfiles = perfiles_cubiertas(tabla) if metodo == "cubiertas" else []
    imputables = ~medido & tabla.en_cubierta
    if not perfiles or not imputables.any():
        return tabla, []
    porciones = []
    for perfil in perfiles:
        parte = tabla.loc[imputables].assign(
            origen_geometria="distribucion_cubiertas",
            **{col: perfil[col] for col in ("proporcion_geometria", "inclinacion_aplicada",
                                           "inclinacion_pvgis", "aspecto_pvgis")},
        )
        parte[["area_horizontal_m2", "area_bruta_m2"]] *= perfil["proporcion_geometria"]
        porciones.append(parte)
    salida = pd.concat([tabla.loc[~imputables], *porciones], ignore_index=True)
    return salida, perfiles
