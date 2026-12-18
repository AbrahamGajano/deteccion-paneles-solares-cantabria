"""Sensibilidad tecnológica condicionada por evidencia espacial y antigüedad."""

from collections import defaultdict

import numpy as np
import pandas as pd
import shapely
from rasterio.transform import from_bounds

from paneles_solares.datos.anotaciones import excluida, leer_anotacion
from paneles_solares.rutas import huella_archivo, ruta_registrada


CAMPANIAS_MANUALES = (2014, 2017, 2020)
# CETO 2022 y CETO 2025. Referencias de mercado, no límites de catálogo.
DENSIDADES_MERCADO = {2010: .147, 2014: .163, 2017: .177, 2020: .200, 2023: .218}
DEGRADACION = (.005, .009)
RETENCION_MEDIA_PVGIS = .95
ESCENARIOS = ("persistencia_baja", "persistencia_alta", "renovacion_alta")
MAGNITUDES_TEC = ["area_evidencia_previa_m2", "area_sin_fecha_inferida_m2",
                 "area_revisada_previa_m2", "area_ausencia_marcada_m2"] + [
    f"{magnitud}_{escenario}" for escenario in ESCENARIOS for magnitud in ("nominal_kwp", "efectiva_kw")
]


def anio_densidad(anio):
    """Usa la referencia de mercado más reciente disponible hasta ese año."""
    anteriores = [referencia for referencia in DENSIDADES_MERCADO if referencia <= anio]
    if not anteriores:
        raise ValueError(f"No hay densidad de mercado documentada para {anio}")
    return max(anteriores)


def ventanas_revisadas(manifiesto, anio, crs):
    """Valida y entrega cada recorte LabelMe y sus polígonos en la cuadrícula original."""
    filas = pd.read_csv(manifiesto)
    if (not pd.api.types.is_integer_dtype(filas.anio) or filas.duplicated(["anio", "ventana"]).any() or
            not pd.api.types.is_bool_dtype(filas.revision_completa)):
        raise ValueError("El manifiesto contiene campañas o ventanas manuales incompatibles")
    for fila in filas.loc[filas.anio.lt(anio)].itertuples(index=False):
        if not fila.revision_completa or fila.estado not in {"positiva", "ausente"}:
            continue
        limites = (fila.xmin, fila.ymin, fila.xmax, fila.ymax)
        if (fila.crs != crs.to_string() or not np.isfinite(limites).all() or
                fila.xmin >= fila.xmax or fila.ymin >= fila.ymax or min(fila.ancho, fila.alto) <= 0):
            raise ValueError(f"Georreferencia histórica inválida: {fila.ventana}")
        origen = manifiesto.parent / fila.anotacion
        if huella_archivo(origen) != fila.anotacion_sha256:
            raise ValueError(f"Contenido distinto del anotado en el manifiesto: {fila.anotacion}")
        datos = leer_anotacion(origen)
        if (excluida(datos) or (datos["imageWidth"], datos["imageHeight"]) != (fila.ancho, fila.alto) or
                bool(datos["shapes"]) != (fila.estado == "positiva")):
            raise ValueError(f"La anotación no coincide con su ficha: {fila.anotacion}")
        ventana = shapely.box(*limites)
        afine = from_bounds(*limites, fila.ancho, fila.alto)
        poligonos = []
        for forma in datos["shapes"]:
            geometria = shapely.make_valid(shapely.Polygon([afine * p for p in forma["points"]]))
            poligonos.extend(p for p in shapely.get_parts(geometria) if p.area > 0)
        yield fila, ventana, poligonos


def referencias_previas(manifiesto, anio, crs):
    """Agrupa los polígonos originales por año para cruzarlos con el parque visible."""
    positivos, revisados, ausencias = defaultdict(list), [], []
    for fila, ventana, poligonos in ventanas_revisadas(manifiesto, anio, crs):
        revisados.append(ventana)
        if fila.estado == "ausente":
            ausencias.append(ventana)
        else:
            positivos[fila.anio].extend(poligonos)
    referencias = {
        "positivos": [(a, shapely.union_all(positivos[a])) for a in sorted(positivos)],
        "revisados": shapely.union_all(revisados),
        "ausencia_marcada": shapely.union_all(ausencias),
    }
    return referencias, {
        "manifiesto": ruta_registrada(manifiesto), "sha256": huella_archivo(manifiesto),
        "recortes_revisados": len(revisados),
        "campanias_positivas_previas": [a for a, _ in referencias["positivos"]],
        "degradacion_anual_ensayada": DEGRADACION, "densidades_mercado_kwp_m2": DENSIDADES_MERCADO,
        "anio_densidad_contemporanea": anio_densidad(anio),
        "fuente_densidad": "JRC CETO 2022, JRC130720; CETO 2025, tabla 2",
        "fuente_degradacion": "Jordan et al., doi:10.1002/pip.2744",
        "perdidas_operativas_pct": 100 * (1 - .86 / RETENCION_MEDIA_PVGIS),
        "escenarios": {
            "persistencia_baja": "Parque de 2010 o posterior. Extremo con tecnología de 2010 y degradación de 0,9 % anual.",
            "persistencia_alta": "Con persistencia, tecnología del primer vuelo positivo. Sin evidencia, se permite hasta el año de campaña.",
            "renovacion_alta": "Renovación integral con la última densidad de mercado documentada hasta la campaña.",
        },
        "intervalo_estadistico": False,
    }


def resumen_observado(ventanas):
    """Agrega el área revisada y positiva una sola vez en cada campaña."""
    por_anio = defaultdict(list)
    for ficha, ventana, poligonos in ventanas:
        por_anio[ficha.anio].append((ficha.estado, ventana, poligonos))
    return {
        anio: {
            "recortes": len(filas),
            "positivos": sum(estado == "positiva" for estado, _, _ in filas),
            "cobertura_m2": shapely.union_all([ventana for _, ventana, _ in filas]).area,
            "area_m2": shapely.union_all([p for _, _, poligonos in filas for p in poligonos]).area,
        }
        for anio, filas in sorted(por_anio.items())
    }


def fracciones_previas(piezas, referencias):
    """Asigna primero las observaciones más antiguas y evita contar dos veces un solape."""
    area = piezas.area
    restante = piezas.geometry.copy()
    valores = {}
    for anio, zona in referencias:
        regiones = shapely.get_parts(zona)
        indices, zonas = shapely.STRtree(regiones).query(restante.array, predicate="intersects")
        cortes = pd.Series(zonas, index=indices).groupby(level=0)
        fraccion = pd.Series(0., index=piezas.index)
        for indice, posiciones in cortes:
            parte = restante.iloc[indice]
            interseccion = parte.intersection(shapely.union_all(regiones[posiciones.to_numpy()]))
            fraccion.iloc[indice] = interseccion.area / area.iloc[indice]
            restante.iloc[indice] = parte.difference(interseccion)
        valores[anio] = fraccion
    return pd.DataFrame(valores, index=piezas.index).fillna(0)


def aplicar_tecnologia(tabla, anio, fracciones):
    """Extremos condicionales, sin asignar una fecha puntual a las zonas desconocidas."""
    densidades = pd.Series({a: DENSIDADES_MERCADO[anio_densidad(a)] for a in fracciones}, dtype=float)
    retencion = pd.Series({a: (1 - DEGRADACION[0]) ** (anio - a) for a in fracciones}, dtype=float)
    previa = fracciones.sum(axis=1).clip(0, 1)
    area = tabla.area_modulos_estimada_m2
    densidad = DENSIDADES_MERCADO[anio_densidad(anio)]
    contemporanea = area * densidad
    resto = (1 - previa) * densidad
    tabla["area_evidencia_previa_m2"] = tabla.area_horizontal_m2 * previa
    tabla["area_sin_fecha_inferida_m2"] = tabla.area_horizontal_m2 * (1 - previa)
    for clase in ("revisada_previa", "ausencia_marcada"):
        tabla[f"area_{clase}_m2"] = tabla.area_horizontal_m2 * tabla[f"fraccion_{clase}"]
    tabla["nominal_kwp_persistencia_baja"] = area * DENSIDADES_MERCADO[2010]
    tabla["efectiva_kw_persistencia_baja"] = tabla.nominal_kwp_persistencia_baja * (1 - DEGRADACION[1]) ** (anio - 2010)
    tabla["nominal_kwp_persistencia_alta"] = area * (resto + fracciones.dot(densidades))
    tabla["efectiva_kw_persistencia_alta"] = area * (resto + fracciones.dot(densidades * retencion))
    tabla["nominal_kwp_renovacion_alta"] = contemporanea
    tabla["efectiva_kw_renovacion_alta"] = contemporanea
    if not np.isfinite(tabla[MAGNITUDES_TEC]).all().all():
        raise ValueError("La estimación tecnológica contiene valores inválidos")
    return tabla


def densidad_por_epoca(fracciones, densidad_resto):
    """Pondera la densidad nominal por el primer vuelo positivo de cada porción."""
    densidades = pd.Series({a: DENSIDADES_MERCADO[anio_densidad(a)] for a in fracciones}, dtype=float)
    resto = 1 - fracciones.sum(axis=1).clip(0, 1)
    return fracciones.dot(densidades) + resto * densidad_resto
