"""Estima potencia DC y producción de un inventario regional de una sola campaña."""

import json
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from pyproj import Proj

from paneles_solares.datos.inventario import puntos_pvgis, repartir_municipios
from paneles_solares.datos.tecnologia import (
    ESCENARIOS, MAGNITUDES_TEC, RETENCION_MEDIA_PVGIS, aplicar_tecnologia, densidad_por_epoca, fracciones_previas,
)
from paneles_solares.rutas import guardar_json_atomico, huella_archivo, ruta_registrada
from paneles_solares.visualizacion.geometria_fv import aplicar_geometria
from paneles_solares.visualizacion.pvgis import BASE_RADIACION, CLAVES_PVGIS, URL_PVGIS, consultar

DENSIDAD_REFERENCIA = .20
PERDIDAS = 14.
CACHE = Path("runs/cache_pvgis")
MAGNITUDES = ["area_horizontal_m2", "area_modulos_estimada_m2", "area_lidar_m2",
              "area_azimut_lidar_m2", "area_distribucion_m2", "area_referencia_plana_m2", "potencia_kwp"]


def azimut_geografico(paneles, normales):
    """Convierte la normal del plano en rumbo de descenso desde el norte geográfico."""
    este, norte, arriba = normales.T
    validas = np.isfinite(normales).all(axis=1) & (np.hypot(este, norte) > 0) & (arriba != 0)
    signo = np.where(arriba < 0, -1, 1)
    azimut_utm = np.degrees(np.arctan2(signo * este, signo * norte))
    centros = paneles.geometry.centroid.to_crs(4258)
    convergencia = Proj("EPSG:25830").get_factors(centros.x.to_numpy(), centros.y.to_numpy()).meridian_convergence
    return np.where(validas, (azimut_utm + convergencia) % 360, np.nan)


def angulos(detecciones, inventario, lidar, anio):
    perfiles = detecciones[["id_deteccion", "geometry"]].copy()
    perfiles["inclinacion_lidar"] = np.nan
    perfiles["azimut_lidar"] = np.nan
    perfiles["estado_lidar"] = "sin_contexto_lidar"
    if lidar is None:
        return perfiles.drop(columns="geometry"), None
    procedencia = json.loads(lidar.with_suffix(".procedencia.json").read_text(encoding="utf-8"))
    inicio = date.fromisoformat(procedencia["inicio_lidar"] + "-01")
    fin = date.fromisoformat(procedencia["fin_lidar"] + "-01")
    if (
        procedencia["anio"] != anio or inicio.year != anio or fin.year != anio or inicio > fin
        or procedencia["inventario_sha256"] != huella_archivo(inventario)
        or procedencia["resumen_sha256"] != huella_archivo(lidar)
    ):
        raise ValueError("La procedencia LiDAR no corresponde al inventario y campaña")
    medidas = pd.read_csv(lidar, dtype={"id_panel": str}).set_index("id_panel")
    if not medidas.index.is_unique or not medidas.anio.eq(anio).all():
        raise ValueError("El resumen LiDAR contiene campañas o detecciones incompatibles")
    if not medidas.index.isin(perfiles.id_deteccion).all():
        raise ValueError("El resumen LiDAR contiene identificadores ajenos al inventario")
    indices = perfiles.id_deteccion.map(medidas.motivo)
    perfiles["estado_lidar"] = indices.fillna("sin_contexto_lidar")
    aceptadas = medidas[medidas.origen.eq("estimada")]
    inclinaciones = aceptadas.inclinacion_estimada
    if not (np.isfinite(inclinaciones) & inclinaciones.between(0, 75)).all():
        raise ValueError("Hay inclinaciones LiDAR aceptadas fuera del rango físico documentado")
    perfiles["inclinacion_lidar"] = perfiles.id_deteccion.map(inclinaciones)
    orientables = perfiles.inclinacion_lidar.ge(5)
    normales = aceptadas.reindex(perfiles.loc[orientables, "id_deteccion"])[
        ["normal_x", "normal_y", "normal_z"]
    ].to_numpy(float)
    if orientables.any():
        perfiles.loc[orientables, "azimut_lidar"] = azimut_geografico(perfiles.loc[orientables], normales)
    return perfiles.drop(columns="geometry"), procedencia


def preparar_energia(detecciones, municipios, archivo, lidar, anio, densidad, perdidas, geometria="cubiertas",
                    *, referencias=None, densidad_historica=False, detecciones_originales=None):
    if not (np.isfinite(densidad) and 0 < densidad <= 1 and 0 <= perdidas < 100):
        raise ValueError("Densidad STC o pérdidas fuera de rango")
    if densidad_historica and referencias is None:
        raise ValueError("La densidad histórica necesita anotaciones de vuelos anteriores")
    originales = detecciones if detecciones_originales is None else detecciones_originales
    perfiles, procedencia = angulos(originales, archivo, lidar, anio)
    piezas = repartir_municipios(detecciones, municipios)
    # Conserva los puntos meteorológicos de referencia del inventario de entrada.
    puntos = puntos_pvgis(piezas if detecciones_originales is None else repartir_municipios(originales, municipios))
    columnas_epoca = {}
    if referencias is not None:
        for epoca, fraccion in fracciones_previas(piezas, referencias["positivos"]).items():
            columna = f"fraccion_visible_{epoca}"
            piezas[columna] = fraccion
            columnas_epoca[columna] = epoca
        for clase, zona in (("revisada_previa", referencias["revisados"]),
                            ("ausencia_marcada", referencias["ausencia_marcada"])):
            fracciones = fracciones_previas(piezas, [(clase, zona)])
            piezas[f"fraccion_{clase}"] = fracciones[clase]
    tabla = pd.DataFrame(piezas.drop(columns="geometry")).merge(
        perfiles, on="id_deteccion", validate="many_to_one",
    ).join(puntos, on="codigo")
    tabla["anio"] = anio
    area_edificios = detecciones.get("area_en_edificios_m2")
    if area_edificios is None:
        tabla["en_cubierta"] = False
    else:
        cubiertas = detecciones.assign(en_cubierta=area_edificios.ge(detecciones.area / 2))
        tabla["en_cubierta"] = tabla.id_deteccion.map(cubiertas.set_index("id_deteccion").en_cubierta)
    tabla, distribucion = aplicar_geometria(tabla, geometria)
    tabla.attrs["perfiles_cubiertas"] = distribucion
    tabla.attrs["metodo_geometria"] = geometria
    tabla.attrs["densidad_historica"] = densidad_historica
    tabla["area_modulos_estimada_m2"] = tabla.area_horizontal_m2 / np.cos(np.deg2rad(tabla.inclinacion_aplicada))
    tabla["area_lidar_m2"] = tabla.area_horizontal_m2.where(tabla.inclinacion_lidar.notna(), 0)
    tabla["area_azimut_lidar_m2"] = tabla.area_horizontal_m2.where(tabla.azimut_lidar.notna(), 0)
    for etiqueta, origen in (("distribucion", "distribucion_cubiertas"), ("referencia_plana", "referencia_plana")):
        tabla[f"area_{etiqueta}_m2"] = tabla.area_horizontal_m2.where(tabla.origen_geometria.eq(origen), 0)
    tabla["potencia_kwp"] = tabla.area_modulos_estimada_m2 * densidad
    tabla["perdidas_pct"] = perdidas
    if referencias is not None:
        fracciones = tabla[list(columnas_epoca)].rename(columns=columnas_epoca)
        aplicar_tecnologia(tabla, anio, fracciones)
        if densidad_historica:
            tabla["potencia_kwp_uniforme"] = tabla.potencia_kwp
            tabla["densidad_nominal_kwp_m2"] = densidad_por_epoca(fracciones, densidad)
            tabla["potencia_kwp"] = tabla.area_modulos_estimada_m2 * tabla.densidad_nominal_kwp_m2
    return tabla, procedencia


def magnitudes_salida(tabla):
    return [*MAGNITUDES, "produccion_kwh", *(
        [*MAGNITUDES_TEC, *(f"produccion_kwh_{e}" for e in ESCENARIOS)]
        if "area_evidencia_previa_m2" in tabla else []
    ), *(["potencia_kwp_uniforme", "produccion_kwh_uniforme"] if "potencia_kwp_uniforme" in tabla else [])]


def potencias_para_energia(tabla):
    potencias = {"produccion_kwh": tabla.potencia_kwp}
    if "potencia_kwp_uniforme" in tabla:
        potencias["produccion_kwh_uniforme"] = tabla.potencia_kwp_uniforme
    if "area_evidencia_previa_m2" in tabla:
        factor = (.86 / RETENCION_MEDIA_PVGIS) / (1 - tabla.perdidas_pct / 100)
        for escenario in ESCENARIOS:
            potencias[f"produccion_kwh_{escenario}"] = tabla[f"efectiva_kw_{escenario}"] * factor
    return potencias


def agregados(tabla, municipios):
    base = municipios[["codigo", "municipio"]].copy()
    if tabla.codigo.eq("fuera").any():
        base.loc[len(base)] = ["fuera", "Fuera de límites municipales"]
    grupos = tabla.groupby("codigo")
    magnitudes = magnitudes_salida(tabla)
    resultado = base.join(grupos[magnitudes].sum(), on="codigo")
    resultado["componentes"] = resultado.codigo.map(grupos.id_deteccion.nunique()).fillna(0).astype(int)
    resultado[magnitudes] = resultado[magnitudes].fillna(0)
    return resultado


def estimar(tabla, cache, solo_cache=False):
    recursos = dict(consultar(tabla, cache, solo_cache=solo_cache))
    periodos = {periodo for _, periodo in recursos.values()}
    if len(periodos) > 1:
        raise ValueError(f"Se mezclan periodos climáticos de PVGIS: {sorted(periodos)}")
    filas = [recursos[clave][0] for clave in tabla[CLAVES_PVGIS].itertuples(index=False, name=None)]
    rendimientos = np.array(filas).reshape(-1, 12)
    potencias = potencias_para_energia(tabla)
    tabla = tabla.copy()
    meses = {}
    for nombre, potencia in potencias.items():
        valores = rendimientos * potencia.to_numpy()[:, None]
        tabla[nombre] = valores.sum(axis=1)
        mes = pd.DataFrame(valores, columns=range(1, 13)).groupby(tabla.codigo.to_numpy()).sum()
        meses[nombre] = mes.rename_axis(index="codigo", columns="mes").stack()
    mensual = pd.DataFrame(meses).reset_index()
    return tabla, mensual, next(iter(periodos), None)


def publicar(tabla, mensual, municipios, detecciones, cobertura, registro, salida,
             inventario, lidar, procedencia_lidar, densidad, perdidas, clima, *,
             tecnologia=None, servicio_ortofoto=None, filtro_area=None):
    resumen = agregados(tabla, municipios)
    saldo = tabla[magnitudes_salida(tabla)].sum().to_dict()
    densidad_media = saldo["potencia_kwp"] / saldo["area_modulos_estimada_m2"] if saldo["area_modulos_estimada_m2"] else densidad
    densidad_historica = tabla.attrs.get("densidad_historica", False)
    saldo.update(
        anio=registro["anio"], alcance=registro["alcance"], componentes=len(detecciones),
        densidad_kwp_por_m2_modulo=densidad, perdidas_pct=perdidas, clima=clima,
        densidad_media_kwp_por_m2_modulo=densidad_media, densidad_historica=densidad_historica,
        geometria_sin_lidar=tabla.attrs["metodo_geometria"],
        cobertura_procesada_m2=float(cobertura.area), area_bruta_m2=float(detecciones.area.sum()),
        componentes_lidar=int(tabla.loc[tabla.inclinacion_lidar.notna(), "id_deteccion"].nunique()),
        componentes_azimut=int(tabla.loc[tabla.azimut_lidar.notna(), "id_deteccion"].nunique()),
    )
    if filtro_area is not None:
        saldo["filtro_area"] = filtro_area
    detalle = salida / "energia_paneles.csv"
    with NamedTemporaryFile(dir=salida, delete=False) as archivo:
        temporal = Path(archivo.name)
    try:
        tabla.to_csv(temporal, index=False)
        sello = huella_archivo(temporal)
        for ruta in (salida / "horarias").glob("*/procedencia.json"):
            if json.loads(ruta.read_text(encoding="utf-8"))["detalle_sha256"] != sello:
                raise ValueError("La salida contiene series de otro cálculo. Use una carpeta diferente.")
        temporal.replace(detalle)
    finally:
        temporal.unlink(missing_ok=True)
    mensual.to_csv(salida / "produccion_mensual.csv", index=False)
    resumen.to_csv(salida / "resumen_municipal.csv", index=False)
    campos_lidar = ["id_deteccion", "estado_lidar", "inclinacion_lidar", "azimut_lidar"]
    tabla[campos_lidar].drop_duplicates().sort_values("id_deteccion").to_csv(salida / "lidar_publicado.csv", index=False)
    guardar_json_atomico(salida / "resumen_regional.json", saldo, indent=2)
    guardar_json_atomico(salida / "procedencia.json", {
        "anio": registro["anio"], "inventario": ruta_registrada(inventario),
        "inventario_sha256": huella_archivo(inventario), "inferencia": registro,
        "detalle_sha256": sello,
        "tecnologia": tecnologia,
        "filtro_area": filtro_area,
        "servicio_ortofoto": servicio_ortofoto,
        "lidar": ruta_registrada(lidar) if lidar is not None else None, "procedencia_lidar": procedencia_lidar,
        "densidad_kwp_por_m2_modulo": densidad, "perdidas_pct": perdidas,
        "densidad_media_kwp_por_m2_modulo": densidad_media, "densidad_historica": densidad_historica,
        "geometria": {
            "metodo_sin_lidar": tabla.attrs["metodo_geometria"],
            "perfiles_cubiertas": tabla.attrs["perfiles_cubiertas"],
            "criterio_cubierta": "Al menos el 50 % de la huella intersecta la cartografía de edificios de referencia.",
            "referencia_plana": "Se usa fuera de la distribución de cubiertas o cuando falta azimut para PVGIS.",
        },
        "modulos": "La huella detectada se interpreta como superficie ocupada por módulos. No se conoce el factor de llenado.",
        "pv": {"url": URL_PVGIS, "base_radiacion": BASE_RADIACION, "periodo": clima, "kwp_referencia": 1,
               "tecnologia": "crystSi", "montaje": "free", "horizonte": "DEM", "paso_inclinacion": 5,
               "paso_aspecto": 15, "posicion": "Centro ponderado por área de inferencia original en cada municipio"},
    }, indent=2)
    return saldo, resumen
