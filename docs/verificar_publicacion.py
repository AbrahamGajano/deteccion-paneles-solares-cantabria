"""Concilia inventario, potencia, energía y series de la publicación regional."""

import argparse
import base64
import gzip
import json
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from paneles_solares.datos.inventario import CAPA_REVISION, filtrar_huellas
from paneles_solares.datos.tecnologia import ESCENARIOS, resumen_observado, ventanas_revisadas
from paneles_solares.rutas import RAIZ, huella_archivo, ruta_proyecto

PUBLICACION = RAIZ / "runs/campanias/2023/v0.3.1"


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf8"))


def iguales(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-4)


def horarias(carpeta, esperado, anio):
    regional = pd.read_csv(carpeta / "horaria_regional.csv")
    esperado_utc = pd.date_range(f"{anio}-01-01", f"{anio + 1}-01-01", inclusive="left", freq="h", tz="UTC")
    assert pd.DatetimeIndex(pd.to_datetime(regional.fecha_utc, utc=True)).equals(esperado_utc)
    detalle = pd.read_csv(carpeta / "horaria_municipal.csv.gz", dtype={"codigo": str})
    assert not detalle.duplicated(["codigo", "fecha_utc"]).any()
    assert detalle.groupby("codigo").size().eq(len(regional)).all()
    iguales(detalle.groupby("fecha_utc").energia_kwh.sum().reindex(regional.fecha_utc), regional.energia_kwh)
    iguales(regional.energia_kwh, regional.potencia_kw)
    fechas = pd.to_datetime(detalle.fecha_utc, utc=True)
    por_mes = detalle.groupby(["codigo", fechas.dt.month.rename("mes")]).energia_kwh.sum()
    mensual = pd.read_csv(carpeta / "mensual_municipal.csv", dtype={"codigo": str}).set_index(["codigo", "mes"])
    anual = pd.read_csv(carpeta / "anual_municipal.csv", dtype={"codigo": str}).set_index("codigo")
    iguales(por_mes.reindex(mensual.index), mensual.produccion_kwh)
    iguales(por_mes.groupby("codigo").sum().reindex(anual.index), anual.produccion_kwh)
    iguales(regional.energia_kwh.sum(), esperado)
    return len(regional)


def main(con_panel=True, carpeta=PUBLICACION, panel_compartido=None):
    base = carpeta / "inventario.gpkg"
    detecciones = gpd.read_file(base, layer="detecciones").set_index("id_deteccion")
    municipios = gpd.read_file(base, layer="municipios").set_index("codigo")
    cobertura = gpd.read_file(base, layer="cobertura_procesada")
    ficha = leer_json(carpeta / "procedencia.json")
    original = RAIZ / ficha["inventario"]
    assert huella_archivo(original) == ficha["inventario_sha256"]
    brutas = gpd.read_file(original, layer="detecciones").set_index("id_deteccion")
    filtro = ficha.get("filtro_area")
    if filtro is not None:
        brutas, comprobacion = filtrar_huellas(brutas, filtro["area_minima_automatica_m2"])
        assert comprobacion == filtro
    assert detecciones.index.is_unique and set(detecciones.index) == set(brutas.index)
    assert shapely.equals_exact(detecciones.geometry.reindex(brutas.index).array, brutas.geometry.array, 0).all()
    capas = {"detecciones", "municipios", "cobertura_procesada"}
    revision = ficha.get("inferencia", {}).get("revision_manual")
    if revision:
        capas.add(CAPA_REVISION)
        revisados = gpd.read_file(base, layer=CAPA_REVISION).set_index("tile_id")
        previos = gpd.read_file(original, layer=CAPA_REVISION).set_index("tile_id").reindex(revisados.index)
        assert revisados.index.is_unique and len(revisados) == revision["recortes"]
        assert revisados.estado.eq(previos.estado).all()
        assert revisados.anotacion_sha256.eq(previos.anotacion_sha256).all()
        assert shapely.equals_exact(revisados.geometry.array, previos.geometry.array, 0).all()
        assert set(detecciones.origen_deteccion).issubset({"manual", "unet"})
        assert detecciones.origen_deteccion.eq(brutas.origen_deteccion.reindex(detecciones.index)).all()
    assert set(gpd.list_layers(base).name) == capas
    historia = ficha["tecnologia"]
    assert huella_archivo(RAIZ / historia["manifiesto"]) == historia["sha256"]

    regional = leer_json(carpeta / "resumen_regional.json")
    assert regional.get("filtro_area") == filtro
    detalle = pd.read_csv(carpeta / "energia_paneles.csv", dtype={"codigo": str})
    lidar = pd.read_csv(carpeta / "lidar_publicado.csv").set_index("id_deteccion")
    assert lidar.index.is_unique and set(lidar.index) == set(detecciones.index)
    assert lidar.inclinacion_lidar.notna().sum() == regional["componentes_lidar"]
    assert set(detalle.id_deteccion) == set(detecciones.index)
    assert regional["componentes"] == len(detecciones)
    assert huella_archivo(carpeta / "energia_paneles.csv") == ficha["detalle_sha256"]
    iguales(detecciones.union_all().area, regional["area_horizontal_m2"])
    iguales(cobertura.area.sum(), regional["cobertura_procesada_m2"])
    area_modulos = detalle.area_horizontal_m2 / np.cos(np.deg2rad(detalle.inclinacion_aplicada))
    densidad = regional["densidad_kwp_por_m2_modulo"]
    historica = regional.get("densidad_historica", False)
    if historica:
        densidades = {int(a): valor for a, valor in historia["densidades_mercado_kwp_m2"].items()}
        columnas_epoca = [col for col in detalle.columns if col.startswith("fraccion_visible_")]
        fracciones = detalle[columnas_epoca]
        assert fracciones.ge(-1e-8).all().all() and fracciones.sum(axis=1).le(1 + 1e-8).all()
        por_epoca = [
            densidades[max(a for a in densidades if a <= int(col.removeprefix("fraccion_visible_")))]
            for col in columnas_epoca
        ]
        nominal = fracciones.to_numpy() @ np.asarray(por_epoca) + densidad * (1 - fracciones.sum(axis=1).clip(0, 1))
        iguales(detalle.densidad_nominal_kwp_m2, nominal)
        iguales(detalle.potencia_kwp_uniforme, area_modulos * densidad)
        iguales(detalle.potencia_kwp, area_modulos * nominal)
    else:
        iguales(detalle.potencia_kwp, area_modulos * densidad)
    if "densidad_media_kwp_por_m2_modulo" in regional:
        iguales(regional["densidad_media_kwp_por_m2_modulo"], detalle.potencia_kwp.sum() / area_modulos.sum())
    iguales(detalle.area_evidencia_previa_m2 + detalle.area_sin_fecha_inferida_m2, detalle.area_horizontal_m2)
    assert detalle.area_evidencia_previa_m2.le(detalle.area_revisada_previa_m2 + 1e-6).all()
    assert detalle.area_ausencia_marcada_m2.le(detalle.area_revisada_previa_m2 + 1e-6).all()
    for escenario in ESCENARIOS:
        efectiva = detalle[f"efectiva_kw_{escenario}"]
        assert np.isfinite(efectiva).all()
        assert efectiva.le(detalle[f"nominal_kwp_{escenario}"] + 1e-10).all()
    for magnitud in ("nominal_kwp", "efectiva_kw", "produccion_kwh"):
        for baja, alta in zip(ESCENARIOS, ESCENARIOS[1:]):
            assert detalle[f"{magnitud}_{baja}"].le(detalle[f"{magnitud}_{alta}"] + 1e-8).all()
    resumen = pd.read_csv(carpeta / "resumen_municipal.csv", dtype={"codigo": str}).set_index("codigo")
    mensual = pd.read_csv(carpeta / "produccion_mensual.csv", dtype={"codigo": str})
    columnas = ["area_horizontal_m2", "area_modulos_estimada_m2", "potencia_kwp", "produccion_kwh",
                "area_evidencia_previa_m2", "area_sin_fecha_inferida_m2",
                "area_revisada_previa_m2", "area_ausencia_marcada_m2"]
    columnas += [f"{m}_{e}" for e in ESCENARIOS for m in ("nominal_kwp", "efectiva_kw", "produccion_kwh")]
    if historica:
        columnas.extend(("potencia_kwp_uniforme", "produccion_kwh_uniforme"))
    for nombre in columnas:
        iguales(detalle.groupby("id_deteccion")[nombre].sum().reindex(detecciones.index), detecciones[nombre])
        iguales(detalle.groupby("codigo")[nombre].sum().reindex(resumen.index, fill_value=0), resumen[nombre])
        iguales(municipios[nombre].reindex(resumen.index), resumen[nombre])
        iguales(resumen[nombre].sum(), regional[nombre])
    for nombre in (c for c in columnas if c.startswith("produccion_kwh")):
        iguales(mensual.groupby("codigo")[nombre].sum().reindex(resumen.index, fill_value=0), resumen[nombre])
    densidades = pd.read_csv(carpeta / "densidad_municipal_2023.csv", dtype={"codigo": str}).set_index("codigo")
    iguales(densidades.area_horizontal_m2, resumen.area_horizontal_m2.reindex(densidades.index))
    con_cobertura = densidades.cobertura_km2.gt(0)
    iguales(densidades.loc[con_cobertura, "densidad_m2_km2"],
            densidades.loc[con_cobertura, "area_horizontal_m2"] / densidades.loc[con_cobertura, "cobertura_km2"])
    assert densidades.loc[~con_cobertura, "densidad_m2_km2"].isna().all()
    assert densidades.cobertura_pct.dropna().between(0, 100.00001).all()
    inclinada = pd.read_csv(carpeta / "resumen_inclinacion_2023.csv")
    por_origen = inclinada.groupby("origen").area_modulos_m2.sum()
    esperado = detalle.groupby("origen_geometria").area_modulos_estimada_m2.sum()
    por_origen, esperado = por_origen.align(esperado, fill_value=0)
    iguales(por_origen, esperado)
    orientada = pd.read_csv(carpeta / "resumen_orientacion_lidar_2023.csv").set_index("sector_geografico")
    iguales(orientada.area_horizontal_m2.sum(), regional["area_lidar_m2"])
    iguales(orientada.drop(index="Sin azimut").area_horizontal_m2.sum(), regional["area_azimut_lidar_m2"])
    assert orientada.componentes.sum() == regional["componentes_lidar"]
    series = carpeta / "horarias/2023"
    info = leer_json(series / "procedencia.json")
    assert ficha["detalle_sha256"] == info["detalle_sha256"]
    n = horarias(series, info["produccion_kwh"], 2023)
    for e in ESCENARIOS:
        assert horarias(series / e, info[f"produccion_kwh_{e}"], 2023) == n
    if historica:
        assert horarias(series / "uniforme", info["produccion_kwh_uniforme"], 2023) == n
    if con_panel:
        archivo_panel = carpeta / "panel_indicadores.html"
        html = archivo_panel.read_text(encoding="utf8")
        if panel_compartido is not None:
            assert huella_archivo(archivo_panel) == huella_archivo(panel_compartido), "El HTML compartible difiere de la campaña"
        carga = re.search(r'<script id="datos-panel" type="application/octet-stream">([A-Za-z0-9+/=]+)</script>', html)
        panel = json.loads(gzip.decompress(base64.b64decode(carga.group(1), validate=True)))
        assert panel["total"] == regional and len(panel["detecciones"]["features"]) == len(detecciones)
        iguales(sum(panel["mensual"].values()), regional["produccion_kwh"])
        assert len(panel["tablas"]) == len(resumen)
        tabla_panel = pd.DataFrame(panel["tablas"]).set_index("codigo")
        for campo in ("cobertura_km2", "cobertura_pct", "densidad_m2_km2"):
            iguales(tabla_panel.loc[densidades.index, campo].to_numpy(dtype=float), densidades[campo])
        assert panel["campanias"] == [2014, 2017, 2020, 2023]
        assert {f["properties"]["id_deteccion"] for f in panel["detecciones"]["features"]} == set(detecciones.index)
        if revision:
            assert len(panel["recortes_revisados"]["features"]) == revision["recortes"]
            origenes = {f["properties"]["id_deteccion"]: f["properties"]["origen_deteccion"]
                        for f in panel["detecciones"]["features"]}
            assert origenes == detecciones.origen_deteccion.to_dict()
        manifiesto = pd.read_csv(RAIZ / historia["manifiesto"])
        revisados = manifiesto[manifiesto.revision_completa & manifiesto.estado.isin(["positiva", "ausente"])]
        assert set(panel["muestras"]) == set(revisados.ventana)
        referencia = resumen_observado(ventanas_revisadas(RAIZ / historia["manifiesto"], 2023, detecciones.crs))
        for anio, filas in revisados.groupby("anio"):
            datos = panel["historico"][str(anio)]
            assert panel["totales_observados"][str(anio)] == referencia[anio]
            assert {f["properties"]["id"]: f["properties"]["estado"] for f in datos["ventanas"]["features"]} == (
                filas.set_index("ventana").estado.to_dict())
            assert {f["properties"]["id"] for f in datos["mascaras"]["features"]} == set(
                filas.loc[filas.estado.eq("positiva"), "ventana"])
            for r in filas.itertuples():
                muestra = panel["muestras"][r.ventana]
                assert muestra["anios"][str(anio)]["estado"] == r.estado
                iguales(muestra["limites"], [r.xmin, r.ymin, r.xmax, r.ymax])
                assert "imagen" not in muestra["anios"][str(anio)] and "imagen" not in muestra["anios"]["2023"]
        horas = pd.read_csv(series / "horaria_regional.csv")
        fechas = pd.to_datetime(horas.fecha_utc, utc=True)
        for mes, tramo in horas.groupby(fechas.dt.month):
            esperado = tramo.groupby(fechas.dt.hour).potencia_kw.mean()
            iguales(panel["perfil_horario"]["regional"][str(mes)], esperado)
    print(f"{len(detecciones)} huellas, {len(municipios)} unidades territoriales, {n} horas por escenario")
    print("GeoPackage, CSV, trazabilidad y balances conciliados" + (" con el panel" if con_panel else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sin-panel", action="store_true")
    parser.add_argument("--campania", type=ruta_proyecto, default=PUBLICACION)
    parser.add_argument("--panel-compartido", type=ruta_proyecto)
    args = parser.parse_args()
    if args.sin_panel and args.panel_compartido:
        parser.error("--panel-compartido requiere verificar el panel")
    main(con_panel=not args.sin_panel, carpeta=args.campania, panel_compartido=args.panel_compartido)
