"""Regenera figuras, cifras LaTeX y sensibilidad del inventario consolidado."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import shapely
from matplotlib.patches import PathPatch
from matplotlib.path import Path as RutaGrafica
from rasterio.windows import from_bounds
from paneles_solares.datos.inventario import densidad_municipal
from paneles_solares.datos.tecnologia import ESCENARIOS, resumen_observado, ventanas_revisadas
from paneles_solares.rutas import PNOA, huella_archivo, ruta_proyecto
from paneles_solares.visualizacion.panel_indicadores import ficha_recorte
from paneles_solares.visualizacion.pvgis import parametros, referencia

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RAIZ = Path(__file__).resolve().parents[1]
CAMPANIA = RAIZ / "runs/campanias/2023_publicada"
FIGURAS = RAIZ / "docs/figuras"
AZUL = "#236a91"
VERDE = "#377a68"


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf8"))


def guardar(figura, nombre):
    figura.savefig(FIGURAS / f"{nombre}.png", dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(figura)


def comparar_geometrias():
    """Controla emplazamiento y meteorología, variando solo la geometría."""
    datos = [(30, -90, "Este 30°", "#246a8b", "-"), (30, 0, "Sur 30°", "#267059", "-"),
             (30, 90, "Oeste 30°", "#984e20", "-"), (10, 0, "Sur 10°", "#674a92", "--")]
    fig, (horas, meses) = plt.subplots(2, 1, figsize=(8.4, 6.1), layout="constrained")
    totales = []
    for angulo, aspecto, nombre, color, trazo in datos:
        entrada = SimpleNamespace(latitud=43.407229, longitud=-3.943124, inclinacion_pvgis=angulo,
                                  aspecto_pvgis=aspecto, perdidas_pct=14)
        serie = referencia(RAIZ / "runs/cache_pvgis", "seriescalc", parametros(entrada, 2023), solo_cache=True)
        julio = serie[serie.index.month == 7]
        perfil = julio.groupby(julio.index.hour).mean()
        mensual = serie.groupby(serie.index.month).sum()
        horas.plot(perfil.index, perfil, linestyle=trazo, color=color, label=nombre)
        meses.plot(mensual.index, mensual, linestyle=trazo, color=color, marker="o", markersize=3,
                   label=f"{nombre} · {serie.sum():.0f} kWh/kWp al año")
        totales.append((mensual[1], mensual[7], int(perfil.idxmax())))
    horas.set(xlim=(0, 23), xticks=[0, 4, 8, 12, 16, 20, 23], xlabel="Hora UTC", ylabel="kW por kWp",
              title="Día medio de julio")
    horas.legend(frameon=False, ncols=4, loc="upper left", fontsize=8)
    meses.set(xticks=range(1, 13), xticklabels="Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split(),
              ylabel="kWh por kWp", title="Energía mensual de 2023")
    meses.legend(frameon=False, ncols=2, fontsize=8)
    for eje in (horas, meses):
        eje.set_ylim(bottom=0)
        eje.grid(axis="y", alpha=.23)
    guardar(fig, "geometria_energia_pielagos")
    return totales


def comparar_ortofotos(manifiesto, huellas, revisadas):
    ventana_id = "PNOA_MA_OF_ETRS89_HU30_h25_0033_4_f41984_c33792"
    entradas = [r for r in revisadas if r[0].ventana == ventana_id]
    if len(entradas) != 3:
        raise ValueError("Faltan las tres anotaciones históricas del ejemplo de Comillas")
    recortes = {f.anio: (ficha_recorte(caja, poligonos, f.estado, f.ancho, f.alto),
                        plt.imread(manifiesto.parent / f.imagen)) for f, caja, poligonos in entradas}
    ventana = entradas[0][1]
    vecinos = huellas.sindex.query(ventana, predicate="intersects")
    cortes = huellas.geometry.iloc[vecinos].intersection(ventana)
    partes = [p for corte in cortes for p in shapely.get_parts(corte) if p.area > 0]
    hoja = ventana_id.rsplit("_f", 1)[0] + ".tif"
    with rasterio.open(PNOA / hoja) as ortofoto:
        if ortofoto.crs != huellas.crs or not shapely.box(*ortofoto.bounds).covers(ventana):
            raise ValueError("La ortofoto original de 2023 no cubre el recorte de Comillas")
        ventana_raster = from_bounds(*ventana.bounds, transform=ortofoto.transform)
        rgb = ortofoto.read([1, 2, 3], window=ventana_raster, out_shape=(3, 512, 512), masked=True)
        if rgb.mask.any():
            raise ValueError("Hay píxeles sin imagen en el ejemplo de Comillas")
    recortes[2023] = (ficha_recorte(ventana, partes, "modelo", 512, 512), np.moveaxis(rgb.data, 0, -1))
    fig, ejes = plt.subplots(1, 4, figsize=(10, 2.7), layout="constrained")
    for eje, (anio, (recorte, rgb)) in zip(ejes, sorted(recortes.items())):
        eje.imshow(rgb, extent=(0, recorte["ancho"], recorte["alto"], 0))
        color = "#ffb934" if anio == 2023 else "#21aaff"
        for poligono in shapely.get_parts(shapely.geometry.shape(recorte["mascara"])):
            anillos = [RutaGrafica(anillo.coords, closed=True) for anillo in (poligono.exterior, *poligono.interiors)]
            eje.add_patch(PathPatch(RutaGrafica.make_compound_path(*anillos), facecolor=color,
                                    edgecolor=color, alpha=.55, linewidth=.7))
        eje.set_title(f"{anio} · {'U-Net' if anio == 2023 else 'LabelMe'}", fontsize=10)
        eje.set_axis_off()
    guardar(fig, "ortofotos_comillas")


def territorio(solo_tablas=False):
    base = CAMPANIA / "inventario.gpkg"
    municipios = gpd.read_file(base, layer="municipios")
    cobertura = gpd.read_file(base, layer="cobertura_procesada").geometry.iloc[0]
    densidad = densidad_municipal(municipios, cobertura)
    campos = ["codigo", "municipio", "area_horizontal_m2", "cobertura_km2", "cobertura_pct", "densidad_m2_km2"]
    densidad[campos].to_csv(CAMPANIA / "densidad_municipal_2023.csv", index=False)
    mayor = densidad.loc[densidad.densidad_m2_km2.idxmax()]
    if solo_tablas:
        return mayor
    mapa = municipios.assign(area_ha=municipios.area_horizontal_m2 / 1e4)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mapa.plot(column="area_ha", cmap="Blues", ax=ax, edgecolor="#a3b7c5", linewidth=.36,
              legend=True, legend_kwds={"label": "Superficie horizontal detectada (ha)", "shrink": .77})
    ax.set_axis_off()
    altos = mapa.nlargest(3, "area_ha")
    desplazamientos = {"Santander": (-22, 18), "Camargo": (-40, -20), "Medio Cudeyo": (12, -12)}
    for fila in altos.itertuples():
        punto = fila.geometry.representative_point()
        ax.annotate(fila.municipio, (punto.x, punto.y), xytext=desplazamientos.get(fila.municipio, (5, 6)),
                    textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "-", "lw": .7})
    guardar(fig, "mapa_deteccion_regional_2023")
    mapa = densidad
    cortes = [10, 30, 100, 300, 1000]
    colores = ["#eef5f8", "#cfe4ef", "#9cc9db", "#5c9fb9", "#257491", "#123e59"]
    nombres = ["0–<10", "10–<30", "30–<100", "100–<300", "300–<1000", "≥1000"]
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    clases = np.searchsorted(cortes, mapa.densidad_m2_km2, side="right")
    color = np.where(mapa.densidad_m2_km2.notna(), np.asarray(colores)[clases], "#c3c9cd")
    mapa.plot(ax=ax, color=color, edgecolor="#778e9a", linewidth=.34)
    leyenda = [matplotlib.patches.Patch(facecolor=c, edgecolor="#8a9ba1", label=n)
               for c, n in zip([*colores, "#c3c9cd"], [*nombres, "Sin cobertura"])]
    ax.legend(handles=leyenda, title="m² de huella por km² procesado", loc="lower center",
              bbox_to_anchor=(.5, -.14), ncols=4, frameon=False, fontsize=8)
    punto = mayor.geometry.representative_point()
    ax.annotate(mayor.municipio, (punto.x, punto.y), xytext=(18, 14), textcoords="offset points", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9, "pad": 2},
                arrowprops={"arrowstyle": "-", "color": "#183f51", "lw": .8})
    ax.set_axis_off()
    guardar(fig, "mapa_densidad_municipal_2023")
    return mayor


def perfiles(mensual, horarios):
    regional = mensual.groupby("mes").sum(numeric_only=True) / 1e6
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.plot(regional.index, regional.produccion_kwh, "o-", color=AZUL, label="Referencia a 200 Wp/m²")
    ax.plot(regional.index, regional.produccion_kwh_persistencia_baja, "--", color="#9a5d26",
            label="Escenario de persistencia bajo")
    ax.plot(regional.index, regional.produccion_kwh_persistencia_alta, "-.", color=VERDE,
            label="Escenario de persistencia alto")
    ax.set(xticks=range(1, 13), xticklabels="Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split(),
           ylabel="GWh por mes")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncols=3, fontsize=8)
    guardar(fig, "produccion_mensual_2023")

    fechas = pd.to_datetime(horarios.fecha_utc, utc=True)
    media = horarios.groupby([fechas.dt.month.rename("mes"), fechas.dt.hour.rename("hora")]).potencia_kw.mean() / 1e3
    fig, ax = plt.subplots(figsize=(8, 2.9), layout="constrained")
    for mes, nombre, color in [(1, "Enero", AZUL), (7, "Julio", VERDE)]:
        ax.plot(media.loc[mes], label=nombre, color=color, linewidth=2)
    ax.set(xlabel="Hora UTC", ylabel="Potencia media (MW)", xlim=(0, 23), xticks=range(0, 24, 3))
    ax.legend(frameon=False)
    guardar(fig, "perfil_horario_regional_2023")


def geometria(detalle, solo_tablas=False):
    colores = {"lidar": AZUL, "distribucion_cubiertas": "#519280", "referencia_plana": "#b9c4ca"}
    etiquetas = {"lidar": "Inclinación LiDAR", "distribucion_cubiertas": "Distribución de cubiertas",
                 "referencia_plana": "Referencia plana"}
    limites = np.arange(0, 81, 5)
    area = "area_modulos_estimada_m2"
    histogramas = {}
    for origen in colores:
        grupo = detalle[detalle.origen_geometria.eq(origen)]
        histogramas[origen] = np.histogram(grupo.inclinacion_aplicada, bins=limites, weights=grupo[area])[0]
    if not np.isclose(sum(barras.sum() for barras in histogramas.values()), detalle[area].sum()):
        raise ValueError("El histograma no contiene toda la superficie estimada de módulos")
    registros = [(origen, inicio, fin, cantidad) for origen, barras in histogramas.items()
                 for inicio, fin, cantidad in zip(limites, limites[1:], barras)]
    pd.DataFrame(registros, columns=["origen", "desde_grados", "hasta_grados", "area_modulos_m2"]).to_csv(
        CAMPANIA / "resumen_inclinacion_2023.csv", index=False,
    )

    sectores = ["N", "NE", "E", "SE", "S", "SO", "O", "NO", "Sin azimut"]
    medidos = detalle[detalle.origen_geometria.eq("lidar")].copy()
    azimut = medidos.azimut_lidar
    medidos["sector"] = ((azimut.fillna(0).add(22.5) // 45) % 8).where(azimut.notna(), 8).astype(int)
    orientacion = medidos.groupby("sector").agg(
        componentes=("id_deteccion", "nunique"), area_horizontal_m2=("area_horizontal_m2", "sum"),
        area_modulos_m2=(area, "sum"),
    ).reindex(range(9), fill_value=0)
    orientacion.index = pd.Index(sectores, name="sector_geografico")
    orientacion.to_csv(CAMPANIA / "resumen_orientacion_lidar_2023.csv")
    totales = detalle.groupby("origen_geometria")[["area_horizontal_m2", area]].sum()
    if solo_tablas:
        return totales, orientacion

    observada = detalle[detalle.inclinacion_lidar.notna()]
    fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
    ax.hist(observada.inclinacion_lidar, bins=limites, weights=observada.area_horizontal_m2 / 1e4, color=AZUL)
    ax.set(xlabel="Inclinación aceptada (grados)", ylabel="Proyección (ha)")
    guardar(fig, "angulos_lidar_2023")

    fig, ax = plt.subplots(figsize=(8.3, 3.15), layout="constrained")
    base = np.zeros(len(limites) - 1)
    for origen, barras in histogramas.items():
        ax.bar(limites[:-1], barras / 1e4, width=4.7, align="edge", bottom=base / 1e4,
               color=colores[origen], label=etiquetas[origen])
        base += barras
    ax.set(xlabel="Inclinación usada para estimar el área (°)", ylabel="Área inclinada (ha)",
           xlim=(0, 80), xticks=range(0, 81, 5))
    ax.legend(frameon=False, ncols=3, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1))
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    guardar(fig, "area_inclinada_2023")
    fig, ax = plt.subplots(figsize=(8.3, 2.75), layout="constrained")
    inclinada = orientacion.area_modulos_m2 / 1e4
    b = ax.bar(sectores, inclinada, color=[AZUL] * 8 + ["#a1afb7"], width=.72)
    ax.bar_label(b, labels=[f"{valor:.2f}".replace(".", ",") for valor in inclinada], padding=3, fontsize=8)
    ax.set(ylabel="Área inclinada (ha)", ylim=(0, inclinada.max() * 1.20))
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    guardar(fig, "orientacion_lidar_2023")
    return totales, orientacion


def energia_anual(total, series):
    casos = ["Referencia 200 Wp/m²", "Persistencia baja", "Persistencia alta", "Renovación integral"]
    claves = ["produccion_kwh", *(f"produccion_kwh_{e}" for e in ESCENARIOS)]
    fig, ax = plt.subplots(figsize=(8.3, 2.65), layout="constrained")
    centro = np.arange(len(casos))
    for datos, nombre, color, desplazamiento in [(total, "Climatología 2005–2023", AZUL, -.19),
                                                 (series, "Meteorología de 2023", VERDE, .19)]:
        cifras = [datos[c] / 1e6 for c in claves]
        barras = ax.bar(centro + desplazamiento, cifras, width=.35, color=color, label=nombre)
        ax.bar_label(barras, labels=[f"{x:.1f}".replace(".", ",") for x in cifras], fontsize=9, padding=3)
    ax.set(xticks=centro, xticklabels=casos, ylabel="GWh en un año", ylim=(0, max(series[c] for c in claves) / 1e6 * 1.20))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, fontsize=8)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    guardar(fig, "energia_anual_2023")


def evidencia(total):
    area = total["area_horizontal_m2"]
    positiva = total["area_evidencia_previa_m2"]
    revisada = total["area_revisada_previa_m2"]
    if not 0 <= positiva <= revisada <= area or area <= 0:
        raise ValueError("La evidencia y la cobertura anterior no concilian con el área detectada")
    partes = [100 * m2 / area for m2 in (positiva, revisada - positiva, area - revisada)]
    fig, ax = plt.subplots(figsize=(8, 1.48), layout="constrained")
    etiquetas = ["Con anotación anterior de paneles", "Revisada sin positivo coincidente", "Fuera de los recortes revisados"]
    colores = [VERDE, "#86b9d3", "#d5dadf"]
    izquierda = 0
    for porcentaje, etiqueta, color, x in zip(partes, etiquetas, colores, (0, 34, 68)):
        ax.barh(.71, porcentaje, left=izquierda, color=color, height=.27, edgecolor="white", linewidth=.65)
        izquierda += porcentaje
        ax.scatter(x + 1, .37, c=color, marker="s", s=53)
        ax.text(x + 4, .37, f"{porcentaje:.2f}".replace(".", ",") + " %", size=13, weight="bold", va="center")
        ax.text(x, .13, etiqueta, size=9, va="center")
    ax.set(xlim=(-.5, 100.6), ylim=(0, 1))
    ax.set_title("Toda la superficie detectada en 2023", loc="left", fontsize=12, fontweight="bold")
    ax.set_axis_off()
    guardar(fig, "cobertura_evidencia_2023")


def contraste_ree(horarios, potencia_kwp):
    """Ensayo de escala con el parque mensual publicado por REE."""
    ree = pd.read_csv(RAIZ / "docs/datos/ree_fotovoltaica_cantabria.csv")
    meses = pd.period_range("2022-12", "2023-12", freq="M").astype(str)
    if ree.mes.tolist() != list(meses):
        raise ValueError("Falta un cierre mensual de potencia de REE")
    fechas = pd.to_datetime(horarios.fecha_utc, utc=True).dt.tz_convert("Europe/Madrid")
    rendimiento = horarios.groupby(fechas.dt.month).energia_kwh.sum() / potencia_kwp
    cierres = ree.potencia_mw.to_numpy()
    potencia_media = (cierres[:-1] + cierres[1:]) / 2
    ensayo = rendimiento * potencia_media / 1000
    agosto_fijo = rendimiento * cierres[8] / 1000
    publicada = ree.generacion_mwh.iloc[1:].to_numpy() / 1000
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    ax.bar(rendimiento.index, publicada, color=AZUL, label="Generación publicada por REE")
    ax.plot(rendimiento.index, ensayo, "o-", color=VERDE, label="PVGIS con potencia REE de cada mes")
    ax.plot(rendimiento.index, agosto_fijo, "--", color="#9a5d26", label="PVGIS con potencia REE de agosto fija")
    ax.set(xticks=range(1, 13), xticklabels="Ene Feb Mar Abr May Jun Jul Ago Sep Oct Nov Dic".split(),
           ylabel="GWh durante 2023")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, fontsize=8)
    guardar(fig, "contraste_ree_2023")
    return {"EnsayoRee": float(ensayo.sum()), "EnergiaRee": float(publicada.sum()),
            "ReeAgostoFijo": float(agosto_fijo.sum()), "DiferenciaEnergiaRee": float(ensayo.sum() - publicada.sum())}


def sensibilidad(total):
    filas = []
    for densidad in (.163, .2, .218):
        filas.append((f"{densidad * 1000:g} Wp/m²", total["potencia_kwp"] * densidad / .2,
                      total["produccion_kwh"] * densidad / .2))
    for perdida in (.10, .20):
        filas.append((f"Pérdidas del {perdida:.0%}", total["potencia_kwp"],
                      total["produccion_kwh"] * (1 - perdida) / .86))
    for escenario in ESCENARIOS:
        filas.append((escenario, total[f"nominal_kwp_{escenario}"], total[f"produccion_kwh_{escenario}"]))
    tabla = pd.DataFrame(filas, columns=["supuesto", "potencia_kwp", "produccion_kwh"])
    tabla.to_csv(CAMPANIA / "sensibilidad.csv", index=False)
    return tabla


def cifras(total, sensibilidad, series, ensayo, orientaciones, manuales, fuentes_geometria, sectores, municipio_denso):
    def numero(valor, decimales=2):
        return f"{valor:,.{decimales}f}".replace(",", r"\,").replace(".", ",")

    magnitudes = {
        "AreaHorizontal": numero(total["area_horizontal_m2"]),
        "AreaHorizontalHa": numero(total["area_horizontal_m2"] / 1e4),
        "CoberturaRegional": numero(total["cobertura_procesada_m2"] / 1e6),
        "AreaModulos": numero(total["area_modulos_estimada_m2"]),
        "AreaModulosHa": numero(total["area_modulos_estimada_m2"] / 1e4),
        "Componentes": numero(total["componentes"], 0),
        "PotenciaComun": numero(total["potencia_kwp"] / 1e3, 3),
        "EnergiaClima": numero(total["produccion_kwh"] / 1e6, 3),
        "EnergiaMeteo": numero(series["produccion_kwh"] / 1e6, 3),
        "EvidenciaPreviaPct": numero(100 * total["area_evidencia_previa_m2"] / total["area_horizontal_m2"]),
        "CoberturaHistoricaPct": numero(100 * total["area_revisada_previa_m2"] / total["area_horizontal_m2"]),
        "RevisadaSinPositivoPct": numero(100 * (total["area_revisada_previa_m2"] - total["area_evidencia_previa_m2"])
                                           / total["area_horizontal_m2"]),
        "FueraRevisionPct": numero(100 * (1 - total["area_revisada_previa_m2"] / total["area_horizontal_m2"])),
        "LidarPct": numero(100 * total["area_lidar_m2"] / total["area_horizontal_m2"], 1),
        "AzimutPct": numero(100 * total["area_azimut_lidar_m2"] / total["area_horizontal_m2"], 1),
        "ComponentesLidar": numero(total["componentes_lidar"], 0),
        "ComponentesAzimut": numero(total["componentes_azimut"], 0),
        "MunicipioDenso": municipio_denso.municipio,
        "ValorMunicipioDenso": numero(municipio_denso.densidad_m2_km2, 0),
        "DensidadBajaPotencia": numero(sensibilidad.potencia_kwp.iloc[0] / 1e3, 2),
        "DensidadAltaPotencia": numero(sensibilidad.potencia_kwp.iloc[2] / 1e3, 2),
        "PerdidaBajaEnergia": numero(sensibilidad.produccion_kwh.iloc[3] / 1e6, 2),
        "PerdidaAltaEnergia": numero(sensibilidad.produccion_kwh.iloc[4] / 1e6, 2),
        **{clave: numero(valor) for clave, valor in ensayo.items()},
        "RecortesHistoricos": numero(sum(f["recortes"] for f in manuales.values()), 0),
        "PositivosHistoricos": numero(sum(f["positivos"] for f in manuales.values()), 0),
        "AusenciasHistoricas": numero(sum(f["recortes"] - f["positivos"] for f in manuales.values()), 0),
    }
    for nom, clave in [("Lidar", "lidar"), ("Cubiertas", "distribucion_cubiertas"), ("Plana", "referencia_plana")]:
        magnitudes["Horizontal" + nom] = numero(fuentes_geometria.at[clave, "area_horizontal_m2"] / 1e4)
        magnitudes["Inclinada" + nom] = numero(fuentes_geometria.at[clave, "area_modulos_estimada_m2"] / 1e4)
    con_azimut = sectores.drop(index="Sin azimut").area_modulos_m2
    magnitudes["SectorMayor"] = con_azimut.idxmax()
    magnitudes["AreaSectorMayor"] = numero(con_azimut.max() / 1e4)
    for nombre, fila in zip(("Catorce", "Diecisiete", "Veinte"), manuales.values()):
        magnitudes["Cobertura" + nombre] = numero(fila["cobertura_m2"] / 1e6)
        magnitudes["Area" + nombre] = numero(fila["area_m2"] / 1e4)
        magnitudes["Recortes" + nombre] = numero(fila["recortes"], 0)
    for sufijo, escenario in zip(("Baja", "Alta", "Renovacion"), ESCENARIOS):
        magnitudes["Nominal" + sufijo] = numero(total[f"nominal_kwp_{escenario}"] / 1e3, 3)
        magnitudes["Efectiva" + sufijo] = numero(total[f"efectiva_kw_{escenario}"] / 1e3, 3)
        magnitudes["Clima" + sufijo] = numero(total[f"produccion_kwh_{escenario}"] / 1e6, 3)
        magnitudes["Meteo" + sufijo] = numero(series[f"produccion_kwh_{escenario}"] / 1e6, 3)
    for nombre, (enero, julio, hora) in zip(("Este", "Sur", "Oeste", "SurBajo"), orientaciones):
        magnitudes["Enero" + nombre] = numero(enero, 1)
        magnitudes["Julio" + nombre] = numero(julio, 1)
        magnitudes["Pico" + nombre] = str(hora)
    (RAIZ / "docs/resultados_2023.tex").write_text(
        "% Generado por docs/generar_figuras.py\n" +
        "".join(r"\newcommand{\%s}{%s}" % par + "\n" for par in magnitudes.items()), encoding="utf8",
    )


def main(solo_tablas=False):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    datos = leer_json(CAMPANIA / "resumen_regional.json")
    procedencia = leer_json(CAMPANIA / "procedencia.json")
    if (datos["anio"], datos["alcance"], datos["densidad_kwp_por_m2_modulo"], datos["perdidas_pct"]) != (
        2023, "regional", .2, 14,
    ):
        raise ValueError("Estos documentos usan la referencia regional de 2023, con 200 Wp/m² y 14 % de pérdidas")
    horarias = CAMPANIA / "horarias/2023"
    series = leer_json(horarias / "procedencia.json")
    archivo_detalle = CAMPANIA / "energia_paneles.csv"
    if series["detalle_sha256"] != procedencia["detalle_sha256"] or huella_archivo(archivo_detalle) != series["detalle_sha256"]:
        raise ValueError("El detalle y las series horarias deben proceder de la misma publicación")
    detalle = pd.read_csv(archivo_detalle)
    if solo_tablas:
        territorio(solo_tablas=True)
        geometria(detalle, solo_tablas=True)
        sensibilidad(datos)
        return
    mensual = pd.read_csv(CAMPANIA / "produccion_mensual.csv", dtype={"codigo": str})
    horas = pd.read_csv(horarias / "horaria_regional.csv")
    manifiesto = ruta_proyecto(procedencia["tecnologia"]["manifiesto"])
    if huella_archivo(manifiesto) != procedencia["tecnologia"]["sha256"]:
        raise ValueError("El manifiesto difiere del usado en la publicación")
    huellas = gpd.read_file(CAMPANIA / "inventario.gpkg", layer="detecciones", columns=[])
    revisadas = list(ventanas_revisadas(manifiesto, 2023, huellas.crs))
    manuales = resumen_observado(revisadas)
    municipio_denso = territorio()
    perfiles(mensual, horas)
    fuentes_geometria, sectores = geometria(detalle)
    energia_anual(datos, series)
    comparar_ortofotos(manifiesto, huellas, revisadas)
    evidencia(datos)
    cifras(datos, sensibilidad(datos), series, contraste_ree(horas, datos["potencia_kwp"]),
           comparar_geometrias(), manuales, fuentes_geometria, sectores, municipio_denso)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campania", type=ruta_proyecto, default=CAMPANIA)
    parser.add_argument("--solo-tablas", action="store_true", help="Escribe los CSV sin abrir ortofotos ni generar figuras")
    args = parser.parse_args()
    CAMPANIA = args.campania
    main(args.solo_tablas)
