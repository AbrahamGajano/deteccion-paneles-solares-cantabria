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
from matplotlib.patches import Arc, PathPatch
from matplotlib.path import Path as RutaGrafica
from rasterio.windows import from_bounds
from paneles_solares.datos.corregir_inventario import partes_poligonales
from paneles_solares.datos.inventario import densidad_municipal
from paneles_solares.datos.tecnologia import ESCENARIOS, resumen_observado, ventanas_revisadas
from paneles_solares.rutas import PNOA, huella_archivo, ruta_proyecto
from paneles_solares.visualizacion.panel_indicadores import ficha_recorte
from paneles_solares.visualizacion.pvgis import parametros, referencia

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RAIZ = Path(__file__).resolve().parents[1]
CAMPANIA = RAIZ / "runs/campanias/2023/v0.3.1"
DOCUMENTOS = RAIZ / "docs"
FIGURAS = DOCUMENTOS / "figuras"
AZUL = "#236a91"
VERDE = "#377a68"
GRIS = "#a9b5bd"
MESES = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
MESES_CORTOS = [mes[:3].capitalize() for mes in MESES]


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf8"))


def guardar(figura, nombre):
    figura.savefig(FIGURAS / f"{nombre}.png", dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(figura)


def numero(valor, decimales=2, millares="."):
    return f"{valor:,.{decimales}f}".replace(",", " ").replace(".", ",").replace(" ", millares)


GEOMETRIAS_PIELAGOS = [(30, -90, "Este", AZUL), (30, 0, "Sur", VERDE),
                      (30, 90, "Oeste", "#984e20"), (10, 0, "Sur", "#674a92")]


def parametros_pielagos(angulo, aspecto):
    entrada = SimpleNamespace(latitud=43.407229, longitud=-3.943124, inclinacion_pvgis=angulo,
                              aspecto_pvgis=aspecto, perdidas_pct=14)
    return parametros(entrada, 2023)


def comparar_geometrias():
    """Controla emplazamiento y meteorología, variando solo la geometría."""
    fig, (horas, meses) = plt.subplots(2, 1, figsize=(8.4, 5.2), layout="constrained")
    cifras = {}
    for angulo, aspecto, nombre, color in GEOMETRIAS_PIELAGOS:
        serie = referencia(RAIZ / "runs/cache_pvgis", "seriescalc", parametros_pielagos(angulo, aspecto), solo_cache=True)
        julio = serie[serie.index.month == 7]
        perfil = julio.groupby(julio.index.hour).mean()
        mensual = serie.groupby(serie.index.month).sum()
        if angulo == 30:
            horas.plot(perfil.index, perfil, color=color, label=nombre)
            cifras[f"Pico{nombre}"] = str(perfil.idxmax())
        if aspecto == 0:
            sufijo = "Sur" if angulo == 30 else "SurBajo"
            meses.plot(mensual.index, mensual, color=color, marker="o", markersize=3, label=f"{angulo}°")
            cifras[f"Enero{sufijo}"] = numero(mensual[1], 1)
            cifras[f"Julio{sufijo}"] = numero(mensual[7], 1)
    horas.set(xlim=(0, 23), xticks=[0, 4, 8, 12, 16, 20, 23], xlabel="Hora UTC", ylabel="kW por kWp",
              title="Orientación con 30° de inclinación · Día medio de julio")
    horas.legend(frameon=False, ncols=3, loc="upper left")
    meses.set(xticks=range(1, 13), xticklabels=MESES_CORTOS,
              ylabel="kWh por kWp", title="Inclinación de módulos al sur · Energía mensual de 2023")
    meses.legend(frameon=False, ncols=2, loc="upper left")
    for eje in (horas, meses):
        eje.set_ylim(bottom=0)
        eje.grid(axis="y", alpha=.23)
    guardar(fig, "geometria_energia_pielagos")
    return cifras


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
    fuentes = huellas.iloc[vecinos].get("origen_deteccion", pd.Series("unet", index=cortes.index))
    hoja = ventana_id.rsplit("_f", 1)[0] + ".tif"
    with rasterio.open(PNOA / hoja) as ortofoto:
        if ortofoto.crs != huellas.crs or not shapely.box(*ortofoto.bounds).covers(ventana):
            raise ValueError("La ortofoto original de 2023 no cubre el recorte de Comillas")
        ventana_raster = from_bounds(*ventana.bounds, transform=ortofoto.transform)
        rgb = ortofoto.read([1, 2, 3], window=ventana_raster, out_shape=(3, 512, 512), masked=True)
        if rgb.mask.any():
            raise ValueError("Hay píxeles sin imagen en el ejemplo de Comillas")
    recortes[2023] = (ficha_recorte(ventana, [], "modelo", 512, 512), np.moveaxis(rgb.data, 0, -1))
    fig, ejes = plt.subplots(1, 4, figsize=(10, 2.7), layout="constrained")
    for eje, (anio, (recorte, rgb)) in zip(ejes, sorted(recortes.items())):
        eje.imshow(rgb, extent=(0, recorte["ancho"], recorte["alto"], 0))
        mascaras = [(recorte["mascara"], "#21aaff")]
        titulo = "LabelMe"
        if anio == 2023:
            mascaras = []
            titulo = "Inventario" if "origen_deteccion" in huellas else "U-Net"
            for fuente, color in (("unet", "#ffb934"), ("manual", "#21aaff")):
                partes = [p for corte in cortes.loc[fuentes.eq(fuente)] for p in shapely.get_parts(corte) if p.area > 0]
                ficha = ficha_recorte(ventana, partes, "modelo", 512, 512)
                mascaras.append((ficha["mascara"], color))
        for mascara, color in mascaras:
            for poligono in shapely.get_parts(shapely.geometry.shape(mascara)):
                anillos = [RutaGrafica(anillo.coords, closed=True)
                           for anillo in (poligono.exterior, *poligono.interiors)]
                eje.add_patch(PathPatch(RutaGrafica.make_compound_path(*anillos), facecolor=color,
                                        edgecolor=color, alpha=.55, linewidth=.7))
        eje.set_title(f"{anio} · {titulo}", fontsize=10)
        eje.set_axis_off()
    guardar(fig, "ortofotos_comillas")


def comparar_revision(huellas, revision):
    """Muestra el efecto de la revisión en dos recortes de la misma ortofoto."""
    ejemplos = {
        "edificio_141868__2023_visor": "Falso positivo\nretirado",
        "edificio_113859__2023_visor": "Paneles\nrecuperados",
    }
    manifiesto = ruta_proyecto(revision["manifiesto"])
    if huella_archivo(manifiesto) != revision["manifiesto_sha256"]:
        raise ValueError("El manifiesto de revisión difiere del usado en el inventario")
    recortes = pd.read_csv(manifiesto, keep_default_na=False).set_index("tile_id")
    prediccion = ruta_proyecto(revision["inventario_automatico"])
    if huella_archivo(prediccion) != revision["inventario_automatico_sha256"]:
        raise ValueError("La predicción automática difiere de la usada en la fusión")
    anterior = RAIZ / "runs/indicadores/unet_actual/detecciones.gpkg"
    colecciones = [
        gpd.read_file(anterior, layer="detecciones", columns=[]),
        gpd.read_file(prediccion, layer="detecciones", columns=[]),
        huellas,
    ]
    titulos = ("U-Net v0.1.0", "U-Net de diciembre", "Inventario revisado")
    fig, ejes = plt.subplots(2, 3, figsize=(8.5, 5.25), layout="constrained")
    for i, (tile_id, etiqueta) in enumerate(ejemplos.items()):
        fila = recortes.loc[tile_id]
        foto = manifiesto.parent / "images" / f"{tile_id}.png"
        if huella_archivo(foto) != fila.imagen_sha256:
            raise ValueError(f"La imagen difiere de la que se revisó: {tile_id}")
        xmin, ymin, xmax, ymax = (float(fila[c]) for c in ("xmin", "ymin", "xmax", "ymax"))
        ventana = shapely.box(xmin, ymin, xmax, ymax)
        rgb = plt.imread(foto)
        for j, (eje, tabla, titulo) in enumerate(zip(ejes[i], colecciones, titulos)):
            eje.imshow(rgb, extent=(xmin, xmax, ymin, ymax))
            vecinos = tabla.sindex.query(ventana, predicate="intersects")
            mascara = tabla.geometry.iloc[vecinos].intersection(ventana).union_all()
            color = "#21aaff" if j == 2 else "#ffb934"
            for poligono in partes_poligonales(mascara):
                anillos = [RutaGrafica(anillo.coords, closed=True)
                           for anillo in (poligono.exterior, *poligono.interiors)]
                eje.add_patch(PathPatch(RutaGrafica.make_compound_path(*anillos), facecolor=color,
                                        edgecolor=color, alpha=.62, linewidth=1.1))
            eje.text(.04, .06, f"{numero(mascara.area, 1)} m²", transform=eje.transAxes, color="white",
                     bbox={"facecolor": "#133045", "edgecolor": "none", "pad": 3}, fontsize=9)
            eje.set(xticks=[], yticks=[])
            if i == 0:
                eje.set_title(titulo, fontsize=11)
            if j == 0:
                eje.set_ylabel(etiqueta, rotation=0, ha="right", va="center", labelpad=12, fontsize=10)
    guardar(fig, "revision_manual_2023")


def territorio(solo_tablas=False, escribir_tablas=True):
    base = CAMPANIA / "inventario.gpkg"
    municipios = gpd.read_file(base, layer="municipios")
    cobertura = gpd.read_file(base, layer="cobertura_procesada").geometry.iloc[0]
    densidad = densidad_municipal(municipios, cobertura)
    campos = ["codigo", "municipio", "area_horizontal_m2", "cobertura_km2", "cobertura_pct", "densidad_m2_km2"]
    if escribir_tablas:
        densidad[campos].to_csv(CAMPANIA / "densidad_municipal_2023.csv", index=False)
    if solo_tablas:
        return
    mayor = densidad.loc[densidad.densidad_m2_km2.idxmax()]
    mapa = densidad.assign(area_ha=(densidad.area_horizontal_m2 / 1e4).where(densidad.cobertura_km2.gt(0)))
    fig, ax = plt.subplots(figsize=(8.3, 4.2), layout="constrained")
    mapa.plot(column="area_ha", cmap="Blues", ax=ax, edgecolor="#a3b7c5", linewidth=.42,
              missing_kwds={"color": "#c3c9cd", "label": "Sin cobertura"},
              legend=True, legend_kwds={"label": "Huella horizontal (ha)", "shrink": .72})
    ax.set_axis_off()
    altos = mapa.nlargest(3, "area_ha")
    desplazamientos = {"Santander": (-22, 18), "Camargo": (-40, -20), "Medio Cudeyo": (12, -12)}
    for fila in altos.itertuples():
        punto = fila.geometry.representative_point()
        ax.annotate(fila.municipio, (punto.x, punto.y), xytext=desplazamientos.get(fila.municipio, (5, 6)),
                    textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "-", "lw": .7})
    guardar(fig, "mapa_deteccion_regional_2023")

    ranking = mapa.nlargest(8, "area_horizontal_m2").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 2.85), layout="constrained")
    barras = ax.barh(ranking.municipio, ranking.area_horizontal_m2,
                     color=[AZUL if x in altos.municipio.values else "#78a6bb" for x in ranking.municipio])
    ax.bar_label(barras, labels=[numero(x, 0) for x in ranking.area_horizontal_m2], padding=4, fontsize=9)
    ax.set(xlabel="Superficie horizontal detectada (m²)", xlim=(0, ranking.area_horizontal_m2.max() * 1.17))
    ax.xaxis.set_major_formatter(lambda x, _: numero(x, 0))
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    guardar(fig, "superficie_municipios_2023")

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
    return altos, mayor


def perfiles(mensual, horarios, total, series):
    fechas = pd.to_datetime(horarios.fecha_utc, utc=True)
    esperado = pd.date_range("2023-01-01", "2024-01-01", inclusive="left", freq="h", tz="UTC")
    if not pd.DatetimeIndex(fechas).equals(esperado):
        raise ValueError("La figura necesita todas las horas de 2023 ordenadas en UTC")
    clima = mensual.groupby("mes").produccion_kwh.sum() / 1e6
    meteo = horarios.groupby(fechas.dt.month).energia_kwh.sum() / 1e6
    if list(clima.index) != list(range(1, 13)) or not np.allclose(
        [clima.sum(), meteo.sum()], [total["produccion_kwh"] / 1e6, series["produccion_kwh"] / 1e6],
    ):
        raise ValueError("Los meses del gráfico deben conciliar con los totales anuales")

    fig, ax = plt.subplots(figsize=(8.3, 3.75), layout="constrained")
    barras = ax.bar(meteo.index, meteo, color="#7cafc4", width=.68, label="Meteorología de 2023")
    ax.bar_label(barras, labels=[numero(x, 2) for x in meteo], padding=4, fontsize=8)
    ax.plot(clima.index, clima, "o-", color="#164a64", markersize=4, label="Climatología 2005–2023")
    ax.set(xticks=range(1, 13), xticklabels=MESES_CORTOS, ylabel="Energía estimada (GWh)",
           ylim=(0, max(clima.max(), meteo.max()) * 1.17))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1), ncols=2)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    guardar(fig, "produccion_mensual_2023")

    media = (horarios.groupby([fechas.dt.month.rename("mes"), fechas.dt.hour.rename("hora")])
             .potencia_kw.mean().unstack() / 1e3)
    fig, ax = plt.subplots(figsize=(8.3, 3.1), layout="constrained")
    mapa = ax.imshow(media, aspect="auto", interpolation="nearest", cmap="YlGnBu", vmin=0)
    ax.set(yticks=range(12), yticklabels=MESES_CORTOS, xticks=range(0, 24, 2), xlabel="Hora UTC")
    fig.colorbar(mapa, ax=ax, label="Potencia media (MW)")
    guardar(fig, "potencia_mes_hora_2023")

    fig, ax = plt.subplots(figsize=(8.3, 2.5), layout="constrained")
    ax.plot(media.loc[1], "--", label="Enero", color=AZUL, linewidth=2)
    ax.plot(media.loc[7], label="Julio", color=VERDE, linewidth=2)
    ax.set(xlabel="Hora UTC", ylabel="Potencia media (MW)", xlim=(0, 23), xticks=range(0, 24, 3))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    guardar(fig, "perfil_horario_regional_2023")

    lectura = {}
    for nombre, energia in (("Clima", clima), ("Meteo", meteo)):
        lectura[f"Semestre{nombre}"] = numero(100 * energia.loc[4:9].sum() / energia.sum(), 1)
        lectura[f"MesPico{nombre}"] = MESES[energia.idxmax() - 1]
        lectura[f"EnergiaPico{nombre}"] = numero(energia.max())
    for mes, nombre in [(1, "Enero"), (7, "Julio")]:
        lectura[f"Potencia{nombre}"] = numero(media.loc[mes].max(), 1)
        lectura[f"Hora{nombre}"] = str(media.loc[mes].idxmax())
    lectura["FilaMeteo"] = " & ".join(numero(x) for x in meteo)
    lectura["FilaClima"] = " & ".join(numero(x) for x in clima)
    return lectura


def geometria(detalle, solo_tablas=False, escribir_tablas=True):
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
    if escribir_tablas:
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
    if escribir_tablas:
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
    inclinada = orientacion.area_modulos_m2
    b = ax.bar(sectores, inclinada, color=[AZUL] * 8 + ["#a1afb7"], width=.72)
    ax.bar_label(b, labels=[numero(valor, 0) for valor in inclinada], padding=3, fontsize=8)
    ax.set(ylabel="Área inclinada (m²)", ylim=(0, inclinada.max() * 1.20))
    ax.yaxis.set_major_formatter(lambda x, _: numero(x, 0))
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    guardar(fig, "orientacion_lidar_2023")
    origen_geometria(totales, colores, etiquetas)
    return totales, orientacion


def origen_geometria(totales, colores, etiquetas):
    fig, (plano, barra) = plt.subplots(1, 2, figsize=(8.4, 2.45), width_ratios=(1, 1.65), layout="constrained")
    plano.plot([0, 3.6], [0, 1.63], color=AZUL, linewidth=4, solid_capstyle="round")
    plano.plot([0, 3.6], [0, 0], color="#5e6c73", linewidth=1.6)
    plano.plot([3.6, 3.6], [0, 1.63], "--", color=GRIS, linewidth=1.2)
    plano.add_patch(Arc((0, 0), 2.25, 2.25, theta1=0, theta2=24.4, color="#5e6c73"))
    plano.text(1.25, .085, r"$\beta$", fontsize=11)
    plano.text(1.4, .94, r"Superficie del módulo  $A_m$", fontsize=10, rotation=24.4)
    plano.text(1.8, -.37, r"Huella horizontal  $A_h$", ha="center", fontsize=10)
    plano.set(xlim=(-.05, 4), ylim=(-.57, 2.2), aspect="equal")
    plano.set_axis_off()

    areas = totales.area_horizontal_m2
    porcentajes = 100 * areas / areas.sum()
    inicio = 0
    for clave, etiqueta in etiquetas.items():
        porcentaje = porcentajes.get(clave, 0)
        if porcentaje == 0:
            continue
        barra.barh(0, porcentaje, left=inicio, height=.42, color=colores[clave], label=etiqueta)
        texto = "white" if clave == "lidar" else "#102b36"
        barra.text(inicio + porcentaje / 2, 0, f"{numero(porcentaje, 1)} %", ha="center", va="center",
                   color=texto, fontsize=11, weight="bold")
        inicio += porcentaje
    barra.set(xlim=(0, 100), ylim=(-.42, .7), title="Qué geometría se aplicó a la huella de 2023")
    barra.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, .2), ncols=1, fontsize=9)
    barra.set_axis_off()
    guardar(fig, "origen_geometria_2023")


def energia_anual(series):
    casos = ["Referencia 200 Wp/m²", "Persistencia baja", "Persistencia alta", "Renovación integral"]
    claves = ["produccion_kwh", *(f"produccion_kwh_{e}" for e in ESCENARIOS)]
    if "produccion_kwh_uniforme" in series:
        casos[:1] = ["Estimación por época", "Referencia uniforme 200 Wp/m²"]
        claves.insert(1, "produccion_kwh_uniforme")
    energia = [series[c] / 1e6 for c in claves]
    fig, ax = plt.subplots(figsize=(8.3, 2.8), layout="constrained")
    barras = ax.barh(casos, energia, color=[AZUL] + ["#78a6bb"] * (len(casos) - 1), height=.58)
    ax.bar_label(barras, labels=[numero(x, 1) for x in energia], fontsize=10, padding=4)
    ax.invert_yaxis()
    ax.set(xlabel="Energía simulada con meteorología de 2023 (GWh)", xlim=(0, max(energia) * 1.15))
    ax.grid(axis="x", alpha=.22)
    ax.set_axisbelow(True)
    guardar(fig, "energia_anual_2023")


def vuelos_manuales(manuales):
    anios = [str(anio) for anio in manuales]
    fig, (huella, terreno) = plt.subplots(1, 2, figsize=(8.3, 2.8), layout="constrained")
    magnitudes = [
        (huella, [fila["area_m2"] for fila in manuales.values()], "Paneles dibujados (m²)", AZUL, 0),
        (terreno, [fila["cobertura_m2"] / 1e6 for fila in manuales.values()], "Terreno revisado (km²)", VERDE, 2),
    ]
    for eje, valores, titulo, color, decimales in magnitudes:
        barras = eje.bar(anios, valores, color=color, width=.57)
        eje.bar_label(barras, labels=[numero(x, decimales) for x in valores], fontsize=10, padding=3)
        eje.set(title=titulo, ylim=(0, max(valores) * 1.22))
        eje.grid(axis="y", alpha=.2)
        eje.set_axisbelow(True)
    huella.yaxis.set_major_formatter(lambda x, _: numero(x, 0))
    terreno.yaxis.set_major_formatter(lambda x, _: numero(x, 1))
    guardar(fig, "superficie_vuelos_manuales")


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


def sensibilidad(total, escribir_tablas=True):
    filas = []
    potencia_uniforme = total.get("potencia_kwp_uniforme", total["potencia_kwp"])
    energia_uniforme = total.get("produccion_kwh_uniforme", total["produccion_kwh"])
    for densidad in (.163, .2, .218):
        filas.append((f"{densidad * 1000:g} Wp/m²", potencia_uniforme * densidad / .2,
                      energia_uniforme * densidad / .2))
    for perdida in (.10, .20):
        filas.append((f"Pérdidas del {perdida:.0%}", total["potencia_kwp"],
                      total["produccion_kwh"] * (1 - perdida) / .86))
    for escenario in ESCENARIOS:
        filas.append((escenario, total[f"nominal_kwp_{escenario}"], total[f"produccion_kwh_{escenario}"]))
    if total.get("densidad_historica"):
        filas.append(("Estimación por época", total["potencia_kwp"], total["produccion_kwh"]))
    tabla = pd.DataFrame(filas, columns=["supuesto", "potencia_kwp", "produccion_kwh"])
    if escribir_tablas:
        tabla.to_csv(CAMPANIA / "sensibilidad.csv", index=False)
    return tabla


def cifras(total, tabla_sensibilidad, series, manuales, sectores, territorio, lecturas, revision=None, detalle=None):
    altos, mayor = territorio
    aumento = total["area_modulos_estimada_m2"] - total["area_horizontal_m2"]
    magnitudes = {
        "AreaHorizontal": numero(total["area_horizontal_m2"], 0, r"\,"),
        "CoberturaRegional": numero(total["cobertura_procesada_m2"] / 1e6, millares=r"\,"),
        "AreaModulos": numero(total["area_modulos_estimada_m2"], 0, r"\,"),
        "AumentoArea": numero(aumento, 0, r"\,"),
        "AumentoAreaPct": numero(100 * aumento / total["area_horizontal_m2"], 1),
        "Componentes": numero(total["componentes"], 0, r"\,"),
        "PotenciaComun": numero(total["potencia_kwp"] / 1e3),
        "EnergiaClima": numero(total["produccion_kwh"] / 1e6),
        "EnergiaMeteo": numero(series["produccion_kwh"] / 1e6),
        "BrechaAnual": numero(abs(series["produccion_kwh"] - total["produccion_kwh"]) / 1e6),
        "EvidenciaPreviaPct": numero(100 * total["area_evidencia_previa_m2"] / total["area_horizontal_m2"]),
        "CoberturaHistoricaPct": numero(100 * total["area_revisada_previa_m2"] / total["area_horizontal_m2"]),
        "LidarPct": numero(100 * total["area_lidar_m2"] / total["area_horizontal_m2"], 1),
        "AzimutPct": numero(100 * total["area_azimut_lidar_m2"] / total["area_horizontal_m2"], 1),
        "MunicipioDenso": mayor.municipio,
        "ValorMunicipioDenso": numero(mayor.densidad_m2_km2, 0, r"\,"),
        "MunicipiosMayorArea": ", ".join(altos.municipio.iloc[:-1]) + " y " + altos.municipio.iloc[-1],
        "MunicipiosMayorAreaPct": numero(100 * altos.area_horizontal_m2.sum() / total["area_horizontal_m2"], 1),
        "DensidadBajaPotencia": numero(tabla_sensibilidad.potencia_kwp.iloc[0] / 1e3, 1),
        "DensidadAltaPotencia": numero(tabla_sensibilidad.potencia_kwp.iloc[2] / 1e3, 1),
        "PerdidaBajaEnergia": numero(tabla_sensibilidad.produccion_kwh.iloc[3] / 1e6, 1),
        "PerdidaAltaEnergia": numero(tabla_sensibilidad.produccion_kwh.iloc[4] / 1e6, 1),
        "MeteoBaja": numero(series["produccion_kwh_persistencia_baja"] / 1e6, 1),
        "MeteoRenovacion": numero(series["produccion_kwh_renovacion_alta"] / 1e6, 1),
        **lecturas,
    }
    con_azimut = sectores.drop(index="Sin azimut").area_modulos_m2
    magnitudes["SectorMayor"] = con_azimut.idxmax()
    magnitudes["AreaSectorMayor"] = numero(con_azimut.max(), 0, r"\,")
    for nombre, fila in zip(("Catorce", "Diecisiete", "Veinte"), manuales.values()):
        magnitudes["Cobertura" + nombre] = numero(fila["cobertura_m2"] / 1e6)
        magnitudes["Area" + nombre] = numero(fila["area_m2"], 0, r"\,")
        magnitudes["Recortes" + nombre] = numero(fila["recortes"], 0, r"\,")
    if revision is not None:
        magnitudes["RecortesRevisionActual"] = numero(revision["recortes"], 0, r"\,")
        magnitudes["RecortesVaciosActual"] = numero(revision["recortes_ausentes"], 0, r"\,")
        magnitudes["CoberturaRevisionActual"] = numero(revision["cobertura_m2"] / 1e6)
        magnitudes["AreaManualActual"] = numero(revision["area_manual_m2"], 0, r"\,")
        magnitudes["AreaManualActualPct"] = numero(100 * revision["area_manual_m2"] / total["area_horizontal_m2"], 1)
        prediccion = ruta_proyecto(revision["inventario_automatico"])
        ficha_automatica = leer_json(prediccion.with_name("ejecucion.json"))
        magnitudes["AreaAutomaticaActual"] = numero(ficha_automatica["area_m2"], 0, r"\,")
        magnitudes["HuellasAutomaticasActual"] = numero(ficha_automatica["componentes"], 0, r"\,")
    if total.get("densidad_historica"):
        superficie = detalle.area_modulos_estimada_m2
        anterior = 0.
        for anio, nombre in ((2014, "Catorce"), (2017, "Diecisiete"), (2020, "Veinte")):
            parte = float((superficie * detalle[f"fraccion_visible_{anio}"]).sum())
            anterior += parte
            magnitudes["Cuota" + nombre] = numero(100 * parte / superficie.sum())
        magnitudes.update(
            CuotaDesconocida=numero(100 * (1 - anterior / superficie.sum())),
            DensidadMedia=numero(1000 * total["densidad_media_kwp_por_m2_modulo"]),
            PotenciaUniforme=numero(total["potencia_kwp_uniforme"] / 1e3),
            EnergiaUniforme=numero(series["produccion_kwh_uniforme"] / 1e6),
            CambioPotencia=numero(100 * (1 - total["potencia_kwp"] / total["potencia_kwp_uniforme"])),
        )
    if filtro := total.get("filtro_area"):
        magnitudes.update(
            FiltroArea=numero(filtro["area_minima_automatica_m2"]),
            HuellasDescartadas=numero(filtro["componentes_descartados"], 0, r"\,"),
            AreaDescartada=numero(filtro["area_bruta_descartada_m2"], 1),
        )
    (DOCUMENTOS / "resultados_2023.tex").write_text(
        "% Generado por docs/generar_figuras.py\n" +
        "".join(r"\newcommand{\%s}{%s}" % par + "\n" for par in magnitudes.items()), encoding="utf8",
    )


def main(solo_tablas=False, solo_figuras=False):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    datos = leer_json(CAMPANIA / "resumen_regional.json")
    procedencia = leer_json(CAMPANIA / "procedencia.json")
    if (datos["anio"], datos["alcance"], datos["densidad_kwp_por_m2_modulo"], datos["perdidas_pct"]) != (
        2023, "regional", .2, 14,
    ):
        raise ValueError("Estos documentos requieren la campaña regional de 2023 y su referencia base de 200 Wp/m² y 14 % de pérdidas")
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
    revision = procedencia["inferencia"].get("revision_manual")
    columnas = ["origen_deteccion"] if revision else []
    huellas = gpd.read_file(CAMPANIA / "inventario.gpkg", layer="detecciones", columns=columnas)
    revisadas = list(ventanas_revisadas(manifiesto, 2023, huellas.crs))
    manuales = resumen_observado(revisadas)
    comun = set.intersection(*[{f.ventana for f, _, _ in revisadas if f.anio == anio} for anio in manuales])
    municipios = territorio(escribir_tablas=not solo_figuras)
    lecturas = perfiles(mensual, horas, datos, series)
    _, sectores = geometria(detalle, escribir_tablas=not solo_figuras)
    energia_anual(series)
    comparar_ortofotos(manifiesto, huellas, revisadas)
    if revision:
        comparar_revision(huellas, revision)
    vuelos_manuales(manuales)
    evidencia(datos)
    lecturas.update(comparar_geometrias(), RecortesComunes=numero(len(comun), 0, r"\,"))
    cifras(datos, sensibilidad(datos, escribir_tablas=not solo_figuras), series, manuales, sectores,
           municipios, lecturas, revision, detalle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campania", type=ruta_proyecto, default=CAMPANIA)
    parser.add_argument("--salida-docs", type=ruta_proyecto, default=DOCUMENTOS)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument("--solo-tablas", action="store_true", help="Escribe los CSV sin abrir ortofotos ni generar figuras")
    modo.add_argument("--solo-figuras", action="store_true", help="Genera las figuras y LaTeX sin escribir los CSV")
    args = parser.parse_args()
    CAMPANIA = args.campania
    DOCUMENTOS = args.salida_docs
    FIGURAS = DOCUMENTOS / "figuras"
    if not args.solo_tablas:
        FIGURAS.mkdir(parents=True, exist_ok=True)
    main(args.solo_tablas, args.solo_figuras)
