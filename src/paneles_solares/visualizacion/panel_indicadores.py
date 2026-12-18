"""Genera un panel estático desde un único inventario regional y sus agregados."""

import argparse
import base64
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.affinity import affine_transform

from paneles_solares.datos.inventario import CAPA_REVISION, densidad_municipal
from paneles_solares.datos.tecnologia import CAMPANIAS_MANUALES, resumen_observado, ventanas_revisadas
from paneles_solares.rutas import EDIFICIOS_CATASTRO, huella_archivo, ruta_proyecto

PLANTILLAS = Path(__file__).with_name("plantillas")


def geojson(tabla, simplificacion=0):
    datos = tabla.to_crs(4326).copy()
    if simplificacion:
        datos.geometry = datos.geometry.simplify(simplificacion, preserve_topology=True)
    datos.geometry = shapely.set_precision(datos.geometry.array, 0.0000001)
    return json.loads(datos.to_json(drop_id=True))


def ficha_recorte(ventana, poligonos, estado, ancho, alto):
    xmin, ymin, xmax, ymax = ventana.bounds
    sx, sy = ancho / (xmax - xmin), alto / (ymin - ymax)
    union = shapely.union_all(poligonos)
    forma = affine_transform(union, [sx, 0, 0, sy, -xmin * sx, -ymax * sy])
    return {"estado": estado, "ancho": ancho, "alto": alto,
            "area": round(union.area, 4), "mascara": shapely.geometry.mapping(shapely.set_precision(forma, .01))}


def exploracion_historica(detecciones, municipios, tecnologia, anio, cobertura, alcance):
    if not tecnologia:
        return {}, {}, {}
    manifiesto = ruta_proyecto(tecnologia["manifiesto"])
    if huella_archivo(manifiesto) != tecnologia["sha256"]:
        raise ValueError("El manifiesto del visor difiere del usado para publicar")
    muestras, cajas, capas = {}, {}, {}
    entradas = list(ventanas_revisadas(manifiesto, anio, detecciones.crs))
    if not entradas:
        return {}, {}, {}
    for fila, ventana, poligonos in entradas:
        fichas = muestras.setdefault(fila.ventana, {})
        fichas[str(fila.anio)] = ficha_recorte(ventana, poligonos, fila.estado, int(fila.ancho), int(fila.alto))
        cajas[fila.ventana] = ventana
        marcos, positivos = capas.setdefault(fila.anio, ([], []))
        marcos.append({"id": fila.ventana, "estado": fila.estado, "geometry": ventana})
        positivos.extend({"id": fila.ventana, "geometry": p} for p in poligonos)
    sitio = gpd.GeoDataFrame({"id": list(cajas), "geometry": list(cajas.values())}, crs=detecciones.crs)
    sitio.geometry = sitio.centroid
    sitios_municipio = sitio.sjoin(municipios[["codigo", "municipio", "geometry"]], how="left")
    fichas = {}
    for f in sitios_municipio.drop_duplicates("id").to_crs(4326).itertuples():
        ventana = cajas[f.id]
        if (anio, alcance) == (2023, "regional") or cobertura.covers(ventana):
            vecinos = detecciones.sindex.query(ventana, predicate="intersects")
            cortes = detecciones.geometry.iloc[vecinos].intersection(ventana)
            poligonos = [p for corte in cortes for p in shapely.get_parts(corte) if p.area > 0]
            muestras[f.id][str(anio)] = ficha_recorte(ventana, poligonos, "modelo", 512, 512)
        fichas[f.id] = {
            "codigo": f.codigo if pd.notna(f.codigo) else "",
            "municipio": f.municipio if pd.notna(f.municipio) else "Fuera del límite municipal",
            "centro": [round(f.geometry.y, 7), round(f.geometry.x, 7)],
            "limites": ventana.bounds, "anios": muestras[f.id],
        }

    historico = {}
    for anio, (marcos, positivos) in capas.items():
        historico[anio] = {nombre: geojson(gpd.GeoDataFrame(registros, geometry="geometry", crs=detecciones.crs))
                           if registros else {"type": "FeatureCollection", "features": []}
                           for nombre, registros in (("ventanas", marcos), ("mascaras", positivos))}
    return fichas, historico, resumen_observado(entradas)


def contexto_cartografico(procedencia, ids):
    registro = procedencia.get("inferencia", {})
    catastro = ruta_proyecto(registro.get("catastro", EDIFICIOS_CATASTRO))
    if "inventario" not in procedencia or not catastro.is_file():
        return {}
    if registro.get("catastro_sha256") and huella_archivo(catastro) != registro["catastro_sha256"]:
        raise ValueError("La cartografía del visor difiere de la usada durante la inferencia")
    inventario = ruta_proyecto(procedencia["inventario"])
    contexto = {}
    for capa, campos in {"edificios": ["id_edificio", "uso_del_suelo"],
                         "parcelas": ["id_parcela", "referencia_catastral"]}.items():
        archivo = inventario.with_name(f"detecciones_{capa}.csv")
        if not archivo.is_file():
            continue
        clave = campos[0]
        relaciones = pd.read_csv(archivo, usecols=["id_deteccion", clave])
        relaciones = relaciones.loc[relaciones.id_deteccion.isin(ids)].drop_duplicates()
        if relaciones.empty:
            continue
        valores = ",".join("'" + valor.replace("'", "''") + "'" for valor in sorted(relaciones[clave].unique()))
        entidades = gpd.read_file(catastro, layer=capa, columns=campos, where=f"{clave} IN ({valores})")
        relaciones = relaciones.loc[relaciones[clave].isin(entidades[clave])]
        contexto[capa] = {"geojson": geojson(entidades, .000002),
                           "relaciones": relaciones.groupby("id_deteccion")[clave].agg(list).to_dict()}
    return contexto


def perfiles_horarios(salida, meteorologia):
    if not meteorologia:
        return {}
    carpeta = salida / "horarias" / str(meteorologia["anio"])
    perfiles = {}
    for archivo, campos in (("horaria_regional.csv", []), ("horaria_municipal.csv.gz", ["codigo"])):
        ruta = carpeta / archivo
        if not ruta.is_file():
            continue
        datos = pd.read_csv(ruta, usecols=["fecha_utc", "potencia_kw", *campos], dtype={"codigo": str})
        fechas = pd.to_datetime(datos.fecha_utc, utc=True)
        datos = datos.assign(mes=fechas.dt.month, hora=fechas.dt.hour)
        if not campos:
            datos["codigo"] = "regional"
        diario = datos.groupby(["codigo", "mes", "hora"]).potencia_kw.mean().round(6)
        for codigo, valores in diario.groupby(level=0):
            perfiles[codigo] = {mes: mes_horas.droplevel([0, 1]).reindex(range(24), fill_value=0).tolist()
                                for mes, mes_horas in valores.groupby(level=1)}
    return perfiles


def crear_panel(salida, total, resumen, mensual, municipios, detecciones, procedencia, meteorologia=None,
                compartir=None, *, cobertura, recortes=None):
    """Solo simplifica las geometrías de dibujo. El CSV conserva las áreas de cálculo."""
    cartografia = municipios[["codigo", "municipio", "geometry"]].merge(
        resumen.drop(columns="municipio"), on="codigo", validate="one_to_one",
    )
    cartografia = densidad_municipal(cartografia, cobertura)
    campos_cobertura = ["codigo", "cobertura_km2", "cobertura_pct", "densidad_m2_km2"]
    tablas = resumen.merge(cartografia[campos_cobertura], on="codigo", how="left", validate="one_to_one")
    anio = total["anio"]
    shapely.prepare(cobertura)
    muestras, historico, observados = exploracion_historica(
        detecciones, municipios, procedencia.get("tecnologia"), anio, cobertura, total["alcance"],
    )
    campanias = [*sorted(historico), anio]
    servicios = {
        a: f"https://geoservicios.cantabria.es/inspire/rest/services/Ortofoto_{a}_WebMercator/MapServer"
        for a in campanias if a in (*CAMPANIAS_MANUALES, 2023)
    }
    servicio = procedencia.get("servicio_ortofoto")
    if servicio:
        url = urlsplit(servicio)
        if url.scheme != "https" or not url.netloc or url.query or url.fragment:
            raise ValueError("Indica una URL HTTPS base de MapServer sin consulta ni fragmento")
        servicios[anio] = servicio.rstrip("/")
    columnas = [c for c in ("id_deteccion", "area_horizontal_m2", "potencia_kwp", "produccion_kwh",
                            "area_evidencia_previa_m2", "origen_deteccion") if c in detecciones]
    deteccion_panel = detecciones if "area_m2" in detecciones else detecciones.assign(area_m2=detecciones.geometry.area)
    puntos_utm = detecciones.geometry.representative_point()
    puntos = puntos_utm.to_crs(4326)
    codigos = gpd.GeoDataFrame(geometry=puntos_utm).sjoin(municipios[["codigo", "geometry"]], how="left")
    deteccion_panel = deteccion_panel.assign(codigo=codigos.loc[~codigos.index.duplicated(), "codigo"].fillna(""))
    datos = {
        "total": total,
        "hipotesis": {"tecnologia": bool(procedencia.get("tecnologia")),
                      "anio_densidad_tecnologica": (procedencia.get("tecnologia") or {}).get(
                          "anio_densidad_contemporanea", anio),
                      "densidad_historica": procedencia.get("densidad_historica", False),
                      "densidad_media_kwp_por_m2_modulo": procedencia.get(
                          "densidad_media_kwp_por_m2_modulo", procedencia["densidad_kwp_por_m2_modulo"]),
                      **{c: procedencia[c] for c in ("densidad_kwp_por_m2_modulo", "perdidas_pct", "pv")}},
        "municipios": geojson(cartografia, 0.00006),
        "detecciones": geojson(deteccion_panel[columnas + ["codigo", "area_m2", "geometry"]], 0.000001),
        "recortes_revisados": None if recortes is None else geojson(recortes[["estado", "geometry"]]),
        "puntos": np.round(np.column_stack((puntos.y, puntos.x)), 7).tolist(),
        "campanias": campanias, "muestras": muestras, "historico": historico, "ortofotos": servicios,
        "totales_observados": observados,
        "contexto": contexto_cartografico(procedencia, detecciones.id_deteccion),
        "anio_contexto": procedencia.get("inferencia", {}).get("anio_catastro", 2023),
        "mensual": mensual.groupby("mes")["produccion_kwh"].sum().to_dict(),
        "mensual_municipal": {str(c): grupo.set_index("mes").produccion_kwh.to_dict()
                              for c, grupo in mensual.groupby("codigo")},
        "tablas": tablas.astype(object).where(pd.notna(tablas), None).to_dict("records"),
        "meteorologia": meteorologia,
        "perfil_horario": perfiles_horarios(salida, meteorologia),
    }
    json_utf8 = json.dumps(datos, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    partes = {
        "DATOS": base64.b64encode(gzip.compress(json_utf8, mtime=0)).decode("ascii"),
        "CSS": (PLANTILLAS / "panel_indicadores.css").read_text(encoding="utf-8-sig"),
        "JS": (PLANTILLAS / "panel_indicadores.js").read_text(encoding="utf-8-sig"),
        "LEAFLET_CSS": (PLANTILLAS / "leaflet/leaflet.css").read_text(encoding="utf-8"),
        "LEAFLET_JS": (PLANTILLAS / "leaflet/leaflet.js").read_text(encoding="utf-8"),
    }
    html = (PLANTILLAS / "panel_indicadores.html").read_text(encoding="utf-8-sig")
    for clave, valor in partes.items():
        html = html.replace(f"@@{clave}@@", valor)
    destinos = {salida / "panel_indicadores.html"}
    if compartir:
        destinos.add(compartir)
    for destino in destinos:
        archivo = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=destino.parent,
                                     suffix=".tmp", delete=False)
        temporal = Path(archivo.name)
        try:
            with archivo:
                archivo.write(html)
            temporal.replace(destino)
        finally:
            temporal.unlink(missing_ok=True)


def regenerar_panel(carpeta, compartir=None, anio_meteo=None):
    """Reconstruye únicamente el visor de una publicación existente."""
    def leer_json(archivo):
        return json.loads(archivo.read_text(encoding="utf-8"))

    gpkg = carpeta / "inventario.gpkg"
    total = leer_json(carpeta / "resumen_regional.json")
    procedencia = leer_json(carpeta / "procedencia.json")
    meteorologia = None
    horarias = carpeta / "horarias"
    series = horarias / str(anio_meteo or total["anio"]) / "procedencia.json"
    if not anio_meteo and not series.is_file():
        candidatas = sorted(horarias.glob("[0-9][0-9][0-9][0-9]/procedencia.json"))
        if len(candidatas) > 1:
            raise ValueError("Hay varios años meteorológicos. Selecciona uno con --anio-meteo")
        if candidatas:
            series = candidatas[0]
    if anio_meteo or series.is_file():
        serie = leer_json(series)
        if serie["detalle_sha256"] != procedencia["detalle_sha256"] or serie["anio_meteo"] != int(series.parent.name):
            raise ValueError(f"Las series de {series.parent.name} no corresponden a los resultados de esta publicación")
        meteorologia = {"anio": serie["anio_meteo"], "produccion_kwh": serie["produccion_kwh"]}
    municipios = gpd.read_file(gpkg, layer="municipios")
    cobertura = gpd.read_file(gpkg, layer="cobertura_procesada").geometry.iloc[0]
    huellas = gpd.read_file(gpkg, layer="detecciones")
    recortes = (gpd.read_file(gpkg, layer=CAPA_REVISION)
                if "revision_manual" in procedencia.get("inferencia", {}) else None)
    resumen = pd.read_csv(carpeta / "resumen_municipal.csv", dtype={"codigo": str})
    mensual = pd.read_csv(carpeta / "produccion_mensual.csv", dtype={"codigo": str})
    crear_panel(carpeta, total, resumen, mensual, municipios, huellas, procedencia, meteorologia, compartir,
                cobertura=cobertura, recortes=recortes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenera el panel sin repetir la inferencia ni PVGIS")
    parser.add_argument("carpeta", type=ruta_proyecto, help="Directorio de la publicación existente")
    parser.add_argument("--compartir", type=ruta_proyecto, help="Escribe la misma versión portable en este HTML")
    parser.add_argument("--anio-meteo", type=int, help="Año meteorológico entre las series de la publicación")
    args = parser.parse_args()
    regenerar_panel(args.carpeta, args.compartir, args.anio_meteo)
