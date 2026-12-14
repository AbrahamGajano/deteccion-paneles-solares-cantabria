"""Ajusta planos sobre las huellas regionales usando ventanas LiDAR disponibles."""

import argparse
from datetime import date
from concurrent.futures import ProcessPoolExecutor


import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import box, from_wkb, intersects_xy

from paneles_solares.lidar.ajuste_planos import CRITERIOS, decidir_inclinacion, diagnosticar_bloques
from paneles_solares.lidar.preparar_revision import inventariar_casos, leer_nubes
from paneles_solares.rutas import guardar_json_atomico, huella_archivo, ruta_proyecto


def asignar_ventanas(detecciones, ventanas):
    """Escoge ventanas completas que contienen la huella y todo su anillo."""
    if detecciones.crs != ventanas.crs:
        raise ValueError("Las ventanas LiDAR y las detecciones necesitan el mismo CRS")
    margen = CRITERIOS["anillo_maximo"]
    limites = detecciones.geometry.bounds.to_numpy()
    consulta = box(*(limites + [-margen, -margen, margen, margen]).T)
    i, j = ventanas.sindex.query(consulta, predicate="within")
    if not len(i):
        return []
    bounds = ventanas.geometry.bounds.to_numpy()[j]
    espacio = (limites[i] - bounds) * [1, 1, -1, -1]
    orden = pd.DataFrame({"i": i, "j": j, "margen": espacio.min(axis=1)})
    orden = orden.sort_values(["i", "margen", "j"], ascending=[True, False, True]).drop_duplicates("i")
    return list(orden[["i", "j"]].itertuples(index=False, name=None))


def puntos_ventana(wkb, bounds, rutas, crs):
    poligono = from_wkb(wkb)
    ventana = box(*bounds)
    nube = leer_nubes(rutas, crs)
    puntos = np.column_stack([nube.x, nube.y, nube.z])
    # Los puntos de ruido y excluidos no describen la superficie física.
    puntos = puntos[~np.isin(nube.classification, [7, 18]) & ~np.asarray(nube.withheld, dtype=bool)]
    disponibles = intersects_xy(poligono.buffer(CRITERIOS["anillo_maximo"]), puntos[:, 0], puntos[:, 1])
    puntos = puntos[disponibles]
    dentro = intersects_xy(poligono, puntos[:, 0], puntos[:, 1])
    return puntos, poligono, dentro, ventana


def ajustar(tarea):
    identificador, wkb, bounds, rutas, crs, contexto_id = tarea
    puntos, poligono, dentro, ventana = puntos_ventana(wkb, bounds, rutas, crs)
    resultado = decidir_inclinacion(puntos, poligono, dentro, 0.1, 0.1, 2., 500, 42, CRITERIOS, ventana)
    decision = resultado["decision"]
    normal = resultado["ajuste"]["normal"] if decision["origen"] == "estimada" else [None] * 3
    bloques = (diagnosticar_bloques(puntos[dentro], resultado["ajuste"], CRITERIOS)
               if decision["origen"] == "estimada" else {})
    return dict(
        id_panel=identificador, origen=decision["origen"], motivo=decision["motivo"],
        inclinacion_estimada=decision["inclinacion_estimada"], n_puntos=int(dentro.sum()),
        normal_x=normal[0], normal_y=normal[1], normal_z=normal[2], id_ventana_lidar=contexto_id, **bloques,
    )


def calcular(archivo, preparacion, recortes, salida, anio, inicio, fin, trabajadores=6, complemento=None):
    """Ajusta los contextos completos disponibles sin cambiar el inventario."""
    fecha_inicio, fecha_fin = (date.fromisoformat(valor + "-01") for valor in (inicio, fin))
    if fecha_inicio.year != anio or fecha_fin.year != anio or fecha_inicio > fecha_fin:
        raise ValueError("El intervalo de adquisición LiDAR debe corresponder a la campaña")
    detecciones = gpd.read_file(archivo, layer="detecciones")
    if not detecciones.anio.eq(anio).all():
        raise ValueError("El inventario no corresponde a la campaña indicada")
    ventanas = inventariar_casos(preparacion, recortes)
    if complemento is not None:
        ventanas_nuevas = inventariar_casos(*complemento)
        ventanas = pd.concat([ventanas, ventanas_nuevas], ignore_index=True)
    if not ventanas.anio.eq(anio).all():
        raise ValueError("Las ventanas LiDAR pertenecen a otra campaña")
    pares = asignar_ventanas(detecciones, ventanas)
    print(f"LiDAR con contexto completo: {len(pares)}/{len(detecciones)}", flush=True)
    tareas = [
        (detecciones.id_deteccion.iloc[i], detecciones.geometry.iloc[i].wkb,
         ventanas.geometry.iloc[j].bounds, ventanas.rutas_laz.iloc[j], ventanas.crs,
         ventanas.id_panel.iloc[j])
        for i, j in pares
    ]
    campos = ["id_panel", "origen", "motivo", "inclinacion_estimada", "n_puntos",
              "normal_x", "normal_y", "normal_z", "id_ventana_lidar", "bloques_validos",
              "variacion_bloques_grados", "variacion_inclinacion_bloques_grados"]
    filas = []
    with ProcessPoolExecutor(max_workers=trabajadores) as ejecutor:
        for numero, fila in enumerate(ejecutor.map(ajustar, tareas, chunksize=20), 1):
            filas.append(fila)
            if numero % 500 == 0:
                print(f"Planos evaluados: {numero}/{len(tareas)}", flush=True)
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla = pd.DataFrame(filas, columns=campos)
    tabla["anio"] = anio
    temporal = salida.with_suffix(".tmp")
    tabla.to_csv(temporal, index=False)
    temporal.replace(salida)
    metadatos = {
        "anio": anio, "inicio_lidar": inicio, "fin_lidar": fin,
        "inventario_sha256": huella_archivo(archivo), "resumen_sha256": huella_archivo(salida),
        "contextos_completos": len(pares), "ajustes_aceptados": int(tabla.origen.eq("estimada").sum()),
        "preparacion_sha256": huella_archivo(preparacion / "recortes.gpkg"),
        "recortes": str(recortes), "metodo": "RANSAC sobre las huellas regionales con anillo completo",
        "criterios": CRITERIOS, "umbral_m": 0.1, "anillo_inicial_m": 2., "iteraciones": 500, "semilla": 42,
    }
    if complemento is not None:
        metadatos["complemento"] = {
            "preparacion_sha256": huella_archivo(complemento[0] / "recortes.gpkg"),
            "recortes": str(complemento[1]),
        }
    guardar_json_atomico(salida.with_suffix(".procedencia.json"), metadatos, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for campo in ("inventario", "preparacion", "recortes", "salida"):
        parser.add_argument(f"--{campo}", type=ruta_proyecto, required=True)
    parser.add_argument("--anio", type=int, required=True)
    parser.add_argument("--inicio-lidar", required=True, help="Inicio de adquisición YYYY-MM")
    parser.add_argument("--fin-lidar", required=True, help="Fin de adquisición YYYY-MM")
    parser.add_argument("--trabajadores", type=int, default=6)
    parser.add_argument("--complemento", nargs=2, type=ruta_proyecto, metavar=("VENTANAS", "RECORTES"))
    args = parser.parse_args()
    calcular(args.inventario, args.preparacion, args.recortes, args.salida, args.anio,
             args.inicio_lidar, args.fin_lidar, args.trabajadores, args.complemento)


if __name__ == "__main__":
    main()
