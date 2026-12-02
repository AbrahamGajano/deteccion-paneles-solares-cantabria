"""Empaqueta los artefactos reutilizables de la publicación de 2023."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from paneles_solares.rutas import RAIZ, huella_archivo, ruta_proyecto
from paneles_solares.visualizacion.pvgis import CLAVES_PVGIS, URL_PVGIS, parametros

PREFIJO = "cantabria-v0.1.0"
PUBLICACION = Path("runs/campanias/2023_publicada")
INFERENCIA = Path("runs/indicadores/unet_actual")
LIDAR = Path("runs/campanias/lidar_regional_2023")
HISTORICO = Path("data/datasets/seguimiento/labelme")
CACHE = Path("runs/cache_pvgis")
NOMBRES_MODELOS = {
    "unet_resnet34": "unet_actual",
    "unet_resnet34_anterior": "unet_anterior",
    "unet_resnet34_afinado": "unet_resnet34_afinado",
    "deeplabv3plus_resnet50": "deeplabv3plus_resnet50",
}


def crear_zip(destino, rutas, adicionales=None):
    with ZipFile(destino, "x", ZIP_DEFLATED, compresslevel=5) as salida:
        for ruta in sorted(set(rutas)):
            salida.write(RAIZ / ruta, ruta.as_posix())
        for nombre, contenido in (adicionales or {}).items():
            salida.writestr(nombre, contenido)


def procedencia_modelos():
    rutas = []
    fichas = {}
    for modelo, evaluacion in NOMBRES_MODELOS.items():
        ruta = Path("weights") / f"{modelo}.pt"
        informe = Path("runs/evaluacion") / evaluacion
        rutas.extend((ruta, informe / "resumen.csv", informe / "resultados.csv"))
        fichas[modelo] = {
            "pesos_sha256": huella_archivo(RAIZ / ruta),
            "evaluacion": informe.as_posix(),
            "papel": "referencia de producción 2023" if evaluacion == "unet_actual" else "comparación",
        }
    original = json.loads((RAIZ / INFERENCIA / "ejecucion.json").read_text(encoding="utf-8"))
    if fichas["unet_resnet34"]["pesos_sha256"] != original["modelo_sha256"]:
        raise ValueError("Los pesos de referencia difieren de los usados en el inventario original")
    particiones = []
    for split in ("train", "val", "test"):
        carpeta = RAIZ / "data/datasets/unet/images" / split
        particiones.extend(f"{split},{imagen.stem}" for imagen in sorted(carpeta.glob("*.png")))
    if not particiones:
        raise ValueError("Falta el dataset U-Net local para inventariar sus particiones")
    return rutas, {
        "modelos_2023.json": json.dumps(fichas, ensure_ascii=False, indent=2),
        "particiones_unet_locales.csv": "split,tile_id\n" + "\n".join(particiones) + "\n",
    }


def cache_publicacion():
    detalle = pd.read_csv(RAIZ / PUBLICACION / "energia_paneles.csv", usecols=CLAVES_PVGIS).drop_duplicates()
    rutas = []
    for fila in detalle.itertuples(index=False):
        for servicio, anio in (("PVcalc", None), ("seriescalc", 2023)):
            clave = json.dumps([URL_PVGIS, servicio, parametros(fila, anio)], sort_keys=True)
            rutas.append(CACHE / (hashlib.sha256(clave.encode()).hexdigest() + ".json.gz"))
    return rutas


def empaquetar_yolo(destino):
    rutas = []
    fichas = {}
    for modelo in ("yolo11n", "yolo11s"):
        entrenamiento = Path("runs/entrenamiento/cantabria") / modelo
        evaluacion = Path("runs/evaluacion/cantabria") / modelo / "revision"
        pesos = entrenamiento / "weights/best.pt"
        rutas.extend((pesos, entrenamiento / "results.csv", evaluacion / "resumen_predicciones.csv"))
        if (RAIZ / evaluacion / "resumen.csv").is_file():
            rutas.append(evaluacion / "resumen.csv")
        fichas[modelo] = {"pesos": pesos.as_posix(), "pesos_sha256": huella_archivo(RAIZ / pesos),
                          "evaluacion": evaluacion.as_posix()}
    crear_zip(destino, rutas, {"modelos_yolo.json": json.dumps(fichas, indent=2)})


def preparar(destino):
    destino.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destino) as temporal:
        temporal = Path(temporal)
        shutil.copyfile(RAIZ / PUBLICACION / "inventario.gpkg", temporal / f"{PREFIJO}-inventario-2023.gpkg")
        resultados = [
            p.relative_to(RAIZ) for p in (RAIZ / PUBLICACION).rglob("*")
            if p.is_file() and (p.suffix in (".csv", ".gz", ".json", ".html"))
        ]
        crear_zip(temporal / f"{PREFIJO}-resultados-2023.zip", resultados)
        inferencia = [INFERENCIA / nombre for nombre in (
            "detecciones.gpkg", "ejecucion.json", "detecciones_edificios.csv",
            "detecciones_parcelas.csv", "detecciones_municipios.csv",
        )]
        originales = pd.read_csv(RAIZ / HISTORICO / "manifest.csv")
        anotaciones = [HISTORICO / p for p in originales.anotacion]
        entradas = [*inferencia, *anotaciones, HISTORICO / "manifest.csv",
                    Path("data/geografia/municipios_cantabria.gpkg"),
                    LIDAR / "ajustes.csv", LIDAR / "ajustes.procedencia.json"]
        crear_zip(temporal / f"{PREFIJO}-entradas-2023.zip", entradas)
        rutas, fichas = procedencia_modelos()
        crear_zip(temporal / f"{PREFIJO}-modelos.zip", rutas, fichas)
        crear_zip(temporal / f"{PREFIJO}-cache-pvgis-2023.zip", cache_publicacion())
        archivos = sorted(temporal.iterdir())
        manifiesto = temporal / f"{PREFIJO}-SHA256SUMS.txt"
        manifiesto.write_text("".join(f"{huella_archivo(p)}  {p.name}\n" for p in archivos), encoding="utf-8")
        yolo = temporal / f"{PREFIJO}-modelos-yolo.zip"
        empaquetar_yolo(yolo)
        for ruta in (*archivos, manifiesto, yolo):
            final = destino / ruta.name
            ruta.replace(final)
            print(f"{final.name} · {final.stat().st_size / 10**6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=ruta_proyecto, default=ruta_proyecto("outputs/publicacion"))
    preparar(parser.parse_args().salida)
