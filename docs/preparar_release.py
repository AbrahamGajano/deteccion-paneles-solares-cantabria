"""Empaqueta los artefactos reutilizables de la publicación de 2023."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import geopandas as gpd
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


def cache_publicacion(publicacion=PUBLICACION, incluir_pielagos=False):
    detalle = pd.read_csv(RAIZ / publicacion / "energia_paneles.csv", usecols=CLAVES_PVGIS).drop_duplicates()
    rutas = []
    for fila in detalle.itertuples(index=False):
        for servicio, anio in (("PVcalc", None), ("seriescalc", 2023)):
            clave = json.dumps([URL_PVGIS, servicio, parametros(fila, anio)], sort_keys=True)
            rutas.append(CACHE / (hashlib.sha256(clave.encode()).hexdigest() + ".json.gz"))
    if incluir_pielagos:
        from generar_figuras import GEOMETRIAS_PIELAGOS, parametros_pielagos

        for angulo, aspecto, _, _ in GEOMETRIAS_PIELAGOS:
            clave = json.dumps([URL_PVGIS, "seriescalc", parametros_pielagos(angulo, aspecto)], sort_keys=True)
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


def preparar_original(destino):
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


def preparar_revision(destino, campania, version, evaluacion):
    """Reúne la campaña revisada y las entradas que identifica su procedencia."""
    publicacion = campania.resolve().relative_to(RAIZ)
    ficha = json.loads((campania / "procedencia.json").read_text(encoding="utf-8"))
    inferencia = ficha["inferencia"]
    revision = inferencia["revision_manual"]
    inventario = ruta_proyecto(ficha["inventario"]).relative_to(RAIZ)
    automatica = ruta_proyecto(revision["inventario_automatico"]).relative_to(RAIZ)
    manifiesto = ruta_proyecto(revision["manifiesto"]).relative_to(RAIZ)
    historico = ruta_proyecto(ficha["tecnologia"]["manifiesto"]).relative_to(RAIZ)
    lidar = ruta_proyecto(ficha["lidar"]).relative_to(RAIZ)
    pesos = ruta_proyecto(inferencia["modelo"]).relative_to(RAIZ)
    evaluacion = evaluacion.resolve().relative_to(RAIZ)
    for ruta, sello in (
        (inventario, ficha["inventario_sha256"]),
        (automatica, revision["inventario_automatico_sha256"]),
        (manifiesto, revision["manifiesto_sha256"]),
        (historico, ficha["tecnologia"]["sha256"]),
        (lidar, ficha["procedencia_lidar"]["resumen_sha256"]),
        (pesos, inferencia["modelo_sha256"]),
        (publicacion / "energia_paneles.csv", ficha["detalle_sha256"]),
    ):
        if huella_archivo(RAIZ / ruta) != sello:
            raise ValueError(f"El archivo difiere de la procedencia: {ruta}")
    test = json.loads((RAIZ / evaluacion / "evaluacion.json").read_text(encoding="utf-8"))
    if test["pesos_sha256"] != inferencia["modelo_sha256"]:
        raise ValueError("La evaluación corresponde a otros pesos")
    entradas = [manifiesto, historico, lidar, lidar.with_suffix(".procedencia.json"),
                Path("data/geografia/municipios_cantabria.gpkg")]
    revisados = gpd.read_file(RAIZ / inventario, layer="recortes_revisados", ignore_geometry=True)
    for fila in revisados.itertuples(index=False):
        archivo = manifiesto.parent / "annotations" / f"{fila.tile_id}.json"
        if huella_archivo(RAIZ / archivo) != fila.anotacion_sha256:
            raise ValueError(f"La anotación difiere de la utilizada: {archivo}")
        entradas.append(archivo)
    entradas.extend(historico.parent / p for p in pd.read_csv(RAIZ / historico).anotacion)
    for carpeta in (inventario.parent, automatica.parent, evaluacion):
        entradas.extend(p.relative_to(RAIZ) for p in (RAIZ / carpeta).iterdir()
                        if p.is_file() and p.suffix in (".gpkg", ".csv", ".json"))
    resultados = [
        p.relative_to(RAIZ) for p in campania.rglob("*")
        if p.is_file() and p.relative_to(campania).parts[0] != "documentos"
        and p.suffix in (".gpkg", ".csv", ".gz", ".json", ".html", ".png")
    ]
    base = f"cantabria-{version}"
    destino.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destino) as temporal:
        temporal = Path(temporal)
        paquetes = {
            f"{base}-resultados-2023.zip": resultados,
            f"{base}-entradas-2023.zip": entradas,
            f"{base}-cache-pvgis-2023.zip": cache_publicacion(publicacion, incluir_pielagos=True),
        }
        for nombre, rutas in paquetes.items():
            archivo = temporal / nombre
            crear_zip(archivo, rutas)
            with ZipFile(archivo) as paquete:
                if paquete.testzip() is not None or len(paquete.namelist()) != len(set(rutas)):
                    raise ValueError(f"ZIP incompleto: {nombre}")
            print(f"{nombre} · {len(set(rutas))} archivos", flush=True)
        modelo = temporal / f"unet-resnet34-cantabria-2023-{version}.pt"
        shutil.copyfile(RAIZ / pesos, modelo)
        archivos = sorted(temporal.iterdir())
        sumas = temporal / "SHA256SUMS.txt"
        sumas.write_text("".join(f"{huella_archivo(p)}  {p.name}\n" for p in archivos), encoding="utf-8")
        for archivo in (*archivos, sumas):
            final = destino / archivo.name
            archivo.replace(final)
            print(f"{final.name} · {final.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v0.3.0")
    parser.add_argument("--campania", type=ruta_proyecto)
    parser.add_argument("--evaluacion", type=ruta_proyecto,
                        default=ruta_proyecto("runs/evaluacion/unet_kaggle_2026-12-12"))
    parser.add_argument("--salida", type=ruta_proyecto)
    args = parser.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+", args.version):
        parser.error("--version debe tener el formato vX.Y.Z")
    if args.version == "v0.1.0":
        preparar_original(args.salida or ruta_proyecto("outputs/publicacion"))
    else:
        nombre_campania = "kaggle-2026-12-12-final" if args.version == "v0.2.0" else args.version
        campania = args.campania or ruta_proyecto(f"runs/campanias/2023/{nombre_campania}")
        preparar_revision(args.salida or ruta_proyecto(f"outputs/publicacion/{args.version}"),
                           campania, args.version, args.evaluacion)
