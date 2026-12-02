"""Incorpora al pool las imágenes revisadas y deja en labeling lo pendiente."""

import argparse
from pathlib import Path

import pandas as pd

from paneles_solares.datos.anotaciones import excluida, revisar_par
from paneles_solares.datos.coleccion import (
    LABELING,
    POOL,
    cargar_manifest,
    guardar_manifest,
    nueva_fila,
    rutas_muestra,
)
from paneles_solares.rutas import bloquear_ejecucion, guardar_json_atomico, huella_archivo, ruta_proyecto


def cargar_pendientes(labeling: Path) -> pd.DataFrame:
    """Carga labeling y registra los PNG que se hayan añadido manualmente.

    Args:
        labeling: Carpeta temporal de etiquetado.

    Returns:
        pd.DataFrame: Manifest de las imágenes pendientes.
    """

    pendientes = cargar_manifest(labeling / "manifest.csv")
    registrados = set(pendientes["tile_id"])

    for imagen in sorted((labeling / "images").glob("*.png")):
        if imagen.stem in registrados:
            continue

        fila = nueva_fila({"tile_id": imagen.stem}, "manual")
        pendientes.loc[len(pendientes)] = fila

    # Registramos los archivos manuales antes de moverlos para poder reanudar.
    guardar_manifest(pendientes, labeling / "manifest.csv")

    return pendientes


def localizar_par(
    tile_id: str,
    labeling: Path,
    pool: Path,
    *,
    juntas=False,
) -> tuple[Path, Path]:
    """Localiza el par aunque una incorporación anterior quedara interrumpida.

    Args:
        tile_id: Identificador de la imagen.
        labeling: Carpeta de origen.
        pool: Colección global.

    Returns:
        tuple[Path, Path]: Ubicación actual del PNG y del JSON.
    """

    imagen, anotacion = rutas_muestra(labeling, tile_id, juntas=juntas)
    imagen_pool, anotacion_pool = rutas_muestra(pool, tile_id)

    if not imagen.exists() and imagen_pool.exists():
        imagen = imagen_pool

    if not anotacion.exists() and anotacion_pool.exists():
        anotacion = anotacion_pool

    return imagen, anotacion


def actualizar_estado(fila: pd.Series, datos: dict) -> pd.Series:
    """Marca la muestra como válida o descartada según LabelMe.

    Args:
        fila: Registro de la imagen.
        datos: Anotación revisada de LabelMe.

    Returns:
        pd.Series: Registro preparado para incorporarlo al pool.
    """

    # La fila combina textos del CSV con números, como el total de instancias.
    fila = fila.astype(object)

    if excluida(datos):
        fila["estado"] = "descartada"
        fila["uso"] = "no_usar"
        fila["tipo"] = ""
        fila["instancias"] = ""
        fila["motivo"] = "marcada en LabelMe"

    else:
        fila["estado"] = "valida"
        fila["uso"] = "pendiente"
        fila["tipo"] = "positiva" if datos["shapes"] else "negativa"
        fila["instancias"] = len(datos["shapes"])
        fila["motivo"] = ""

    return fila


def mover_al_pool(
    tile_id: str,
    datos: dict,
    labeling: Path,
    pool: Path,
    *,
    juntas=False,
) -> None:
    """Mueve el par al pool y actualiza la ruta de la imagen dentro del JSON.

    Args:
        tile_id: Identificador de la muestra.
        datos: Anotación revisada.
        labeling: Carpeta de origen.
        pool: Carpeta de destino.

    Raises:
        FileExistsError: El destino ya contiene una imagen o anotación original.
    """

    imagen, anotacion = rutas_muestra(labeling, tile_id, juntas=juntas)
    imagen_pool, anotacion_pool = rutas_muestra(pool, tile_id)

    # Comprobamos ambos destinos antes de mover nada para no pisar originales.
    if imagen.exists() and imagen_pool.exists():
        raise FileExistsError(imagen_pool)

    if anotacion.exists() and anotacion_pool.exists():
        raise FileExistsError(anotacion_pool)

    imagen_pool.parent.mkdir(parents=True, exist_ok=True)
    anotacion_pool.parent.mkdir(parents=True, exist_ok=True)

    if imagen.exists():
        imagen.rename(imagen_pool)

    if anotacion.exists():
        anotacion.rename(anotacion_pool)

    # LabelMe debe poder abrir la imagen desde su nueva ubicación.
    datos["imagePath"] = "../images/" + imagen_pool.name

    guardar_json_atomico(anotacion_pool, datos, indent=2)


def incorporar(
    labeling: Path = LABELING,
    pool: Path = POOL,
    *,
    preetiquetadas=False,
) -> tuple[int, int]:
    """Incorpora las revisadas y mantiene las incompletas o incorrectas en labeling.

    Args:
        labeling: Carpeta con las imágenes que se están etiquetando.
        pool: Colección global de imágenes revisadas.

    Returns:
        tuple[int, int]: Cantidad incorporada y cantidad que sigue pendiente.

    Raises:
        ValueError: Un identificador ya incorporado conserva archivos duplicados en
            labeling.
    """

    with bloquear_ejecucion(pool):
        return incorporar_pendientes(labeling, pool, preetiquetadas)


def incorporar_pendientes(labeling, pool, preetiquetadas):
    if preetiquetadas and not (labeling / "lote.json").is_file():
        raise ValueError(f"No se encontró un lote de preetiquetado completo en {labeling}")
    pendientes = cargar_manifest(labeling / "manifest.csv") if preetiquetadas else cargar_pendientes(labeling)
    manifest = cargar_manifest(pool / "manifest.csv")
    registrados = set(manifest["tile_id"])

    incorporadas = 0

    for indice, fila in pendientes.iterrows():
        tile_id = fila["tile_id"]

        # Si el pool ya se guardó antes de una interrupción, falta limpiar su registro.
        if tile_id in registrados:
            imagen, anotacion = rutas_muestra(labeling, tile_id, juntas=preetiquetadas)

            if imagen.exists() or anotacion.exists():
                raise ValueError(
                    f"ID ya incorporado con archivos duplicados: {tile_id}"
                )

            revisar_par(*rutas_muestra(pool, tile_id))
            pendientes = pendientes.drop(indice)
            continue

        imagen, anotacion = localizar_par(tile_id, labeling, pool, juntas=preetiquetadas)

        try:
            datos = revisar_par(imagen, anotacion)
            if preetiquetadas and fila["imagen_sha256"] and huella_archivo(imagen) != fila["imagen_sha256"]:
                raise ValueError(f"La imagen difiere de la entregada para revisar: {imagen.name}")
        except (OSError, ValueError, TypeError, KeyError) as error:
            pendientes.loc[indice, "motivo"] = str(error)
            print(f"Pendiente {tile_id}: {error}")
            continue
        if preetiquetadas and (datos.get("flags") or {}).get("revisada") is not True:
            pendientes.loc[indice, "motivo"] = "Falta la confirmación revisada en LabelMe"
            continue

        fila = actualizar_estado(fila, datos)
        if preetiquetadas:
            fila["revision_origen"] = "LabelMe: revisión completa"
            if fila["tipo"] == "negativa" and int(fila["propuesta_instancias"]) == 0:
                fila["uso"] = "no_usar"
                fila["motivo"] = "Negativa sin falso positivo de U-Net al umbral de referencia"
        mover_al_pool(tile_id, datos, labeling, pool, juntas=preetiquetadas)

        manifest = pd.concat([manifest, fila.to_frame().T], ignore_index=True).fillna("")
        guardar_manifest(manifest, pool / "manifest.csv")

        registrados.add(tile_id)
        pendientes = pendientes.drop(indice)
        incorporadas += 1

    # Las descartadas también salen de labeling, pero quedan en el pool como no_usar.
    guardar_manifest(pendientes, labeling / "manifest.csv")

    return incorporadas, len(pendientes)


def main() -> None:
    """Incorpora lo revisado y muestra lo que todavía necesita atención."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lote", type=ruta_proyecto, help="Lote de propuestas revisadas en LabelMe")
    args = parser.parse_args()
    incorporadas, pendientes = incorporar(args.lote or LABELING, preetiquetadas=args.lote is not None)

    print(f"Incorporadas al pool: {incorporadas}")
    print(f"Pendientes en labeling: {pendientes}")


if __name__ == "__main__":
    main()
