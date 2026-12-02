"""Rutas y funciones comunes para trabajar con los manifests."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from paneles_solares.rutas import ruta_proyecto

POOL = ruta_proyecto("data/pool")
LABELING = ruta_proyecto("data/labeling")

MANIFEST = POOL / "manifest.csv"
MANIFEST_LABELING = LABELING / "manifest.csv"

SPLITS = ("train", "val", "test")

CAMPOS = [
    "tile_id",
    "origen",
    "estado",
    "tipo",
    "uso",
    "uso_anterior",
    "instancias",
    "modelo_yolo",
    "confianza_yolo",
    "detecciones_yolo",
    "umbral_yolo",
    "motivo",
    "tif",
    "fila",
    "columna",
    "ancho",
    "alto",
    "num_edificios",
    "anio", "ventana", "xmin", "ymin", "xmax", "ymax", "crs",
    "revision_origen", "zonas_reservadas", "modelo_sha256", "propuesta_instancias", "evidencia",
    "fuente_imagen", "imagen_sha256",
]


def cargar_manifest(ruta: Path = MANIFEST) -> pd.DataFrame:
    """Carga un manifest o crea uno vacío si no existe.

    Args:
        ruta: Ruta del manifest que se quiere cargar.

    Returns:
        pd.DataFrame: Datos guardados en el manifest.
    """

    if not ruta.exists():
        return pd.DataFrame(columns=CAMPOS)

    tabla = pd.read_csv(
        ruta,
        dtype=object,  # Permite actualizar campos con números y conservar los vacíos.
        keep_default_na=False,
    )
    return tabla.reindex(columns=[*tabla.columns, *[campo for campo in CAMPOS if campo not in tabla]], fill_value="")


def guardar_manifest(
    manifest: pd.DataFrame,
    ruta: Path,
) -> None:
    """Guarda un manifest completo.

    Args:
        manifest: Datos que se quieren guardar.
        ruta: Ruta del archivo CSV.
    """

    ruta.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(dir=ruta.parent, suffix=".tmp", delete=False) as archivo:
        temporal = Path(archivo.name)
    try:
        manifest.sort_values("tile_id").to_csv(temporal, index=False, encoding="utf-8")
        temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)


def nueva_fila(registro: dict, origen: str) -> dict:
    """Crea una fila nueva con todos los campos del manifest.

    Args:
        registro: Información original de la tesela.
        origen: Motivo por el que se seleccionó la imagen.

    Returns:
        dict: Nueva fila preparada para añadir al manifest.
    """

    fila = {campo: registro.get(campo, "") for campo in CAMPOS}

    fila.update(
        origen=origen,
        estado="pendiente",
        uso="pendiente",
    )

    return fila


def rutas_muestra(carpeta: Path, tile_id: str, *, juntas=False) -> tuple[Path, Path]:
    """Devuelve el PNG de images/ y el JSON de annotations/ para tile_id."""

    imagen = carpeta / "images" / f"{tile_id}.png"
    anotacion = carpeta / ("images" if juntas else "annotations") / f"{tile_id}.json"

    return imagen, anotacion
