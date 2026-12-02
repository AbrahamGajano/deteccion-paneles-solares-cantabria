"""Rutas independientes del directorio desde el que se ejecute Python."""

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

RAIZ = Path(__file__).resolve().parents[2]


def ruta_proyecto(ruta: str | Path) -> Path:
    """Completa una ruta relativa a la raíz del proyecto; respeta las absolutas."""

    ruta = Path(ruta)
    if ruta.is_absolute():
        return ruta
    return RAIZ / ruta


def ruta_registrada(ruta: str | Path) -> str:
    """Registra rutas internas relativas al proyecto y externas como absolutas."""

    ruta = ruta_proyecto(ruta).resolve()

    if ruta.is_relative_to(RAIZ):
        return ruta.relative_to(RAIZ).as_posix()

    return str(ruta)


PNOA = ruta_proyecto("data/pnoa")
INDICE_TESELAS = ruta_proyecto("data/manifests/teselas.csv")
EDIFICIOS_CATASTRO = ruta_proyecto("data/geografia/catastro/edificios_cantabria.gpkg")
MUNICIPIOS_CANTABRIA = ruta_proyecto("data/geografia/municipios_cantabria.gpkg")
DATASETS = ruta_proyecto("data/datasets")
DATASET_UNET = DATASETS / "unet"
DATASET_YOLO = DATASETS / "yolo"

PESOS_UNET = ruta_proyecto("weights/unet_resnet34.pt")
PESOS_UNET_AFINADO = ruta_proyecto("weights/unet_resnet34_afinado.pt")
PESOS_DEEPLAB = ruta_proyecto("weights/deeplabv3plus_resnet50.pt")
PESOS_YOLO = ruta_proyecto("runs/entrenamiento/cantabria/yolo11s/weights/best.pt")
EVALUACION_UNET = ruta_proyecto("runs/evaluacion/unet_actual")
EVALUACION_UNET_AFINADO = ruta_proyecto("runs/evaluacion/unet_resnet34_afinado")
EVALUACION_DEEPLAB = ruta_proyecto("runs/evaluacion/deeplabv3plus_resnet50")
INDICADORES_UNET = ruta_proyecto("runs/indicadores/unet_actual")


def carpeta_ejecucion(base: Path, anio: int | None = None) -> Path:
    """Propone una ruta nueva, agrupada por campaña cuando corresponde."""
    identificador = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    return base / str(anio) / identificador if anio is not None else base / identificador


@contextmanager
def bloquear_ejecucion(destino: Path):
    """Permite un único escritor por salida y libera el bloqueo si termina el proceso."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    control = destino.with_name(f".{destino.name}.lock")
    with closing(sqlite3.connect(control, timeout=0)) as db:
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise RuntimeError(f"No se pudo bloquear la salida {destino}: {error}") from error
        yield


def pesos_unet_activos() -> Path:
    """Resuelve el modelo promovido y conserva los pesos de referencia originales."""
    ficha = PESOS_UNET.with_name("unet_activo.json")
    if not ficha.exists():
        return PESOS_UNET
    huella = json.loads(ficha.read_text(encoding="utf-8"))["sha256"]
    if len(huella) != 64 or any(c not in "0123456789abcdef" for c in huella):
        raise ValueError(f"Huella de pesos inválida en {ficha}")
    return PESOS_UNET.parent / "versiones" / f"{huella}.pt"


def huella_archivo(ruta: Path) -> str:
    """Calcula SHA256 por bloques de 1 MiB sin cargar todo el archivo en memoria."""

    huella = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            huella.update(bloque)
    return huella.hexdigest()


def guardar_json_atomico(ruta: Path, datos: dict, *, indent: int | None = None) -> None:
    """Sustituye un JSON al terminar de escribirlo, en el mismo directorio."""
    archivo = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=ruta.parent, suffix=".tmp", delete=False,
    )
    temporal = Path(archivo.name)
    try:
        with archivo:
            archivo.write(json.dumps(datos, ensure_ascii=False, indent=indent))
        temporal.replace(ruta)
    finally:
        temporal.unlink(missing_ok=True)


def reemplazar_carpeta(temporal: Path, destino: Path) -> None:
    """Publica un resultado terminado y retira únicamente su versión anterior.

    Se usa para entrenamientos y evaluaciones dentro de runs/. Si falla el cambio de
    nombre, se restaura la carpeta anterior.

    Args:
        temporal: Archivo o carpeta completa pendiente de publicar.
        destino: Ruta definitiva de la salida.

    Raises:
        ValueError: El destino queda fuera de runs o el temporal no es su carpeta
            hermana prevista.
        FileExistsError: Queda una sustitución anterior pendiente de revisar.
    """

    temporal = temporal.resolve()
    destino = destino.resolve()
    base = RAIZ / "runs"
    if not destino.is_relative_to(base) or destino == base:
        raise ValueError(f"Destino fuera de runs: {destino}")
    if temporal != destino.with_name(f".{destino.name}_preparando"):
        raise ValueError("La carpeta temporal debe ser hermana del destino")
    anterior = destino.with_name(f".{destino.name}_anterior")
    if anterior.exists():
        raise FileExistsError(
            f"Hay una operación anterior pendiente de revisar: {anterior}"
        )
    if destino.exists():
        destino.rename(anterior)
    try:
        temporal.rename(destino)
    except OSError:
        if anterior.exists():
            anterior.rename(destino)
        raise
    if anterior.exists():
        shutil.rmtree(anterior)
