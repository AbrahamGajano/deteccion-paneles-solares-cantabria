"""Activa de forma explícita una versión de U-Net ResNet34."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from paneles_solares.modelos.unet import cargar_modelo
from paneles_solares.rutas import PESOS_UNET, guardar_json_atomico, huella_archivo, ruta_proyecto, ruta_registrada


def promover(candidato: Path, referencia: Path = PESOS_UNET) -> Path:
    """Verifica el checkpoint y activa una copia identificada por su SHA-256."""
    metadatos = candidato.with_name("entrenamiento.json")
    ficha = json.loads(metadatos.read_text(encoding="utf-8")) if metadatos.is_file() else None
    versiones = referencia.parent / "versiones"
    versiones.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=versiones) as temporal:
        copia = Path(temporal) / "modelo.pt"
        shutil.copyfile(candidato, copia)
        huella = huella_archivo(copia)
        if ficha is not None and (ficha["estado"], ficha.get("pesos_sha256")) != ("completo", huella):
            raise ValueError("El candidato no corresponde a un entrenamiento terminado")
        cargar_modelo(copia, torch.device("cpu"))
        destino = versiones / f"{huella}.pt"
        try:
            destino.hardlink_to(copia)
        except FileExistsError:
            pass
        if huella_archivo(destino) != huella:
            raise ValueError(f"Versión almacenada alterada: {destino}")
    guardar_json_atomico(referencia.with_name("unet_activo.json"), {
        "sha256": huella, "arquitectura": "unet_resnet34", "origen": ruta_registrada(candidato),
        "entrenamiento": ficha,
    }, indent=2)
    return destino


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidato", type=ruta_proyecto, help="best.pt de la ejecución evaluada o referencia original")
    args = parser.parse_args()
    print(promover(args.candidato))
