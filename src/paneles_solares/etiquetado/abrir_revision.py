"""Abre un lote en LabelMe y selecciona la primera imagen pendiente."""

import argparse
import json
import sys

from natsort import natsorted, os_sorted

from paneles_solares.etiquetado.guardado_labelme import ArchivosLabelMe
from paneles_solares.rutas import RAIZ, bloquear_ejecucion, ruta_proyecto


def primera_pendiente(carpeta):
    imagenes = list(carpeta.glob("*.png"))
    try:
        ordenadas = os_sorted(imagenes)
    except OSError:
        ordenadas = natsorted(imagenes)
    for imagen in ordenadas:
        anotacion = imagen.with_suffix(".json")
        if not anotacion.is_file():
            return imagen
        datos = json.loads(anotacion.read_text(encoding="utf-8"))
        if (datos.get("flags") or {}).get("revisada") is not True:
            return imagen
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lote", type=ruta_proyecto, help="Carpeta que contiene lote.json e images/")
    args = parser.parse_args()
    carpeta = args.lote / "images"
    if not (args.lote / "lote.json").is_file() or not any(carpeta.glob("*.png")):
        parser.error(f"No hay imágenes en un lote completo en {args.lote}")

    from labelme import _label_file
    from labelme.__main__ import main as abrir_labelme

    with bloquear_ejecucion(args.lote / "labelme"):
        archivos = ArchivosLabelMe(carpeta)
        archivos.recuperar()
        _label_file.os = archivos
        entrada = primera_pendiente(carpeta) or carpeta
        config = RAIZ / "docs" / "labelme_revision.yaml"
        sys.argv = ["labelme", str(entrada), "--config", str(config)]
        return abrir_labelme()


if __name__ == "__main__":
    sys.exit(main())
