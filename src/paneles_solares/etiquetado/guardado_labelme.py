"""Conserva las ediciones de un lote cuando Windows falla al reemplazar sus JSON."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path


class ArchivosLabelMe:
    """Adapta el reemplazo de archivos solo para las anotaciones del lote abierto."""

    def __init__(self, carpeta):
        self.carpeta = carpeta.resolve()
        self.diario = self.carpeta.parent / ".guardado-labelme.sqlite"

    def __getattr__(self, nombre):
        return getattr(os, nombre)

    def replace(self, origen, destino):
        try:
            os.replace(origen, destino)
        except FileNotFoundError as error:
            origen, destino = Path(origen).resolve(), Path(destino).resolve()
            if (getattr(error, "winerror", None) != 3 or origen.parent != self.carpeta
                    or destino.parent != self.carpeta or destino.suffix != ".json"
                    or not origen.is_file()):
                raise
            contenido = origen.read_bytes()
            json.loads(contenido)
            with closing(sqlite3.connect(self.diario)) as db:
                self._preparar_diario(db)
                db.execute("INSERT OR REPLACE INTO pendientes VALUES (?, ?)", (destino.name, contenido))
                db.commit()
                self._aplicar(db, destino, contenido)

    def recuperar(self):
        if not self.diario.is_file():
            return
        with closing(sqlite3.connect(self.diario)) as db:
            self._preparar_diario(db)
            pendientes = db.execute("SELECT nombre, contenido FROM pendientes").fetchall()
            for nombre, contenido in pendientes:
                destino = (self.carpeta / nombre).resolve()
                if destino.parent != self.carpeta or destino.suffix != ".json":
                    raise ValueError(f"Ruta de recuperación de LabelMe inválida: {nombre}")
                json.loads(contenido)
                self._aplicar(db, destino, contenido)

    @staticmethod
    def _preparar_diario(db):
        db.execute("CREATE TABLE IF NOT EXISTS pendientes (nombre TEXT PRIMARY KEY, contenido BLOB NOT NULL)")

    def _aplicar(self, db, destino, contenido):
        with destino.open("wb") as archivo:
            archivo.write(contenido)
            archivo.flush()
            os.fsync(archivo.fileno())
        if destino.read_bytes() != contenido:
            raise OSError(f"LabelMe no pudo verificar la escritura de {destino}")
        db.execute("DELETE FROM pendientes WHERE nombre = ?", (destino.name,))
        db.commit()
