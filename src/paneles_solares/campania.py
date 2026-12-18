"""Publica una campaña independiente a partir de TIFF o de detecciones existentes."""

import argparse
import json
import subprocess
import sys

import geopandas as gpd

from paneles_solares.datos.inventario import (
    CAPA_REVISION, area_en_edificios, filtrar_huellas, leer_inventario, publicar_geopackage,
)
from paneles_solares.datos.tecnologia import referencias_previas
from paneles_solares.geografia.ortofotos import comprobar_metadatos
from paneles_solares.rutas import (
    EDIFICIOS_CATASTRO, RAIZ, carpeta_ejecucion, huella_archivo, pesos_unet_activos, ruta_proyecto,
)
from paneles_solares.visualizacion.estimar_energia import (
    CACHE, DENSIDAD_REFERENCIA, PERDIDAS, estimar, magnitudes_salida, preparar_energia, publicar,
)
from paneles_solares.visualizacion.panel_indicadores import crear_panel
from paneles_solares.visualizacion.series_temporales import series


def ejecutar(modulo, *argumentos):
    subprocess.run([sys.executable, "-X", "utf8", "-m", modulo, *map(str, argumentos)],
                   cwd=RAIZ, check=True)


def inferir(args):
    if args.metadatos_ortofoto is None:
        raise ValueError("La inferencia desde TIFF requiere --metadatos-ortofoto")
    comprobar_metadatos(args.ortofotos, args.metadatos_ortofoto, args.anio)
    indice = args.salida / "teselas.csv"
    destino = args.salida / "detecciones"
    bbox = ["--bbox", *args.bbox] if args.bbox else []
    entrada = ["--anio", args.anio, "--ortofotos", args.ortofotos, "--catastro", args.catastro, *bbox]
    archivo = destino / "detecciones.gpkg"
    if archivo.exists():
        raise ValueError(f"Para reutilizar la inferencia terminada indica --inventario {archivo}")
    ejecutar("paneles_solares.geografia.teselas", *entrada, "--salida", indice,
             "--metadatos-ortofoto", args.metadatos_ortofoto)
    ejecutar("paneles_solares.modelos.indicadores_unet", *entrada, "--indice", indice,
             "--pesos", args.pesos, "--salida", destino, "--metadatos-ortofoto", args.metadatos_ortofoto)
    return archivo


def recalcular_lidar(args, archivo):
    if args.anio != 2023:
        raise ValueError("El catálogo de descargas configurado corresponde al LiDAR de 2023")
    lidar = args.salida / "lidar"
    complemento = []
    if args.preparacion_lidar:
        preparacion, recortes = args.preparacion_lidar
        if args.completar_lidar:
            nuevas = completar_recortes(archivo, preparacion, recortes, lidar)
            if nuevas:
                complemento = ["--complemento", *nuevas]
    else:
        preparacion, recortes = lidar / "preparacion", lidar / "recortes"
        ejecutar("paneles_solares.lidar.preparar_recortes", "--paneles", archivo, "--salida", preparacion)
        ejecutar("paneles_solares.lidar.descargar_recortar", "--limite", 0, "--preparacion", preparacion,
                 "--salida", recortes, "--temporales", lidar / "temporales", "--informes", lidar / "descarga")
    resumen = lidar / "ajustes.csv"
    ejecutar("paneles_solares.lidar.regional", "--inventario", archivo, "--preparacion", preparacion,
             "--recortes", recortes, "--salida", resumen, "--anio", 2023, "--inicio-lidar", "2023-09",
             "--fin-lidar", "2023-12", *complemento)
    return resumen


def completar_recortes(archivo, preparacion, recortes, lidar):
    """Descarga contextos para las huellas sin una ventana completa reutilizable."""
    from paneles_solares.lidar.preparar_recortes import (
        MARGEN, cargar_paneles, consultar_hojas, crear_recortes, guardar_preparacion, relacionar_hojas,
    )
    from paneles_solares.lidar.preparar_revision import inventariar_casos
    from paneles_solares.lidar.regional import asignar_ventanas

    paneles = cargar_paneles(archivo, "detecciones", 2023)
    reutilizadas = asignar_ventanas(paneles, inventariar_casos(preparacion, recortes))
    pendientes = paneles.drop(index=[i for i, _ in reutilizadas])
    print(f"Contexto LiDAR reutilizable: {len(reutilizadas)}; pendiente: {len(pendientes)}", flush=True)
    if pendientes.empty:
        return None
    ventanas = crear_recortes(pendientes, MARGEN)
    hojas = consultar_hojas()
    relaciones = relacionar_hojas(ventanas, hojas)
    destino, nubes = lidar / "preparacion", lidar / "recortes"
    guardar_preparacion(pendientes, ventanas, hojas, relaciones, destino)
    ejecutar("paneles_solares.lidar.descargar_recortar", "--limite", 0, "--preparacion", destino,
             "--salida", nubes, "--temporales", lidar / "temporales", "--informes", lidar / "descarga")
    return destino, nubes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anio", type=int, default=2023)
    parser.add_argument("--sin-panel", action="store_true", help="Calcula resultados sin generar el panel")
    fuente = parser.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--inventario", type=ruta_proyecto, help="detecciones.gpkg con ejecución y cobertura")
    fuente.add_argument("--ortofotos", type=ruta_proyecto, help="Carpeta de TIFF de una sola campaña")
    parser.add_argument("--metadatos-ortofoto", type=ruta_proyecto, help="JSON con fechas de adquisición por TIFF")
    parser.add_argument("--catastro", type=ruta_proyecto, default=EDIFICIOS_CATASTRO)
    parser.add_argument("--bbox", type=float, nargs=4)
    parser.add_argument("--pesos", type=ruta_proyecto)
    parser.add_argument("--salida", type=ruta_proyecto)
    parser.add_argument("--servicio-ortofoto", help="URL base del MapServer de la ortofoto para el visor")
    lidar = parser.add_mutually_exclusive_group()
    lidar.add_argument("--lidar", type=ruta_proyecto, help="Ajustes LiDAR asociados al GeoPackage por SHA-256")
    lidar.add_argument("--recalcular-lidar", action="store_true", help="Obtiene y ajusta el LiDAR de 2023")
    parser.add_argument("--preparacion-lidar", nargs=2, type=ruta_proyecto,
                        metavar=("VENTANAS", "RECORTES"), help="Reutiliza nubes locales al recalcular")
    parser.add_argument("--completar-lidar", action="store_true", help="Descarga los recortes que falten")
    parser.add_argument("--densidad-kwp-m2", type=float, default=DENSIDAD_REFERENCIA,
                        help="Densidad STC uniforme o de la superficie sin fecha (0,20 kWp/m²)")
    parser.add_argument("--densidad-historica", action="store_true",
                        help="Aplica las densidades por época a la superficie con evidencia previa")
    parser.add_argument("--area-minima-automatica", type=float, default=0,
                        help="Descarta huellas automáticas aisladas menores que esta superficie horizontal en m²")
    parser.add_argument("--anotaciones-historicas", type=ruta_proyecto,
                        help="Manifiesto georreferenciado de anotaciones LabelMe originales")
    parser.add_argument("--geometria-sin-lidar", choices=("cubiertas", "plana"), default="cubiertas",
                        help="Distribución observada en cubiertas o referencia plana de sensibilidad")
    parser.add_argument("--perdidas-pct", type=float, default=PERDIDAS)
    parser.add_argument("--cache", type=ruta_proyecto, default=ruta_proyecto(CACHE))
    parser.add_argument("--solo-cache", action="store_true")
    parser.add_argument("--anio-meteo", type=int, help="Añade series horarias con meteorología de ese año")
    args = parser.parse_args()
    args.salida = args.salida or carpeta_ejecucion(ruta_proyecto("runs/campanias"), args.anio)
    if args.inventario and (args.bbox or args.metadatos_ortofoto):
        parser.error("--bbox y --metadatos-ortofoto requieren --ortofotos")
    if args.preparacion_lidar and not args.recalcular_lidar:
        parser.error("--preparacion-lidar requiere --recalcular-lidar")
    if args.completar_lidar and not args.preparacion_lidar:
        parser.error("--completar-lidar requiere --preparacion-lidar")
    if args.recalcular_lidar and args.anio != 2023:
        parser.error("El catálogo automático de LiDAR corresponde a 2023")
    if args.ortofotos and not args.metadatos_ortofoto:
        parser.error("--ortofotos requiere --metadatos-ortofoto")
    if args.densidad_historica and not args.anotaciones_historicas:
        parser.error("--densidad-historica requiere --anotaciones-historicas")
    if args.ortofotos and not args.salida.resolve().is_relative_to((RAIZ / "runs").resolve()):
        parser.error("La inferencia necesita una salida bajo runs/")
    densidad = args.densidad_kwp_m2
    if args.ortofotos:
        args.pesos = args.pesos or pesos_unet_activos()
    args.salida.mkdir(parents=True, exist_ok=False)
    archivo = args.inventario or inferir(args)
    if args.salida.resolve() == archivo.parent.resolve():
        parser.error("Usa una salida independiente de la carpeta que contiene la inferencia")
    detecciones, municipios, cobertura, registro = leer_inventario(archivo, args.anio)
    recortes = gpd.read_file(archivo, layer=CAPA_REVISION) if "revision_manual" in registro else None
    if recortes is not None and "area_en_edificios_m2" not in detecciones:
        catastro = ruta_proyecto(registro.get("catastro", EDIFICIOS_CATASTRO))
        if registro.get("catastro_sha256") and huella_archivo(catastro) != registro["catastro_sha256"]:
            raise ValueError("El catastro difiere del usado en el inventario")
        print("Calculando el área de las huellas sobre edificios…", flush=True)
        edificios = gpd.read_file(catastro, layer="edificios", columns=[], bbox=tuple(detecciones.total_bounds))
        detecciones["area_en_edificios_m2"] = area_en_edificios(detecciones, edificios)
    referencias, tecnologia = (None, None) if args.anotaciones_historicas is None else referencias_previas(
        args.anotaciones_historicas, args.anio, detecciones.crs,
    )
    lidar = recalcular_lidar(args, archivo) if args.recalcular_lidar else args.lidar
    originales = detecciones
    detecciones, filtro = filtrar_huellas(originales, args.area_minima_automatica)
    if detecciones.empty:
        raise ValueError("El filtro de superficie descartó todas las detecciones")
    if args.area_minima_automatica:
        print(f"Filtro de superficie: {filtro['componentes_descartados']} huellas descartadas", flush=True)
    tabla, procedencia_lidar = preparar_energia(
        detecciones, municipios, archivo, lidar, args.anio, densidad, args.perdidas_pct, args.geometria_sin_lidar,
        referencias=referencias, densidad_historica=args.densidad_historica,
        detecciones_originales=originales if args.area_minima_automatica else None,
    )
    tabla, mensual, clima = estimar(tabla, args.cache, args.solo_cache)
    saldo, resumen = publicar(
        tabla, mensual, municipios, detecciones, cobertura, registro, args.salida,
        archivo, lidar, procedencia_lidar, densidad, args.perdidas_pct, clima, tecnologia=tecnologia,
        servicio_ortofoto=args.servicio_ortofoto,
        filtro_area=filtro if args.area_minima_automatica else None,
    )
    meteorologia = None
    if args.anio_meteo is not None:
        energia_horaria = series(tabla, args.salida / "horarias" / str(args.anio_meteo),
                              args.cache, args.anio_meteo, args.solo_cache,
                              detalle_entrada=args.salida / "energia_paneles.csv")
        meteorologia = {"anio": args.anio_meteo, "produccion_kwh": energia_horaria}
    procedencia = json.loads((args.salida / "procedencia.json").read_text(encoding="utf-8"))
    cartografia = municipios[["codigo", "geometry"]].merge(resumen, on="codigo", how="outer", validate="one_to_one")
    indicadores = tabla.groupby("id_deteccion")[magnitudes_salida(tabla)].sum()
    publicar_geopackage(args.salida / "inventario.gpkg", cobertura, detecciones, indicadores, cartografia, recortes)
    if not args.sin_panel:
        huellas = detecciones.join(indicadores, on="id_deteccion", validate="one_to_one")
        crear_panel(args.salida, saldo, resumen, mensual, municipios, huellas, procedencia, meteorologia,
                    cobertura=cobertura, recortes=recortes)
    print(json.dumps(saldo, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
