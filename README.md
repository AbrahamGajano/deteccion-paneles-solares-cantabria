# Fotovoltaica visible en Cantabria

El proyecto reúne observaciones de paneles solares en los vuelos de **2014, 2017, 2020 y 2023**. Para 2023 hay un inventario regional que combina la segmentación U-Net con **12.198 recortes revisados a mano**. De esas huellas se estiman la superficie de módulos, la potencia DC y la producción potencial.

## Abrir el panel de indicadores

Descarga el [panel de indicadores](docs/panel_indicadores.html) con **Download raw file** en GitHub y abre el HTML en el navegador. El archivo se puede compartir y abrir sin la carpeta del proyecto. Cada campaña muestra su total y cobertura. Cambia de vuelo manteniendo el encuadre, alterna capas o busca **Comillas** en una campaña histórica para comparar el mismo recorte por año.

Las ortofotos, las vistas de los recortes y el callejero se sirven en línea. Los indicadores, las máscaras, los gráficos y la descarga de la selección en CSV funcionan desde el propio HTML. En 2023, el azul identifica las huellas manuales y el ámbar señala las automáticas. [GeoPackage y paquetes de la campaña revisada](docs/artefactos.md#campaña-revisada-de-2023)

| Campaña | Superficie horizontal | Población observada |
| --- | ---: | --- |
| 2014 | 1,40 ha | 402 recortes manuales |
| 2017 | 1,52 ha | 440 recortes manuales |
| 2020 | 3,14 ha | 644 recortes manuales |
| 2023 | 26,00 ha | Zona procesada completa con U-Net y revisión manual |

La cobertura de los recortes manuales cambia entre vuelos. Estos totales históricos describen lo anotado y no permiten calcular el crecimiento regional. La potencia, la energía y las series horarias corresponden a las detecciones de 2023.

## Resultados regionales de 2023

| Magnitud | Referencia |
| --- | ---: |
| Cobertura procesada | 5.326,69 km² |
| Huellas del inventario | 13.429 |
| Superficie horizontal detectada | 259.972,17 m² |
| Superficie estimada de módulos | 266.691,88 m² |
| Potencia nominal DC a 200 Wp/m² | 53,34 MWp |
| Producción climatológica SARAH3, 2005–2023 | 55,03 GWh/año |
| Producción con meteorología de 2023 | 55,55 GWh |

En los recortes confirmados se aplican los polígonos manuales, también cuando se confirmó que no había paneles. En el resto del territorio se conservan las predicciones. Se aceptaron 5.410 ajustes LiDAR para estimar la inclinación. Las cifras de potencia y energía describen el parque visible bajo los supuestos de cálculo. [Análisis de resultados](docs/analisis_resultados.pdf)

## Reproducir la publicación

Instala el proyecto desde la raíz con Python 3.10 o posterior. El procedimiento se ha comprobado con Python 3.13 en Windows.

~~~powershell
py -3 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e .
& $python -m unittest discover -s tests
~~~

Para verificar la campaña revisada, descarga sus ZIP de resultados y entradas y extráelos en la raíz del proyecto. [Descargas de v0.2.0](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.2.0) · [Contenido de los paquetes](docs/artefactos.md#campaña-revisada-de-2023)

~~~powershell
& $python docs/verificar_publicacion.py --campania runs/campanias/2023/kaggle-2026-12-12-final --panel-compartido docs/panel_indicadores.html
~~~

### Entrega original v0.1.0

Para verificar la entrega original, descarga `cantabria-v0.1.0-entradas-2023.zip`, `cantabria-v0.1.0-resultados-2023.zip` y `cantabria-v0.1.0-inventario-2023.gpkg` en la raíz. Los ZIP contienen las rutas de destino. [Release y sumas SHA-256](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.1.0)

~~~powershell
& $python -m zipfile -e cantabria-v0.1.0-entradas-2023.zip .
& $python -m zipfile -e cantabria-v0.1.0-resultados-2023.zip .
Copy-Item cantabria-v0.1.0-inventario-2023.gpkg runs/campanias/2023_publicada/inventario.gpkg
& $python docs/verificar_publicacion.py
~~~

Para reproducir el inventario y los cálculos de v0.1.0, descarga también su caché de PVGIS. La inferencia, el ajuste LiDAR y los JSON históricos de esa entrega están en el ZIP de entradas. La salida requiere una carpeta nueva.

~~~powershell
& $python -m zipfile -e cantabria-v0.1.0-cache-pvgis-2023.zip .
$salida = "runs/campanias/2023/reproducida"
& $python -m paneles_solares.campania --anio 2023 --inventario runs/indicadores/unet_actual/detecciones.gpkg --lidar runs/campanias/lidar_regional_2023/ajustes.csv --anotaciones-historicas data/datasets/seguimiento/labelme/manifest.csv --anio-meteo 2023 --solo-cache --salida $salida
& $python docs/generar_figuras.py --campania $salida --solo-tablas
& $python docs/verificar_publicacion.py --campania $salida
~~~

Abre el panel en `runs/campanias/2023/reproducida/panel_indicadores.html`. La cartografía de edificios y parcelas es opcional para el panel recalculado. Consulta la [guía de artefactos, trazabilidad y regeneración](docs/artefactos.md) y la [guía de campañas y LabelMe](docs/guia.md).

## Documentación

- [Historial del proyecto y de las prácticas](docs/historial_proyecto.pdf)
- [Memoria técnica, científica y matemática](docs/memoria_tecnica.pdf)
- [Resultados y aplicaciones](docs/analisis_resultados.pdf)
- [Fuentes LaTeX](docs/README.md)
- [Estado de las mejoras del repositorio](docs/mejoras_pendientes.md)

Ortofotografía © IGN/CNIG y Gobierno de Cantabria. Simulación solar con PVGIS del Joint Research Centre.
