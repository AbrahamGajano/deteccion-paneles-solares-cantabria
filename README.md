# Fotovoltaica visible en Cantabria

El proyecto reúne observaciones de paneles solares en los vuelos de **2014, 2017, 2020 y 2023**. Los tres primeros tienen totales de superficie anotada en sus recortes revisados. En 2023, U-Net cubre toda la zona procesada y sus máscaras sirven para estimar superficie de módulos, potencia DC y producción potencial.

## Abrir el panel de indicadores

Descarga el [panel de indicadores](docs/panel_indicadores.html) con **Download raw file** en GitHub y abre el HTML en el navegador. El archivo se puede compartir y abrir sin la carpeta del proyecto. Cada campaña muestra su total y cobertura. Cambia de vuelo manteniendo el encuadre, alterna capas o busca **Comillas** en una campaña histórica para comparar el mismo recorte por año.

Las ortofotos, las vistas de los recortes y el callejero se sirven en línea. Los indicadores, las máscaras, los gráficos y la descarga de la selección en CSV funcionan desde el propio HTML. Para reconstruir la versión compartible desde los resultados ya calculados ejecuta desde la raíz.

~~~powershell
.\.venv\Scripts\python.exe -m paneles_solares.visualizacion.panel_indicadores runs/campanias/2023_publicada --compartir docs/panel_indicadores.html
~~~

Los resultados y las ortofotos grandes se generan o se mantienen localmente. Consulta la [guía de entradas, visor y compilación](docs/guia.md).

| Campaña | Superficie horizontal | Población observada |
| --- | ---: | --- |
| 2014 | 1,40 ha | 402 recortes manuales |
| 2017 | 1,52 ha | 440 recortes manuales |
| 2020 | 3,14 ha | 644 recortes manuales |
| 2023 | 27,28 ha | Zona procesada completa con U-Net |

La cobertura de los recortes manuales cambia entre vuelos. Estos totales históricos describen lo anotado y no permiten calcular el crecimiento regional. La potencia, la energía y las series horarias corresponden a las detecciones de 2023.

## Resultados regionales de 2023

| Magnitud | Referencia |
| --- | ---: |
| Cobertura procesada | 5.326,69 km² |
| Componentes de segmentación | 18.868 |
| Superficie horizontal detectada | 272.849,41 m² |
| Superficie estimada de módulos | 278.663,77 m² |
| Potencia nominal DC a 200 Wp/m² | 55,733 MWp |
| Producción climatológica SARAH3, 2005–2023 | 57,260 GWh/año |
| Producción con meteorología de 2023 | 57,759 GWh |

La publicación usa todas las huellas de inferencia. Los fallos de detección se estudian como parte de la validación del modelo. La geometría estimada combina LiDAR y escenarios de soporte. Las anotaciones anteriores aportan evidencia positiva sobre el 5,63 % de la superficie detectada. Se muestran escenarios de densidad y degradación porque queda abierta la antigüedad de gran parte del parque. Las estadísticas de REE e IDAE sirven de contexto eléctrico. [Análisis de resultados y aplicaciones](docs/analisis_resultados.pdf)

## Reproducir la publicación

Desde la raíz, con Python 3.10 o posterior y los datos locales del proyecto.

- Inferencia de 2023 en runs/indicadores/unet_actual/ con el GeoPackage y su ficha de ejecución.
- Límites y coberturas cartográficas en data/geografia/.
- Ajustes LiDAR vinculados a la inferencia en runs/campanias/lidar_regional_2023/.
- Manifiesto y JSON originales de LabelMe en data/datasets/seguimiento/labelme/.

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m paneles_solares.campania --inventario runs/indicadores/unet_actual/detecciones.gpkg --lidar runs/campanias/lidar_regional_2023/ajustes.csv --anotaciones-historicas data/datasets/seguimiento/labelme/manifest.csv --anio-meteo 2023 --salida runs/campanias/2023_publicada
.\.venv\Scripts\python.exe -m paneles_solares.visualizacion.panel_indicadores runs/campanias/2023_publicada --compartir docs/panel_indicadores.html
.\.venv\Scripts\python.exe docs/verificar_publicacion.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
~~~

El comando abre los JSON históricos de solo lectura. PVGIS utiliza respuestas en caché si están disponibles. Añade `--solo-cache` para utilizar exclusivamente las respuestas locales.

## Documentación

- [Historial del proyecto y de las prácticas](docs/historial_proyecto.pdf)
- [Memoria técnica, científica y matemática](docs/memoria_tecnica.pdf)
- [Resultados y aplicaciones](docs/analisis_resultados.pdf)
- [Fuentes LaTeX](docs/README.md)

Ortofotografía © IGN/CNIG y Gobierno de Cantabria. Simulación solar con PVGIS del Joint Research Centre.
