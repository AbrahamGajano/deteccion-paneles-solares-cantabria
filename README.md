# Fotovoltaica visible en Cantabria

El proyecto reúne observaciones de paneles solares en los vuelos de **2014, 2017, 2020 y 2023**. Para 2023 hay un inventario regional que combina la segmentación U-Net con **12.198 recortes revisados a mano**. De esas huellas se estiman la superficie de módulos, la potencia DC y la producción potencial.

## Consultar los resultados

Descarga el [visor de indicadores](docs/panel_indicadores.html) con **Download raw file** en GitHub y ábrelo en el navegador. Puedes buscar municipios, comparar vuelos, ver las huellas y descargar la selección en CSV. El archivo lleva los resultados dentro y se puede compartir por separado. La ortofoto y el callejero se solicitan por Internet.

- [Descargar datos, resultados y modelo de v0.3.1](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.3.1)
- [Pesos U-Net ResNet34 usados en la campaña de 2023](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/download/v0.3.1/unet-resnet34-cantabria-2023-v0.3.1.pt)
- [Descripción de los archivos y descargas](docs/artefactos.md)

| Campaña | Superficie horizontal | Población observada |
| --- | ---: | --- |
| 2014 | 1,40 ha | 402 recortes manuales |
| 2017 | 1,52 ha | 440 recortes manuales |
| 2020 | 3,14 ha | 644 recortes manuales |
| 2023 | 25,98 ha | Zona procesada completa con U-Net y revisión manual |

La cobertura de los recortes manuales cambia entre vuelos. Estos totales históricos describen lo anotado y no permiten calcular el crecimiento regional. La potencia, la energía y las series horarias corresponden a las detecciones de 2023.

## Resultados regionales de 2023

| Magnitud | Referencia |
| --- | ---: |
| Cobertura procesada | 5.326,69 km² |
| Huellas del inventario | 12.307 |
| Superficie horizontal detectada | 259.809,35 m² |
| Superficie estimada de módulos | 266.527,67 m² |
| Potencia nominal DC con densidades por época | 53,09 MWp |
| Producción climatológica SARAH3, 2005–2023 | 54,77 GWh/año |
| Producción con meteorología de 2023 | 55,28 GWh |

En los recortes revisados se aplican las etiquetas manuales, incluidas las ausencias confirmadas. Fuera se usan las predicciones de U-Net. Se aceptaron 5.410 ajustes LiDAR para estimar la inclinación. La potencia se calcula según la primera aparición de los paneles en los vuelos anteriores, con 200 Wp/m² para la superficie sin fecha conocida. La media ponderada es de 199,18 Wp/m². [Análisis de resultados](docs/analisis_resultados.pdf)

El filtro de superficie descartó 1.122 huellas automáticas aisladas menores de 0,5 m², aproximadamente 163 m² en total. Se respetan las etiquetas manuales y los fragmentos en contacto con huellas conservadas.

## Cómo funciona

Python coordina las fases de geografía, segmentación, revisión manual, LiDAR y cálculo de energía con PVGIS. Cada fase guarda sus resultados para que se puedan reutilizar. El inventario se entrega en GeoPackage y las tablas en CSV. Leaflet y JavaScript muestran esos datos en el visor HTML.

## Reproducir la publicación

Instala el proyecto desde la raíz con Python 3.10 o posterior. El procedimiento se ha comprobado con Python 3.13 en Windows.

~~~powershell
py -3 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e .
& $python -m unittest discover -s tests
~~~

Para verificar la entrega, descarga los ZIP de resultados y entradas de v0.3.1 y extráelos en la raíz.

~~~powershell
& $python docs/verificar_publicacion.py --campania runs/campanias/2023/v0.3.1 --panel-compartido docs/panel_indicadores.html
~~~

La [guía de trabajo](docs/guia.md) recoge los pasos para volver a calcular la campaña o recuperar las entregas anteriores. La [guía de archivos](docs/artefactos.md) indica qué datos necesita cada tarea.

## Documentación

- [Historial del proyecto y de las prácticas](docs/historial_proyecto.pdf)
- [Memoria técnica, científica y matemática](docs/memoria_tecnica.pdf)
- [Resultados y aplicaciones](docs/analisis_resultados.pdf)
- [Fuentes LaTeX](docs/README.md)
- [Estado de las mejoras del repositorio](docs/mejoras_pendientes.md)

Ortofotografía © IGN/CNIG y Gobierno de Cantabria. Simulación solar con PVGIS del Joint Research Centre.
