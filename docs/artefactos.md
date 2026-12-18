# Artefactos de la publicación de 2023

## Campaña revisada de 2023

El inventario vigente está en `runs/campanias/2023/v0.3.1/`. El GeoPackage se puede abrir en QGIS. Contiene las huellas, la cobertura del vuelo, los recortes revisados y los resultados por municipio. El campo `origen_deteccion` identifica las huellas de LabelMe y de U-Net. El filtro de 0,5 m² se aplica a las huellas automáticas aisladas antes de todos los cálculos. [Visor compartible](panel_indicadores.html)

Los paquetes están disponibles en GitHub. Extrae los ZIP en la raíz del repositorio. `SHA256SUMS.txt` permite comprobar que las descargas son idénticas a los archivos publicados. [Descargas de v0.3.1](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.3.1)

| Paquete | Contenido |
| --- | --- |
| `cantabria-v0.3.1-resultados-2023.zip` | GeoPackage, visor, 16 gráficas, CSV, series horarias y procedencia. |
| `cantabria-v0.3.1-entradas-2023.zip` | Predicciones, inventario revisado, anotaciones originales, evaluación y ajustes LiDAR. |
| `cantabria-v0.3.1-cache-pvgis-2023.zip` | Respuestas mensuales y horarias de PVGIS y cuatro consultas para la figura de Piélagos. |
| [U-Net ResNet34 (.pt)](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/download/v0.3.1/unet-resnet34-cantabria-2023-v0.3.1.pt) | Pesos utilizados en la inferencia regional de 2023. |

Las fichas identifican cada entrada por su huella digital. La cartografía `data/geografia/catastro/edificios_cantabria.gpkg` también se necesita para recalcular la geometría de cubierta. Para ejecutar la inferencia, prepara las ortofotos y el índice y pasa la ruta del modelo descargado con `--pesos`. [Comandos de la campaña revisada](guia.md#recalcular-cantabria-2023-con-revisión-manual)

## Entrega v0.3.0

Conserva las huellas anteriores al filtro de superficie, con la misma corrección manual, densidades por época y modelo. [Release v0.3.0](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.3.0)

## Entrega v0.2.0

Contiene el inventario anterior al filtro de superficie con la referencia uniforme de 200 Wp/m². Sus tablas, modelos y paquetes quedan disponibles para comparar ambas estimaciones. [Release v0.2.0](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.2.0)

## Entrega original v0.1.0

| Descarga | Uso | Procedencia |
| --- | --- | --- |
| `cantabria-v0.1.0-documentacion.zip` | Panel portable, análisis y documentación. | Entrega original del proyecto. |
| `cantabria-v0.1.0-inventario-2023.gpkg` | Abrir en QGIS. Contiene las capas `detecciones`, `municipios` y `cobertura_procesada`. | Inventario final con geometría, potencia y producción. |
| `cantabria-v0.1.0-resultados-2023.zip` | CSV, panel, series horarias y fichas de cálculo. | Salidas de la publicación original, incluidas las tablas del verificador. |
| `cantabria-v0.1.0-entradas-2023.zip` | Verificar o regenerar las salidas desde la inferencia. | GeoPackage y ficha de inferencia, relaciones cartográficas, límites municipales, ajustes LiDAR y anotaciones históricas originales con su manifiesto. |
| `cantabria-v0.1.0-cache-pvgis-2023.zip` | Recalcular energía y series sin consultas al servicio. | Respuestas PVGIS SARAH3 consultadas por la publicación para sus perfiles de 1 kWp. |
| `cantabria-v0.1.0-modelos.zip` | Ejecutar la U-Net original o reutilizar comparaciones. | U-Net ResNet34 original, anterior y afinada, más DeepLabV3+ ResNet50. Incluye evaluaciones conservadas, SHA-256 por checkpoint y el inventario de particiones local. |
| `cantabria-v0.1.0-modelos-yolo.zip` | Reutilizar la selección por discrepancias y el flujo YOLO. | YOLO11n y YOLO11s entrenados en Cantabria con sus fichas SHA-256 y CSV conservados. GitHub muestra la huella del ZIP. |
| `cantabria-v0.1.0-SHA256SUMS.txt` | Comprobar la integridad de las descargas de la publicación U-Net. | SHA-256 del inventario y los ZIP de resultados, entradas, modelos U-Net y DeepLab y caché. |

Los ZIP de entradas, resultados, caché y modelos reproducen la estructura del repositorio. La release conserva los PDF de la entrega original. La versión revisada de los documentos se consulta en este directorio. [Artefactos en GitHub](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.1.0) · [Índice de documentación](README.md)

## Entradas locales y regeneración

| Entrada | Procedencia y regeneración |
| --- | --- |
| `runs/indicadores/unet_actual/detecciones.gpkg` y `ejecucion.json` | Predicción de v0.1.0, usada en los ejemplos de comparación. La pasada original procesó 957.468 teselas en unas 16,4 horas. |
| `runs/indicadores/2023/kaggle-2026-12-12/detecciones.gpkg` | Predicción del modelo actual antes de incorporar las etiquetas manuales. |
| `runs/indicadores/2023/kaggle-2026-12-12-corregido/detecciones.gpkg` | Huellas que sirven de entrada a los cálculos de v0.2.0, v0.3.0 y v0.3.1. |
| `data/geografia/municipios_cantabria.gpkg` | Límites municipales y cobertura territorial preparados con `geografia.municipios`. La release incluye la copia utilizada. |
| `data/geografia/catastro/edificios_cantabria.gpkg` | Edificios CBT23/LULC23 y parcelas catastrales. Se prepara con `geografia.catastro`. El panel recalculado muestra estas capas si se dispone del GeoPackage y de las relaciones de la inferencia. |
| `runs/campanias/2023/kaggle-2026-12-12-corregido/lidar/ajustes.csv` y `ajustes.procedencia.json` | Ajustes LiDAR utilizados en ambas estimaciones. Su ficha identifica el GeoPackage revisado. Los ajustes de v0.1.0 se conservan en `runs/campanias/lidar_regional_2023/`. |
| `data/datasets/seguimiento/labelme/manifest.csv` y sus JSON | Georreferencia y anotaciones manuales de 2014, 2017 y 2020. Cada original se valida contra su SHA-256. Los PNG se conservan localmente para la inspección y las figuras de ortofotos. |
| `data/datasets/seguimiento/seguimiento.sqlite` y `images/AAAA/` | Base del antiguo visor y PNG de trabajo extraídos de los servicios cartográficos. Sirven para generar colas de LabelMe. Se conservan localmente. |
| `data/pool`, `data/datasets/unet` y `data/datasets/yolo` | Colección revisada y particiones de aprendizaje. Los módulos de etiquetado y sincronización materializan las divisiones desde el pool original. El CSV publicado enumera la división existente de cada PNG. |
| `data/pnoa/` | Ortofotos fuente del IGN/CNIG y del Gobierno de Cantabria. Se usan al inferir, georreferenciar las reservas del dataset antiguo y regenerar el recorte de Comillas. |
| `runs/cache_pvgis/` | Respuestas del JRC. El ZIP de caché incluye las referencias del inventario y los ejemplos de Piélagos. |

## Qué hace falta para cada tarea

- **Verificar las cifras y geometrías.** Extrae los ZIP de entradas y resultados en el repositorio. [Comandos de verificación](../README.md#reproducir-la-publicación)
- **Recalcular las salidas.** Añade la caché PVGIS y la cartografía de edificios. La opción `--solo-tablas` de `generar_figuras.py` completa los CSV de densidad, inclinación, orientación y sensibilidad. [Comandos de recálculo](guia.md#recalcular-cantabria-2023-con-revisión-manual)
- **Compilar los PDF.** Los LaTeX, las figuras y las cifras generadas que ya están en el repositorio bastan para compilar. Regenerar las figuras desde sus entradas también requiere los PNG históricos, la ortofoto del recorte de Comillas y la caché de Piélagos. [Compilación y figuras](guia.md#figuras-y-pdf)

## Preparar los paquetes

El comando `python docs/preparar_release.py --version v0.3.1 --campania runs/campanias/2023/v0.3.1` verifica las entradas que registra la campaña y empaqueta los resultados, las anotaciones, el modelo y la caché. Los archivos se guardan en `outputs/publicacion/v0.3.1/`.

La opción `--version v0.1.0` prepara el formato de la entrega original. En esa versión, `particiones_unet_locales.csv` describe las particiones locales disponibles al empaquetar. La ficha de evaluación de cada modelo identifica la versión del test.
