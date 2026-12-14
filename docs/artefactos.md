# Artefactos de la publicación de 2023

## Campaña revisada de 2023

El inventario vigente está en `runs/campanias/2023/kaggle-2026-12-12-final/`. Su GeoPackage contiene las detecciones, la cobertura procesada, los recortes revisados y los indicadores municipales. En `detecciones`, el campo `origen_deteccion` identifica si la huella procede de LabelMe o de U-Net. [Visor compartible](panel_indicadores.html)

Los paquetes están disponibles en GitHub. Se extraen en la raíz del repositorio. Si quieres comprobar que un ZIP se descargó entero, puedes comparar su huella digital con la de `SHA256SUMS.txt`. [Descargas de v0.2.0](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.2.0)

| Paquete | Contenido |
| --- | --- |
| `cantabria-2023-corregida-resultados.zip` | Inventario en GeoPackage, visor, 15 gráficas, CSV, series horarias y procedencia. |
| `cantabria-2023-corregida-entradas.zip` | Predicciones automáticas, inventario con revisión manual, anotaciones originales aplicadas, pesos y evaluación, ajustes LiDAR y anotaciones históricas. |
| `cantabria-2023-corregida-cache-pvgis.zip` | 4.138 respuestas mensuales y horarias para reproducir los cálculos de la campaña. |

El ajuste LiDAR del ZIP se vincula por SHA-256 al GeoPackage revisado. Para regenerar los cálculos de cubierta con ese GeoPackage, conserva también `data/geografia/catastro/edificios_cantabria.gpkg`. Para reproducir la inferencia desde cero se necesitan las ortofotos y el índice locales. [Comandos de la campaña revisada](guia.md#recalcular-cantabria-2023-con-revisión-manual)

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
| `runs/indicadores/unet_actual/detecciones.gpkg` y `ejecucion.json` | Segmentación sobre las ortofotos de 2023. La ficha identifica los pesos, el índice, el contexto cartográfico y el código. La pasada original procesó 957.468 teselas en unas 16,4 horas. Para una nueva inferencia prepara ortofotos, índice y cartografía, y usa `modelos.indicadores_unet`. |
| `data/geografia/municipios_cantabria.gpkg` | Límites municipales y cobertura territorial preparados con `geografia.municipios`. La release incluye la copia utilizada. |
| `data/geografia/catastro/edificios_cantabria.gpkg` | Edificios CBT23/LULC23 y parcelas catastrales. Se prepara con `geografia.catastro`. El panel recalculado muestra estas capas si se dispone del GeoPackage y de las relaciones de la inferencia. |
| `runs/campanias/lidar_regional_2023/ajustes.csv` y `ajustes.procedencia.json` | Planos estimados a partir de LiDAR PNOA de 2023. La ficha está ligada al SHA-256 del inventario de inferencia. Se regeneran con `campania --recalcular-lidar` o usando `--preparacion-lidar` con los recortes locales. |
| `data/datasets/seguimiento/labelme/manifest.csv` y sus JSON | Georreferencia y anotaciones manuales de 2014, 2017 y 2020. Cada original se valida contra su SHA-256. Los PNG se conservan localmente para la inspección y las figuras de ortofotos. |
| `data/datasets/seguimiento/seguimiento.sqlite` y `images/AAAA/` | Base del antiguo visor y PNG de trabajo extraídos de los servicios cartográficos. Sirven para generar colas de LabelMe. Se conservan localmente. |
| `data/pool`, `data/datasets/unet` y `data/datasets/yolo` | Colección revisada y particiones de aprendizaje. Los módulos de etiquetado y sincronización materializan las divisiones desde el pool original. El CSV publicado enumera la división existente de cada PNG. |
| `data/pnoa/` | Ortofotos fuente del IGN/CNIG y del Gobierno de Cantabria. Se usan al inferir, georreferenciar las reservas del dataset antiguo y regenerar el recorte de Comillas. |
| `runs/cache_pvgis/` | Respuestas del JRC. El ZIP de caché incluye las referencias mensuales y horarias del inventario. El gráfico de Piélagos del análisis usa además cuatro consultas horarias que se conservan en la caché local. |

## Qué hace falta para cada tarea

- **Verificar la publicación original.** Usa el GeoPackage final y extrae los ZIP de entradas y resultados en el repositorio. [Comandos de verificación](../README.md#reproducir-la-publicación)
- **Recalcular las salidas.** Añade la caché de PVGIS. La opción `--solo-tablas` de `generar_figuras.py` completa los CSV de densidad, inclinación, orientación y sensibilidad para la publicación recalculada. [Comandos de recálculo](../README.md#reproducir-la-publicación)
- **Compilar los PDF.** Los LaTeX, las figuras y las cifras generadas que ya están en el repositorio bastan para compilar. Regenerar las figuras desde sus entradas también requiere los PNG históricos, la ortofoto del recorte de Comillas y la caché de Piélagos. [Compilación y figuras](guia.md#figuras-y-pdf)

`python docs/preparar_release.py --salida outputs/publicacion` empaqueta el GeoPackage, las entradas, los resultados, la caché y los modelos desde una copia local que disponga de ellos. El ZIP de documentación de la entrega original fue un artefacto aparte. El archivo `particiones_unet_locales.csv` describe la copia del conjunto de datos disponible al empaquetar. Para asociar un entrenamiento nuevo a sus entradas, consulta las huellas de las particiones en su ficha.
