# Artefactos de la publicación de 2023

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

Descarga solo los archivos que correspondan a tu objetivo. Los ZIP reproducen la estructura del repositorio. La release conserva la documentación original. [Artefactos en GitHub](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.1.0)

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
| `runs/cache_pvgis/` | Respuestas del JRC. El archivo publicado contiene las referencias mensuales y horarias usadas para el inventario. Algunas figuras de la memoria usan además cuatro consultas horarias de Piélagos y sus propias entradas locales. |

El verificador se ejecuta con el inventario final, el ZIP de resultados y el ZIP de entradas. `docs/generar_figuras.py --campania CARPETA --solo-tablas` produce los CSV de densidad, inclinación, orientación y sensibilidad desde una publicación recalculada. Generar los PDF y todas sus figuras requiere las ortofotos y cachés adicionales. [Guía del flujo regional](guia.md)

El empaquetado puede repetirse con `python docs/preparar_release.py --salida outputs/publicacion` desde una copia que disponga de los resultados originales, la caché y los modelos. El archivo `particiones_unet_locales.csv` describe el dataset conservado al empaquetar. Los pesos históricos preceden a la ficha de entrenamiento actual y el listado de particiones documenta la copia disponible. Las nuevas ejecuciones incluyen huellas de sus entradas.
