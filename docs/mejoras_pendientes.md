# Estado y líneas de trabajo futuras

## Revisión manual de 2023

La campaña v0.3.1 reúne 12.198 recortes confirmados, incluidos 10.167 con ausencia de paneles. El inventario y las series energéticas están publicados. La potencia principal incorpora la primera aparición de los paneles en los vuelos anteriores. El visor identifica el origen de las huellas. Se descartaron las detecciones automáticas diminutas y aisladas antes de publicar los resultados.

Al cerrar cada lote, registra cuántos recortes se han revisado, cuántos se incorporan al conjunto de datos y cuáles se descartan. Conserva el motivo de los descartes y las anotaciones vacías confirmadas. La documentación de un nuevo inventario deberá identificar la versión de sus huellas y las entradas que se usaron para recalcular sus tablas, figuras y estimaciones.

- Para nuevas tandas, consulta los manifiestos de los lotes. La revisión se ha concentrado en recortes seleccionados y todavía falta una validación independiente sobre una muestra distribuida por el territorio.
- Si se entrena un nuevo candidato, la comparación debe conservar la evaluación de referencia y distinguir las teselas de entrenamiento de las que se reservan para medir el rendimiento final. Las evaluaciones y el entrenamiento actuales guardan la huella de las particiones usadas.
- Queda por documentar la versión exacta del conjunto de entrenamiento del último modelo de Kaggle. Su huella y la versión del test se conservan en la ficha de evaluación.

## Incorporación de otro vuelo

El flujo admite ejecuciones independientes por año, lectura RGB de 8 bits o conversión declarada de 16 bits y un servicio de ortofoto configurable. Para usar la ortofoto de 2026 hay que confirmar su resolución, rango RGB, fechas de adquisición y servicio cartográfico al disponer del producto. Si se aporta LiDAR, sus ajustes deben estar ligados al año y al inventario nuevos.

[Procedimiento de revisión y publicación](guia.md) · [Artefactos y reproducibilidad](artefactos.md)
