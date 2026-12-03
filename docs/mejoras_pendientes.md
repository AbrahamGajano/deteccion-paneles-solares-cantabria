# Mejoras del repositorio

## Implementado

- Los entrenamientos locales guardan candidatos y fichas por ejecución. La prueba sobre el test existente y la promoción explícita permiten elegir el modelo activo. Los pesos originales se conservan en su ruta histórica.
- El publicador y la inferencia crean directorios por campaña y ejecución. El índice nuevo incluye el año en los identificadores. El GeoPackage, las series y el HTML publicados de 2023 se conservan.
- LabelMe abre los PNG con los polígonos de U-Net y exige confirmar la revisión antes de incorporar las anotaciones. La selección prioriza evidencia independiente y discrepancias. Excluye zonas reservadas y permite una tanda pequeña de descartes del visor.
- El piloto local de 2023 contiene 15 propuestas con evidencia de presencia y 5 de la cola de descartes en `data/labeling/lotes/2023/`. Están disponibles para revisión.
- La cola local `revision-100` reúne 100 propuestas adicionales de 2023 con contornos simplificados. El perfil de LabelMe guarda los cambios automáticamente y `etiquetado.abrir_revision` reanuda en la primera imagen pendiente.
- El lector compartido aplica el mismo RGB de 8 bits o la conversión declarada de 16 bits en la inferencia y en el preetiquetado. La U-Net recibe imágenes de 512 × 512 y el flujo conserva las coordenadas nativas.
- El publicador acepta años nuevos. El visor obtiene el año de la publicación y usa un servicio cartográfico configurable. Los escenarios energéticos registran el año de referencia tecnológica empleado.
- El README describe la verificación y el recálculo de la publicación de 2023. El generador de tablas puede producir los CSV del verificador sin ortofotos ni figuras. La release distribuye el GeoPackage y los archivos reutilizables con sus huellas.

## Pendiente

- Comprobar la resolución nativa, el rango RGB, las fechas de adquisición y el servicio cartográfico cuando se publique la ortofoto de 2026. La preparación se ha realizado con datos sintéticos y entradas existentes.
- Completar la revisión manual de los lotes y localizar las listas exactas de las 2.174 teselas pendientes y las 59 revisiones descartadas citadas en el diagnóstico. La consulta disponible para 2023 devuelve 2.416 ventanas con presencia y 242 de descarte antes de aplicar las reservas y el pool. Los descartes agrupan varios estados del visor.
- Completar el vínculo entre los pesos históricos y el dataset concreto usado al entrenar cada versión cuando se recuperen esos metadatos. Los nuevos entrenamientos y evaluaciones guardan la huella de las divisiones que consumen.

[Guía de campañas y LabelMe](guia.md) · [Artefactos y reproducibilidad](artefactos.md)
