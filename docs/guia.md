# Guía del flujo regional

## Geografía y geometrías

```powershell
.\.venv\Scripts\python.exe -m paneles_solares.geografia.municipios
.\.venv\Scripts\python.exe -m paneles_solares.geografia.catastro
.\.venv\Scripts\python.exe -m paneles_solares.geografia.regenerar
```

La cartografía de edificaciones describe el contexto. La superficie regional usa la unión de todos los componentes, incluidos los exteriores a las huellas edificadas. Si una pieza cruza un municipio, el cálculo reparte su área en EPSG:25830. Si varias detecciones solapan la misma zona, la contabiliza una vez y asigna porciones iguales antes de calcular la energía. Se conservan las áreas fuera del límite municipal, si las hay. Consulte la capa de cobertura efectiva para distinguir una zona observada sin detecciones de una zona sin imagen utilizable.

## Rejilla espacial de la inferencia

Las ventanas contienen aproximadamente 76,8 m por lado. El lado en píxeles se obtiene de la afín del TIFF. Se admite una rejilla norte-arriba, de píxel cuadrado y en EPSG:25830. La U-Net recibe imágenes de 512 × 512 y el flujo devuelve las probabilidades a la rejilla nativa antes del umbral. LabelMe usa la misma lectura RGB y dibuja en los píxeles nativos. Revisar una ortofoto de 16 bits requiere declarar su escala. Las campañas publicadas de 2014, 2017 y 2020 conservan sus anotaciones manuales.

## Salidas por campaña

| Archivo | Contenido |
|---|---|
| `inventario.gpkg` | Detecciones completas de U-Net, cobertura efectiva y municipios con indicadores. |
| `resumen_regional.json` | Ámbito, cobertura efectiva, componentes y totales regionales. |
| `resumen_municipal.csv` | Área, potencia y energía por municipio. El recuento regional es de IDs únicos. Un ID en varios municipios puede figurar una vez en cada uno. |
| `energia_paneles.csv` | Detalle por huella, municipio y perfil de geometría. Cada fila de una cubierta imputada contiene parte del área, potencia y energía. |
| `produccion_mensual.csv` | Energía mensual climatológica, en kWh. |
| `lidar_publicado.csv` | Estado e inclinación y azimut aceptados, por huella vigente. |
| `procedencia.json` | Origen de los datos y configuración de estimación. |
| `horarias/AAAA/` | Si se solicita, series UTC, agregados y procedencia del año meteorológico indicado. |
| `panel_indicadores.html` | Ortofotos por vuelo, máscaras, registros, resultados municipales y regionales y perfiles horarios. |

## Visor de campañas

El selector de campaña cambia los totales y la ortofoto manteniendo el encuadre. Las campañas manuales muestran el total de sus recortes por unión geométrica. 2023 muestra el total de la zona procesada. Las capas azules son anotaciones manuales, los recortes con ausencia son grises y las máscaras de U-Net de 2023 son ámbar. Los límites violeta se refieren a edificios CBT23/LULC23 y al parcelario de 2023 vinculados por intersección. Para trazabilidad, las tablas `detecciones_edificios.csv` y `detecciones_parcelas.csv` están junto a la inferencia original.

El HTML compartible incorpora totales, geometrías, series agregadas y las fichas. «Sin fondo» permite consultarlos sin conexión. Los recortes se solicitan al servicio cartográfico oficial en la misma extensión de la ventana anotada y muestran su ortofoto de publicación. El ejemplo del PDF se reproduce desde los PNG anotados y el GeoTIFF fuente directamente.

«Explorar registros» admite búsqueda por identificador o municipio y descarga la selección completa en CSV. En los años históricos, el filtro común se limita a ventanas revisadas en los tres vuelos. En 2023, los filtros de uso se refieren a los edificios que intersectan cada huella y la asignación de la ficha al municipio usa un punto de la geometría. Las estadísticas oficiales del proyecto conservan el reparto geométrico por área, incluso cuando una máscara cruza el límite municipal.

En «Comparar observaciones en los mismos recortes» se muestran las transiciones entre estados anotados para un par de campañas. Los recuentos se refieren a ventanas con revisión en ambos años. Sirven para localizar recortes y examinar las imágenes de los dos vuelos. [Análisis y límites de interpretación](analisis_resultados.pdf)

El README describe cómo recalcular la publicación en una carpeta nueva. Para regenerar el HTML de esa copia, usa `python -m paneles_solares.visualizacion.panel_indicadores runs/campanias/2023/reproducida`. El perfil de un día medio usa el año meteorológico de la serie seleccionada y permite escoger el mes.

PVGIS usa una referencia municipal ponderada por área, silicio cristalino, horizonte del terreno, montaje ventilado y un sistema de 1 kWp. La potencia DC estimada multiplica el área de módulos por la densidad del escenario. PVGIS aplica las pérdidas una vez. La producción se refiere a un parque fijo operando todo el periodo meteorológico de la estimación. Las fechas de adquisición de la ortofoto determinan la población observada y se gestionan de forma independiente al año meteorológico.

`origen_geometria` identifica el plano LiDAR aceptado, la distribución de cubiertas o la referencia plana. `proporcion_geometria` es la fracción del área de la pieza municipal asignada a cada perfil. Para reconstruir los totales por huella, sume las magnitudes de sus filas. La procedencia conserva los perfiles y el criterio de aplicación.

Con --anotaciones-historicas, el programa abre los JSON LabelMe originales y comprueba su SHA-256 y georreferencia. Las columnas fraccion_visible_<año> asignan porciones disjuntas al primer positivo observado. Las marcas de ausencia describen el emplazamiento revisado en una ventana. La superficie sin evidencia positiva queda sin fecha inferida. El cálculo conserva cobertura previa, potencia nominal, equivalente DC tras degradación y producción estimada. Las series adicionales están en horarias/AAAA, bajo persistencia_baja, persistencia_alta y renovacion_alta.

## LiDAR

El resumen debe corresponder al GeoPackage de inferencia por SHA-256 y año. El LiDAR PNOA de tercera cobertura se adquirió entre septiembre y diciembre de 2023. El ajuste necesita apoyo plano interior y exterior. Para recomputarlo, usa --recalcular-lidar. Con ventanas y LAZ existentes, usa además --preparacion-lidar CARPETA_VENTANAS CARPETA_RECORTES. El archivo lidar_publicado.csv registra por huella el motivo de aceptación o rechazo, inclinación y azimut. [Memoria técnica](memoria_tecnica.pdf)

Para revisar ortofoto, nube de puntos y planos de la muestra de diagnóstico que conserva el proyecto, ejecuta `.\.venv\Scripts\python.exe -m paneles_solares.lidar.visor_resultados` y abre `http://127.0.0.1:8052/`. El visor de diagnóstico usa `casos.csv` y los `resumen.json` individuales del lote elegido. La tabla regional vigente, en cambio, se consulta en `lidar_publicado.csv` y está asociada por identificador a la inferencia regional.

## Entradas y PDF

Para inferir use `--ortofotos <carpeta>` y `--metadatos-ortofoto <manifiesto>` en lugar de `--inventario`. La opción `--bbox` recorta una prueba. [README y comando de publicación de 2023](../README.md).

```powershell
.\.venv\Scripts\python.exe docs/generar_figuras.py
Push-Location docs
foreach ($nombre in @('historial_proyecto', 'memoria_tecnica', 'analisis_resultados')) {
    pdflatex -interaction=nonstopmode -halt-on-error "$nombre.tex"
    if ($LASTEXITCODE -ne 0) { throw "Error al compilar $nombre" }
    pdflatex -interaction=nonstopmode -halt-on-error "$nombre.tex"
    if ($LASTEXITCODE -ne 0) { throw "Error al compilar $nombre" }
}
Pop-Location
```

El generador escribe la sensibilidad y las tablas numéricas `densidad_municipal_2023.csv`, `resumen_inclinacion_2023.csv` y `resumen_orientacion_lidar_2023.csv` dentro de la publicación. El ejemplo de Comillas abre los PNG de LabelMe y el GeoTIFF PNOA de `data/pnoa/`. Piélagos reutiliza cuatro series PVGIS de `runs/cache_pvgis/` a 1 kWp con la misma meteorología. El contraste eléctrico usa `datos/ree_fotovoltaica_cantabria.csv`. [Análisis y localización de datos](analisis_resultados.pdf) · [Método y fuentes](memoria_tecnica.pdf)

## Etiquetado y validación

Prioriza discrepancias conocidas, instalaciones omitidas con evidencia independiente y detecciones de geometría dudosa. Puedes preparar una cola de 100 imágenes y recorrerla en varias sesiones. Prepara tandas pequeñas de descartes del visor para confirmar si contienen falsos positivos recuperables. Una presencia anotada en el visor se refiere a un emplazamiento y orienta la búsqueda en la tesela completa.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$lote = "data/labeling/lotes/2023/revision-100"
& $python -m paneles_solares.etiquetado.preetiquetar --visor data/datasets/seguimiento/seguimiento.sqlite --salida $lote --limite 100 --max-candidatas 160
& $python -m paneles_solares.etiquetado.abrir_revision $lote
~~~

Ejecuta solo `abrir_revision` para continuar una cola existente. LabelMe abre la primera imagen pendiente con el resto del lote disponible. El perfil reduce el tamaño de los puntos y guarda automáticamente las ediciones y las marcas. Pulsa **D** para avanzar, **A** para retroceder y **T** para alternar entre la ortofoto y los contornos.

Revisa toda la imagen y marca `revisada` antes de pasar a la siguiente. Conserva los polígonos correctos. Para un retoque, pulsa **Ctrl+J** y arrastra el vértice. Si el contorno entero está mal, selecciónalo, pulsa **Supr** y dibuja uno nuevo con **Ctrl+N** y la clase `panel_solar`. Haz doble clic para cerrar el nuevo polígono. Si eliminas el último falso positivo, marca `revisada` con la imagen vacía. Si el recorte es dudoso o inutilizable, activa también `dudosa` o `descartar`.

Las propuestas simplifican los contornos conservando al menos un 95 % de IoU con los polígonos de la máscara antes de simplificar. Cuando termines una tanda, cierra LabelMe e incorpora las revisadas con `python -m paneles_solares.etiquetado.incorporar_labeling --lote RUTA_LOTE`.

El exportador del visor reutiliza los PNG de `seguimiento/images/AAAA/` y las observaciones de `seguimiento.sqlite`. Evita solapes con recortes del pool, el manifiesto manual y las colas del mismo vuelo, aunque tengan otro identificador. También protege las reservas de validación y test entre campañas. Se necesitan los TIFF de referencia para ubicar los recortes antiguos. Si están en otra ruta, usa `--ortofotos-reservas`. Con `--visor ... --contar` puedes consultar las candidatas con PNG disponible antes de crear otro lote. El recuento se reduce si esas candidatas se solapan entre sí.

Usa `--solo-descartes --cupo-descartes 5` para una ronda específica. Para datos nuevos usa `--indice` con `--detecciones` o una `--seleccion` CSV de columnas `tile_id,evidencia`. En el CSV, los valores `discrepancia`, `presencia` y `descarte` permiten incluir zonas donde U-Net no marcó polígonos. `--max-candidatas` acota el trabajo de inferencia del lote.

La incorporación conserva las propuestas sin confirmar en el lote. Las confirmadas entran al pool con sus metadatos. Un negativo confirmado que elimina una propuesta puede aportar un falso positivo difícil. Un negativo sin propuesta se registra como `no_usar`. Las particiones actuales se conservan. Tras revisar los ejemplos incorporados, `datos.decidir_dataset` asigna el uso de los válidos pendientes y `datos.sincronizar` materializa las versiones para U-Net y YOLO. Los lotes dirigidos sirven para entrenamiento y la evaluación sigue usando las divisiones existentes.

## Entrenamiento, evaluación y promoción

El entrenamiento local guarda `best.pt` bajo `runs/entrenamiento/unet_resnet34/<ejecución>/` y registra el dataset, los pesos iniciales y las métricas en `entrenamiento.json`. Usa `--salida` para elegir un directorio nuevo. Evalúa y activa explícitamente el candidato elegido.

~~~powershell
& $python -m paneles_solares.modelos.evaluar_unet --pesos runs/entrenamiento/unet_resnet34/MI_EJECUCION/best.pt
& $python -m paneles_solares.modelos.promover_unet runs/entrenamiento/unet_resnet34/MI_EJECUCION/best.pt
~~~

La promoción verifica que los pesos encajan en ResNet34, guarda una copia por SHA-256 y cambia el puntero local `weights/unet_activo.json`. Para volver al original, promueve explícitamente `weights/unet_resnet34.pt`. Puedes fijar `--pesos` en la inferencia o en el preetiquetado para comparar modelos.

## Preparar el próximo vuelo

Coloca los TIFF de cada campaña en una carpeta propia. El manifiesto de adquisición debe declarar `anio` y un objeto `hojas` con una entrada por nombre de TIFF. Cada hoja lleva `desde` y `hasta` en formato ISO, tomados de sus metadatos definitivos. Para una hoja RGB de 8 bits usa `divisor_rgb: 1`. Usa `257` para RGB de 16 bits con rango completo confirmado. Si el producto final tiene otra codificación, comprueba su escala antes de ampliar el lector.

El publicador crea una ejecución en `runs/campanias/<año>/`. `--bbox` permite probar una extensión reducida en EPSG:25830. La inferencia directa guarda en `runs/indicadores/<año>/` y la regional se puede reanudar indicando la misma salida incompleta y las mismas entradas. La generación del índice puede ejecutarse por separado con `geografia.teselas`. Las ejecuciones finalizadas requieren una carpeta nueva.

Si se interrumpe el publicador durante la inferencia, ejecuta `modelos.indicadores_unet` con el mismo índice `teselas.csv`, campaña, TIFF, metadatos, cartografía, pesos y la subcarpeta `detecciones` de esa salida. Después, publica con `--inventario` en una carpeta nueva. Si dispones de cartografía de referencia actualizada, usa `--catastro` con un GeoPackage compatible. La ficha y el visor identifican el año de esa cartografía.

~~~powershell
& $python -m paneles_solares.campania --anio 2026 --ortofotos data/pnoa/2026 --metadatos-ortofoto data/pnoa/metadatos-2026.json
~~~

Este comando queda preparado para cuando se disponga del producto. El fondo oficial del panel se activa con `--servicio-ortofoto` y la URL base confirmada del MapServer. El catálogo automático LiDAR corresponde al vuelo de 2023. En una campaña nueva se pueden aportar ajustes fechados y ligados a su propio inventario, o aplicar la referencia plana en ausencia de planos aceptados. La meteorología es una entrada independiente y se selecciona entre los años disponibles de PVGIS. La sensibilidad tecnológica usa la referencia de mercado más reciente documentada hasta el año de la campaña. La ficha de procedencia indica qué año se adoptó.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
