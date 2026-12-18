# Guía del flujo regional

## Geografía y geometrías

Ejecuta los ejemplos desde la raíz con el entorno del proyecto instalado. Usa `$python = ".\.venv\Scripts\python.exe"` en PowerShell para los comandos de esta guía. Si quieres consultar los resultados ya calculados, empieza por las descargas del README. [Instalación y reproducción](../README.md#reproducir-la-publicación)

```powershell
.\.venv\Scripts\python.exe -m paneles_solares.geografia.municipios
.\.venv\Scripts\python.exe -m paneles_solares.geografia.catastro
.\.venv\Scripts\python.exe -m paneles_solares.geografia.regenerar
```

La superficie regional usa la unión de todos los componentes, incluidos los exteriores a los edificios de referencia. El cálculo reparte las piezas que cruzan municipios en EPSG:25830 y conserva las porciones fuera del marco municipal. Si varias detecciones se solapan, contabiliza cada zona una vez y reparte su superficie entre ellas antes de calcular la energía. Consulta la capa de cobertura para distinguir terreno procesado sin detecciones de terreno sin imagen utilizable.

## Rejilla espacial de la inferencia

Las ventanas contienen aproximadamente 76,8 m por lado. El lado en píxeles se obtiene de la afín del TIFF. Se admite una rejilla norte-arriba, de píxel cuadrado y en EPSG:25830. La U-Net recibe imágenes de 512 × 512 y el flujo devuelve las probabilidades a la rejilla nativa antes del umbral. LabelMe usa la misma lectura RGB y dibuja en los píxeles nativos. Revisar una ortofoto de 16 bits requiere declarar su escala. Las campañas publicadas de 2014, 2017 y 2020 conservan sus anotaciones manuales.

## Salidas por campaña

| Archivo | Contenido |
|---|---|
| `inventario.gpkg` | Huellas con su origen, recortes revisados, cobertura efectiva y municipios con indicadores. |
| `resumen_regional.json` | Ámbito, cobertura efectiva, componentes y totales regionales. |
| `resumen_municipal.csv` | Área, potencia y energía por municipio. El recuento regional es de IDs únicos. Un ID en varios municipios puede figurar una vez en cada uno. |
| `energia_paneles.csv` | Área, primera aparición, densidad nominal, potencia y energía por huella, municipio y geometría aplicada. |
| `produccion_mensual.csv` | Energía mensual climatológica, en kWh. |
| `lidar_publicado.csv` | Estado e inclinación y azimut aceptados, por huella vigente. |
| `procedencia.json` | Origen de los datos y configuración de estimación. |
| `horarias/AAAA/` | Si se solicita, series UTC, agregados y procedencia del año meteorológico indicado. |
| `panel_indicadores.html` | Ortofotos por vuelo, máscaras, registros, resultados municipales y regionales y perfiles horarios. |

## Visor de campañas

El selector de campaña cambia los totales y la ortofoto manteniendo el encuadre. Los vuelos anteriores muestran la superficie anotada en los recortes de cada vuelo. En 2023 se muestra toda la zona procesada. El azul identifica las huellas manuales, el ámbar las huellas de U-Net y el gris los recortes con ausencia confirmada. El borde violeta muestra edificios o parcelas relacionados por intersección. Las tablas `detecciones_edificios.csv` y `detecciones_parcelas.csv` se conservan junto al GeoPackage revisado.

El HTML compartible incorpora totales, geometrías, series agregadas y las fichas. «Sin fondo» permite consultarlos sin conexión. Los recortes se solicitan al servicio cartográfico oficial en la misma extensión de la ventana anotada y muestran su ortofoto de publicación. El ejemplo del PDF se reproduce desde los PNG anotados y el GeoTIFF fuente directamente.

«Explorar registros» admite búsqueda por identificador o municipio y descarga la selección en CSV. En los años históricos, el filtro común muestra las ventanas revisadas en los tres vuelos. En 2023, el filtro de uso consulta los edificios que intersectan la huella y la ficha le asigna municipio por un punto de la geometría. Los totales del inventario reparten el área de las huellas que cruzan un límite.

En «Comparar observaciones en los mismos recortes» se muestran las transiciones entre estados anotados para un par de campañas. Los recuentos se refieren a ventanas con revisión en ambos años. Sirven para localizar recortes y examinar las imágenes de los dos vuelos. [Análisis y límites de interpretación](analisis_resultados.pdf)

Para regenerar el HTML, ejecuta `python -m paneles_solares.visualizacion.panel_indicadores RUTA_CAMPAÑA`. Con `--compartir docs/panel_indicadores.html` puedes actualizar la copia del repositorio. El perfil de un día medio usa el año meteorológico de la serie seleccionada y permite escoger el mes.

## Lectura de las estimaciones

PVGIS proporciona la producción de un sistema de 1 kWp por emplazamiento, inclinación y orientación. Se multiplica esa producción por la potencia estimada de los módulos, aplicando las pérdidas una sola vez. La simulación mantiene fijo el parque visible en la ortofoto durante el periodo meteorológico elegido.

Con `--densidad-historica`, el cálculo principal pondera la densidad por la primera evidencia de paneles en cada porción y aplica 200 Wp/m² al resto. Los campos `potencia_kwp_uniforme` y `produccion_kwh_uniforme` conservan la comparación con 200 Wp/m² en toda la superficie. La densidad nominal aplicada a cada fila queda en `densidad_nominal_kwp_m2`. La procedencia indica la media regional y la densidad de la superficie sin fecha.

`origen_geometria` identifica el plano LiDAR aceptado, la distribución de cubiertas o la referencia plana. `proporcion_geometria` es la fracción del área de la pieza municipal asignada a cada perfil. Para reconstruir los totales por huella, suma las magnitudes de sus filas. La procedencia conserva los perfiles y el criterio de aplicación.

Con `--anotaciones-historicas`, el programa abre los JSON LabelMe originales y comprueba su SHA-256 y georreferencia. Las columnas `fraccion_visible_<año>` asignan porciones disjuntas al primer positivo observado. Las marcas de ausencia describen el emplazamiento revisado en una ventana. La superficie sin evidencia positiva queda sin fecha inferida. El cálculo conserva cobertura previa, potencia nominal, equivalente DC tras degradación y producción estimada. Las series alternativas están en `horarias/AAAA/`, bajo `persistencia_baja`, `persistencia_alta` y `renovacion_alta`.

## LiDAR

El resumen debe corresponder al GeoPackage de inferencia por SHA-256 y año. El LiDAR PNOA de tercera cobertura se adquirió entre septiembre y diciembre de 2023. El ajuste necesita apoyo plano interior y exterior. Para recalcularlo, usa `--recalcular-lidar`. Con ventanas y LAZ existentes, usa además `--preparacion-lidar CARPETA_VENTANAS CARPETA_RECORTES`. El archivo `lidar_publicado.csv` registra por huella el motivo de aceptación o rechazo, la inclinación y el azimut. [Memoria técnica](memoria_tecnica.pdf)

Para revisar ortofoto, nube de puntos y planos de la muestra de diagnóstico que conserva el proyecto, ejecuta `.\.venv\Scripts\python.exe -m paneles_solares.lidar.visor_resultados` y abre `http://127.0.0.1:8052/`. El visor de diagnóstico usa `casos.csv` y los `resumen.json` individuales del lote elegido. La tabla regional vigente, en cambio, se consulta en `lidar_publicado.csv` y está asociada por identificador a la inferencia regional.

## Figuras y PDF

Si cambias el texto, puedes compilar directamente con las figuras y el archivo de cifras del repositorio. Usa dos pasadas de pdfLaTeX para resolver el índice y las referencias.

```powershell
Push-Location docs
try {
    foreach ($nombre in @('historial_proyecto', 'memoria_tecnica', 'analisis_resultados')) {
        foreach ($pasada in 1..2) {
            pdflatex -interaction=nonstopmode -halt-on-error "$nombre.tex"
            if ($LASTEXITCODE -ne 0) { throw "Error al compilar $nombre" }
        }
    }
} finally {
    Pop-Location
}
```

Puedes regenerar las figuras y `docs/resultados_2023.tex` con los datos publicados ejecutando el generador desde la raíz.

```powershell
.\.venv\Scripts\python.exe docs/generar_figuras.py --solo-figuras
```

Comillas usa los PNG de LabelMe y el GeoTIFF PNOA de `data/pnoa/`. Los dos ejemplos de la revisión de 2023 usan los PNG confirmados del pool y los GeoPackage de v0.1.0, de la nueva predicción automática y del inventario final. Piélagos reutiliza cuatro series PVGIS de `runs/cache_pvgis/`. Para preparar los CSV del verificador, usa `--campania CARPETA --solo-tablas`. Sin un modo explícito, el generador actualiza figuras, cifras LaTeX y CSV. [Archivos necesarios](artefactos.md)

## Etiquetado y validación

Prioriza discrepancias conocidas, instalaciones omitidas con evidencia independiente y detecciones de geometría dudosa. Puedes preparar una cola de 100 imágenes y recorrerla en varias sesiones. Prepara tandas pequeñas de descartes del visor para confirmar si contienen falsos positivos recuperables. Una presencia anotada en el visor se refiere a un emplazamiento y orienta la búsqueda en la tesela completa.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$lote = "data/labeling/lotes/2023/revision-100"
& $python -m paneles_solares.etiquetado.preetiquetar --visor data/datasets/seguimiento/seguimiento.sqlite --salida $lote --limite 100 --max-candidatas 160
& $python -m paneles_solares.etiquetado.abrir_revision $lote
~~~

Ejecuta solo `abrir_revision` para continuar una cola existente. LabelMe abre la primera imagen pendiente con el resto del lote disponible. El perfil reduce el tamaño de los puntos y guarda automáticamente las ediciones y las marcas. Pulsa **D** para avanzar, **A** para retroceder y **T** para alternar entre la ortofoto y los contornos.

Si Windows devuelve el error 3 al sustituir un JSON, el lanzador conserva la edición en un registro local antes de guardarla. Al reabrir el lote con el mismo comando recupera los guardados interrumpidos.

Revisa toda la imagen y marca `revisada` antes de pasar a la siguiente. Conserva los polígonos correctos. Para un retoque, pulsa **Ctrl+J** y arrastra el vértice. Si el contorno entero está mal, selecciónalo, pulsa **Supr** y dibuja uno nuevo con **Ctrl+N** y la clase `panel_solar`. Haz doble clic para cerrar el nuevo polígono. Si eliminas el último falso positivo, marca `revisada` con la imagen vacía. Si el recorte es dudoso o inutilizable, activa también `dudosa` o `descartar`.

Las propuestas simplifican los contornos conservando al menos un 95 % de IoU con los polígonos de la máscara antes de simplificar. Cuando termines una tanda, cierra LabelMe e incorpora las revisadas con `python -m paneles_solares.etiquetado.incorporar_labeling --lote RUTA_LOTE`.

El exportador del visor reutiliza los PNG de `seguimiento/images/AAAA/` y las observaciones de `seguimiento.sqlite`. Evita solapes con recortes del pool, el manifiesto manual y las colas del mismo vuelo, aunque tengan otro identificador. También protege las reservas de validación y test entre campañas. Se necesitan los TIFF de referencia para ubicar los recortes antiguos. Si están en otra ruta, usa `--ortofotos-reservas`. Con `--visor ... --contar` puedes consultar las candidatas con PNG disponible antes de crear otro lote. El recuento se reduce si esas candidatas se solapan entre sí.

Usa `--solo-descartes --cupo-descartes 5` para una ronda específica. Para datos nuevos usa `--indice` con `--detecciones` o una `--seleccion` CSV de columnas `tile_id,evidencia`. En el CSV, los valores `discrepancia`, `presencia` y `descarte` permiten incluir zonas donde U-Net no marcó polígonos. `--max-candidatas` acota el trabajo de inferencia del lote.

La incorporación conserva las propuestas sin confirmar en el lote. Las confirmadas entran al pool con sus metadatos. Un negativo confirmado que elimina una propuesta puede aportar un falso positivo difícil. Un negativo sin propuesta se registra como `no_usar`. Las particiones actuales se conservan. Tras revisar los ejemplos incorporados, `datos.decidir_dataset` asigna el uso de los válidos pendientes y `datos.sincronizar` materializa las versiones para U-Net y YOLO. Los lotes dirigidos sirven para entrenamiento y la evaluación sigue usando las divisiones existentes.

## Entrenamiento, evaluación y promoción

El entrenamiento local guarda `best.pt` bajo `runs/entrenamiento/unet_resnet34/<ejecución>/` y registra el dataset, los pesos iniciales y las métricas en `entrenamiento.json`. Usa una salida de evaluación propia para conservar el CSV de referencia. Revisa Dice, precisión, exhaustividad y sesgo de superficie antes de activar el candidato.

~~~powershell
& $python -m paneles_solares.modelos.evaluar_unet --pesos runs/entrenamiento/unet_resnet34/MI_EJECUCION/best.pt --salida runs/evaluacion/MI_EJECUCION
& $python -m paneles_solares.modelos.promover_unet runs/entrenamiento/unet_resnet34/MI_EJECUCION/best.pt
~~~

La promoción verifica que los pesos encajan en ResNet34, guarda una copia por SHA-256 y cambia el puntero local `weights/unet_activo.json`. Para volver al original, promueve explícitamente `weights/unet_resnet34.pt`. Puedes fijar `--pesos` en la inferencia o en el preetiquetado para comparar modelos.

## Recalcular Cantabria 2023 con revisión manual

Para repetir el flujo completo, elige carpetas nuevas. La primera pasada lee las 957.468 teselas del índice de 2023. Si se interrumpe, repite el mismo comando para recuperar el avance de la última hoja guardada.

~~~powershell
$prediccion = 'runs/indicadores/2023/repeticion'
$corregida = 'runs/indicadores/2023/repeticion-corregida'
& $python -u -X utf8 -m paneles_solares.modelos.indicadores_unet --anio 2023 --indice data/manifests/teselas.csv --pesos runs/entrenamiento/unet_resnet34/kaggle-2026-12-12/best.pt --salida $prediccion
~~~

La fusión toma las anotaciones LabelMe válidas y confirmadas en el pool de 2023. En los solapes aplica primero las tandas nuevas. Dentro del mismo grupo asigna prioridad a los recortes positivos y usa el identificador de recorte para resolver el resto. Su GeoPackage conserva la cobertura de inferencia, la capa de recortes aplicados y el campo `origen_deteccion` de cada huella.

~~~powershell
& $python -u -X utf8 -m paneles_solares.datos.corregir_inventario --inventario "$prediccion/detecciones.gpkg" --salida $corregida
~~~

El publicador reutiliza ventanas LiDAR completas y descarga el contexto faltante. Ajusta los planos sobre las huellas corregidas y genera los cálculos, las series y el visor. PVGIS utiliza la caché disponible y consulta el servicio para las referencias nuevas.

~~~powershell
& $python -u -X utf8 -m paneles_solares.campania --anio 2023 --inventario "$corregida/detecciones.gpkg" --recalcular-lidar --preparacion-lidar data/lidar/preparacion data/lidar/recortes_parciales --completar-lidar --anotaciones-historicas data/datasets/seguimiento/labelme/manifest.csv --densidad-historica --area-minima-automatica 0.5 --anio-meteo 2023 --salida runs/campanias/2023/repeticion
~~~

La edición final reutiliza los ajustes que ya se calcularon sobre el GeoPackage corregido. El parámetro `--area-minima-automatica 0.5` descarta huellas automáticas aisladas menores de 0,5 m² y conserva las manuales y los fragmentos en contacto. Los puntos meteorológicos se mantienen para poder comparar las ediciones. Para repetir sus cálculos con los paquetes de entradas y caché descomprimidos, usa una salida nueva.

~~~powershell
& $python -m paneles_solares.campania --anio 2023 --inventario runs/indicadores/2023/kaggle-2026-12-12-corregido/detecciones.gpkg --lidar runs/campanias/2023/kaggle-2026-12-12-corregido/lidar/ajustes.csv --anotaciones-historicas data/datasets/seguimiento/labelme/manifest.csv --densidad-historica --area-minima-automatica 0.5 --anio-meteo 2023 --solo-cache --salida runs/campanias/2023/v0.3.1-reproducida
& $python docs/generar_figuras.py --campania runs/campanias/2023/v0.3.1-reproducida --solo-tablas
& $python docs/verificar_publicacion.py --campania runs/campanias/2023/v0.3.1-reproducida
~~~

Genera las figuras, verifica la campaña y compila los PDFs en su propia carpeta. Las fuentes y figuras de partida se copian para tener también las ilustraciones de referencia que el generador no recalcula.

~~~powershell
$campania = 'runs/campanias/2023/v0.3.1'
$documentos = Join-Path $campania 'documentos'
New-Item -ItemType Directory -Force $documentos | Out-Null
Copy-Item -Path 'docs/historial_proyecto.tex','docs/memoria_tecnica.tex','docs/analisis_resultados.tex' -Destination $documentos -ErrorAction Stop
Copy-Item -Path 'docs/figuras','docs/lidar' -Destination $documentos -Recurse -Force -ErrorAction Stop
.\.venv\Scripts\python.exe -X utf8 docs/generar_figuras.py --campania $campania --salida-docs $documentos
if ($LASTEXITCODE -ne 0) { throw 'Error al generar figuras y tablas' }
.\.venv\Scripts\python.exe -X utf8 docs/verificar_publicacion.py --campania $campania
if ($LASTEXITCODE -ne 0) { throw 'Error al verificar la campaña' }
Push-Location $documentos
try {
    foreach ($nombre in @('historial_proyecto', 'memoria_tecnica', 'analisis_resultados')) {
        foreach ($pasada in 1..2) {
            pdflatex -interaction=nonstopmode -halt-on-error "$nombre.tex"
            if ($LASTEXITCODE -ne 0) { throw "Error al compilar $nombre" }
        }
    }
} finally {
    Pop-Location
}
~~~

## Reproducir entregas anteriores

Para verificar la [entrega v0.1.0](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.1.0), descarga los tres archivos en la raíz y ejecuta estos comandos.

~~~powershell
& $python -m zipfile -e cantabria-v0.1.0-entradas-2023.zip .
& $python -m zipfile -e cantabria-v0.1.0-resultados-2023.zip .
Copy-Item cantabria-v0.1.0-inventario-2023.gpkg runs/campanias/2023_publicada/inventario.gpkg
& $python docs/verificar_publicacion.py --campania runs/campanias/2023_publicada
~~~

Para recalcular esa entrega, extrae también su caché. Los ajustes y las anotaciones históricas ya están en el ZIP de entradas.

~~~powershell
& $python -m zipfile -e cantabria-v0.1.0-cache-pvgis-2023.zip .
$salida = 'runs/campanias/2023/reproducida-v0.1.0'
& $python -m paneles_solares.campania --anio 2023 --inventario runs/indicadores/unet_actual/detecciones.gpkg --lidar runs/campanias/lidar_regional_2023/ajustes.csv --anotaciones-historicas data/datasets/seguimiento/labelme/manifest.csv --anio-meteo 2023 --solo-cache --salida $salida
& $python docs/generar_figuras.py --campania $salida --solo-tablas
& $python docs/verificar_publicacion.py --campania $salida
~~~

La [entrega v0.3.0](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.3.0) incluye el inventario previo al filtro de superficie. Para reproducirla usa el comando de v0.3.1 omitiendo `--area-minima-automatica` y elige una salida independiente.

La [entrega v0.2.0](https://github.com/AbrahamGajano/deteccion-paneles-solares-cantabria/releases/tag/v0.2.0) usa las huellas revisadas con la potencia uniforme. Puedes verificarla con `--campania runs/campanias/2023/kaggle-2026-12-12-final`. Para reproducir los cálculos usa el comando de la campaña revisada con una carpeta nueva y una densidad uniforme de 200 Wp/m² (omite `--densidad-historica` y `--area-minima-automatica`).

## Preparar el próximo vuelo

Coloca los TIFF de cada campaña en una carpeta propia y pásala con `--ortofotos`. El manifiesto de adquisición debe declarar `anio` y un objeto `hojas` con una entrada por nombre de TIFF. Cada hoja lleva `desde` y `hasta` en formato ISO, tomados de sus metadatos definitivos. Para una hoja RGB de 8 bits usa `divisor_rgb: 1`. Usa `257` para RGB de 16 bits con rango completo confirmado. Si el producto final tiene otra codificación, comprueba su escala antes de ampliar el lector.

El publicador crea una ejecución en `runs/campanias/<año>/`. `--bbox` permite probar una extensión reducida en EPSG:25830. La inferencia directa guarda en `runs/indicadores/<año>/` y la regional se puede reanudar indicando la misma salida incompleta y las mismas entradas. La generación del índice puede ejecutarse por separado con `geografia.teselas`. Las ejecuciones finalizadas requieren una carpeta nueva.

Si se interrumpe el publicador durante la inferencia, ejecuta `modelos.indicadores_unet` con el mismo índice `teselas.csv`, campaña, TIFF, metadatos, cartografía, pesos y la subcarpeta `detecciones` de esa salida. Después, publica con `--inventario` en una carpeta nueva. Si dispones de cartografía de referencia actualizada, usa `--catastro` con un GeoPackage compatible. La ficha y el visor identifican el año de esa cartografía.

~~~powershell
& $python -m paneles_solares.campania --anio 2026 --ortofotos data/pnoa/2026 --metadatos-ortofoto data/pnoa/metadatos-2026.json
~~~

Este comando queda preparado para cuando se disponga del producto. El fondo oficial del panel se activa con `--servicio-ortofoto` y la URL base confirmada del MapServer. El catálogo automático LiDAR corresponde al vuelo de 2023. En una campaña nueva se pueden aportar ajustes fechados y ligados a su propio inventario, o aplicar la referencia plana en ausencia de planos aceptados. La meteorología es una entrada independiente y se selecciona entre los años disponibles de PVGIS. La sensibilidad tecnológica usa la referencia de mercado más reciente documentada hasta el año de la campaña. La ficha de procedencia indica qué año se adoptó.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
