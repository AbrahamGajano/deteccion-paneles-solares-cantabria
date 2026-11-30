# Guía del flujo regional

## Geografía y geometrías

```powershell
.\.venv\Scripts\python.exe -m paneles_solares.geografia.municipios
.\.venv\Scripts\python.exe -m paneles_solares.geografia.catastro
.\.venv\Scripts\python.exe -m paneles_solares.geografia.regenerar
```

La cartografía de edificaciones describe el contexto. La superficie regional usa la unión de todos los componentes, incluidos los exteriores a las huellas edificadas. Si una pieza cruza un municipio, el cálculo reparte su área en EPSG:25830. Si varias detecciones solapan la misma zona, la contabiliza una vez y asigna porciones iguales antes de calcular la energía. Se conservan las áreas fuera del límite municipal, si las hay. Consulte la capa de cobertura efectiva para distinguir una zona observada sin detecciones de una zona sin imagen utilizable.

## Rejilla espacial de la inferencia

Las ventanas contienen aproximadamente 76,8 m por lado. Para rejillas de 20 y 25 cm se remuestrea el RGB al tamaño de entrada de U-Net. Se recupera la cuadrícula nativa de probabilidades antes de aplicar el umbral y se vectorizan los positivos con la afín original. La rejilla de 15 cm utiliza el camino directo. Se aplica U-Net a 2023. Las ventanas anteriores se leen exclusivamente desde las anotaciones LabelMe y su georreferencia.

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

Reconstruye el [HTML compartible](panel_indicadores.html) desde una publicación ya calculada con `.\.venv\Scripts\python.exe -m paneles_solares.visualizacion.panel_indicadores runs/campanias/2023_publicada --compartir docs/panel_indicadores.html`. El perfil de un día medio usa el año meteorológico de la serie seleccionada y permite escoger el mes.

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

Los datos de aprendizaje, pesos y anotaciones permanecen disponibles en sus carpetas. Etiquete polígonos de clase `panel_solar` con LabelMe y conserve un JSON revisado también para negativos. Los módulos `etiquetado.crear_labeling`, `etiquetado.incorporar_labeling`, `datos.decidir_dataset` y `datos.sincronizar` preparan el pool y las versiones para U-Net y YOLO. `modelos.evaluar_unet` realiza las métricas. Los mismos negativos y positivos delimitados de forma independiente sirven para revisar nuevas versiones del modelo. Para estimar el error territorial use un diseño aleatorio estratificado que incluya teselas sin detección y valide el área por campaña.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
