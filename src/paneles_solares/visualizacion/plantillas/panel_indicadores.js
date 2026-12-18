const salida = id => document.getElementById(id);
const numero = new Intl.NumberFormat("es-ES", {maximumFractionDigits: 2});
const entero = new Intl.NumberFormat("es-ES", {maximumFractionDigits: 0});
const t = DATOS.total;
const normalizar = s => s.toLowerCase().normalize("NFD").replace(/\p{Diacritic}/gu, "");
const nombresMes = new Intl.DateTimeFormat("es-ES", {month: "long", timeZone: "UTC"});
const nombreMes = mes => nombresMes.format(new Date(Date.UTC(2000, mes - 1, 1)));

function etiqueta(tipo, texto, clase) {
  const nodo = document.createElement(tipo);
  nodo.textContent = texto;
  if (clase) nodo.className = clase;
  return nodo;
}

function fila(tabla, valores) {
  const tr = salida(tabla).insertRow();
  for (const valor of valores) tr.insertCell().textContent = valor;
  return tr;
}
function metrica(etiqueta, valor, destino = "totales") {
  const caja = document.createElement("div");
  caja.className = "metrica";
  const cifra = document.createElement("strong");
  cifra.textContent = valor;
  caja.append(cifra, etiqueta);
  salida(destino).append(caja);
}

salida("campania").textContent = t.anio + " · " +
  (t.alcance === "prueba" ? "Zona de prueba" : "Campaña regional") +
  " · " + numero.format(t.cobertura_procesada_m2 / 1e6) + " km² procesados";
metrica("Superficie horizontal detectada", numero.format(t.area_horizontal_m2 / 1e4) + " ha");
metrica("Área estimada de módulos", numero.format(t.area_modulos_estimada_m2 / 1e4) + " ha");
metrica("Potencia pico estimada", numero.format(t.potencia_kwp / 1e3) + " MWp");
metrica("Producción climática estimada", numero.format(t.produccion_kwh / 1e6) + " GWh/año");
const clima = DATOS.hipotesis.pv.periodo;
const densidadResto = numero.format(1000 * DATOS.hipotesis.densidad_kwp_por_m2_modulo);
const densidadTexto = DATOS.hipotesis.densidad_historica
  ? "Densidad nominal media de " + numero.format(1000 * DATOS.hipotesis.densidad_media_kwp_por_m2_modulo) +
    " Wp/m² según la época observada y " + densidadResto + " Wp/m² para la superficie sin fecha."
  : "Densidad STC de " + densidadResto + " Wp/m² de módulo.";
const fraccion = area => numero.format(t.area_horizontal_m2 ? 100 * area / t.area_horizontal_m2 : 0) + " %";
salida("hipotesis").textContent = entero.format(t.componentes) +
  " componentes detectados. Inclinación LiDAR aceptada para " +
  fraccion(t.area_lidar_m2) + " del área. Distribución de cubiertas para " +
  fraccion(t.area_distribucion_m2) + " y referencia plana para " +
  fraccion(t.area_referencia_plana_m2) + ". " + densidadTexto + " Pérdidas del " +
  numero.format(DATOS.hipotesis.perdidas_pct) + " %. " +
  (clima ? "Clima PVGIS " + clima.join("–") + "." : "") +
  (t.filtro_area ? " Se descartaron " + entero.format(t.filtro_area.componentes_descartados) +
    " huellas automáticas aisladas menores de " + numero.format(t.filtro_area.area_minima_automatica_m2) +
    " m², respetando las etiquetas manuales y los fragmentos en contacto." : "");
function mensual(municipio) {
  const serie = municipio ? DATOS.mensual_municipal[municipio.codigo] || {} : DATOS.mensual;
  const caja = salida("meses");
  caja.replaceChildren();
  salida("titulo-mensual").textContent = "Climatología mensual · Huellas de " + t.anio + " · " +
    (municipio ? municipio.municipio : "Región");
  const maximo = Math.max(1, ...Object.values(serie));
  for (let mes = 1; mes <= 12; mes++) {
    const energia = serie[mes] || 0;
    const nombre = new Intl.DateTimeFormat("es-ES", {month: "short", timeZone: "UTC"})
      .format(new Date(Date.UTC(2000, mes - 1, 1)));
    const fila = document.createElement("div");
    fila.className = "fila-mes";
    const etiqueta = document.createElement("span");
    etiqueta.textContent = nombre;
    const barra = document.createElement("span");
    barra.className = "barra-mes";
    barra.style.width = (100 * energia / maximo) + "%";
    barra.setAttribute("aria-hidden", "true");
    const pista = document.createElement("span");
    pista.className = "pista";
    pista.append(barra);
    const cifra = document.createElement("span");
    cifra.textContent = numero.format(energia / 1000) + " MWh";
    fila.append(etiqueta, pista, cifra);
    caja.append(fila);
  }
  dibujarPerfil(municipio);
}

function dibujarPerfil(municipio) {
  const territorio = municipio?.municipio || "Región";
  const perfiles = DATOS.perfil_horario[municipio?.codigo || "regional"];
  salida("perfil-horario").hidden = !perfiles;
  if (!perfiles) return;
  const mes = Number(salida("mes-horario").value || 7);
  const datos = perfiles[mes];
  if (!datos) return;
  salida("titulo-horas").textContent = "Día medio · Meteorología de " + DATOS.meteorologia.anio + " · " + territorio;
  const mayor = Math.max(0, ...Object.values(perfiles).flat());
  const [factor, unidad] = mayor >= 1000 ? [1000, "MW"] : [1, "kW"];
  const paso = mayor > 0 ? Math.pow(10, Math.floor(Math.log10(mayor / 4))) : 1;
  const techo = 4 * Math.ceil(mayor / (4 * paso) || 1) * paso;
  const x = h => 66 + h * 24;
  const y = k => 164 - (k / techo) * 132;
  const ns = "http://www.w3.org/2000/svg";
  const dibujar = (tipo, aspectos, texto) => {
    const nodo = document.createElementNS(ns, tipo);
    for (const [clave, valor] of Object.entries(aspectos)) nodo.setAttribute(clave, valor);
    if (texto) nodo.textContent = texto;
    return nodo;
  };
  const svg = dibujar("svg", {viewBox: "0 0 654 202", role: "img", class: "perfil-svg",
    "aria-label": "Potencia media por hora UTC en " + nombreMes(mes) + " · " + territorio});
  for (let i = 0; i <= 4; i++) {
    const potencia = i * techo / 4;
    svg.append(dibujar("path", {d: `M66 ${y(potencia)} H618`, class: "rejilla-horas"}),
        dibujar("text", {x: 58, y: y(potencia) + 4, "text-anchor": "end"}, numero.format(potencia / factor)));
  }
  for (const hora of [0, 4, 8, 12, 16, 20, 23]) {
    svg.append(dibujar("text", {x: x(hora), y: 184, "text-anchor": "middle"}, String(hora).padStart(2, "0")));
  }
  svg.append(dibujar("text", {x: 58, y: 17, "text-anchor": "end"}, unidad),
      dibujar("text", {x: 650, y: 184, "text-anchor": "end"}, "UTC"),
      dibujar("polyline", {points: datos.map((p, h) => `${x(h)},${y(p)}`).join(" "), class: "perfil-linea"}));
  datos.forEach((p, h) => {
    const punto = dibujar("circle", {cx: x(h), cy: y(p), r: 3, class: "perfil-punto"});
    punto.append(dibujar("title", {}, `${h}:00 UTC · ${numero.format(p / factor)} ${unidad}`));
    svg.append(punto);
  });
  const detalle = document.createElement("details");
  detalle.append(etiqueta("summary", "Valores horarios"));
  const lista = etiqueta("ul", "", "valores-horas");
  datos.forEach((p, h) => lista.append(etiqueta("li", `${h}:00 · ${numero.format(p / factor)} ${unidad}`)));
  detalle.append(lista);
  salida("grafico-horas").replaceChildren(svg, detalle);
}
mensual(null);
if (DATOS.hipotesis.tecnologia) {
  salida("tecnologia").hidden = false;
  salida("evidencia-previa").value = t.area_horizontal_m2 ? 100 * t.area_evidencia_previa_m2 / t.area_horizontal_m2 : 0;
  salida("fraccion-previa").textContent = fraccion(t.area_evidencia_previa_m2);
  salida("resultado-tecnologico").textContent =
    "Las anotaciones manuales acreditan presencia en el emplazamiento. La fecha de los módulos actuales " +
    "depende de su persistencia o sustitución. La densidad de mercado más reciente utilizada corresponde a " +
    DATOS.hipotesis.anio_densidad_tecnologica + ".";
  for (const [clave, etiqueta] of Object.entries({
    persistencia_baja: "Tecnología de 2010 y 0,9 % de degradación anual",
    persistencia_alta: "Persistencia y tecnología más reciente compatible",
    renovacion_alta: "Renovación integral hipotética"
  })) {
    fila("escenarios-tecnologicos", [etiqueta, numero.format(t["nominal_kwp_" + clave] / 1000),
      numero.format(t["efectiva_kw_" + clave] / 1000), numero.format(t["produccion_kwh_" + clave] / 1e6)]);
  }
}
if (DATOS.meteorologia !== null) {
  salida("horarias").textContent = "Total regional de las huellas de " + t.anio + " con meteorología de " +
    DATOS.meteorologia.anio + ": " +
    numero.format(DATOS.meteorologia.produccion_kwh / 1e6) + " GWh.";
}
function tablaMunicipios() {
  salida("municipios").replaceChildren();
  const filtro = normalizar(salida("filtro").value);
  const clave = salida("indicador").value;
  for (const m of DATOS.tablas.filter(m => normalizar(m.municipio).includes(filtro)).sort((a, b) => (b[clave] ?? -1) - (a[clave] ?? -1))) {
    const tr = fila("municipios", [m.municipio, entero.format(m.componentes), numero.format(m.area_horizontal_m2 / 1e4),
      m.cobertura_km2 == null ? "—" : numero.format(m.cobertura_km2),
      m.densidad_m2_km2 == null ? "—" : numero.format(m.densidad_m2_km2),
      numero.format(m.potencia_kwp / 1e3), numero.format(m.produccion_kwh / 1e6)]);
    const boton = document.createElement("button");
    boton.className = "enlace-municipio";
    boton.type = "button";
    boton.textContent = m.municipio;
    boton.addEventListener("click", () => seleccionarMunicipio(m.codigo));
    tr.cells[0].replaceChildren(boton);
  }
}
const mapa = L.map("mapa", {maxZoom: 22});
const escala = {
  area_horizontal_m2: [1e4, "ha"],
  densidad_m2_km2: [1, "m²/km²"],
  potencia_kwp: [1e3, "MWp"],
  produccion_kwh: [1e6, "GWh/año"],
  componentes: [1, "componentes"]
};
const indicador = () => salida("indicador").value;
const colores = ["#e8eef3", "#bad8ee", "#73b6dc", "#3284b6", "#145678"];
const cortesDensidad = [10, 30, 100, 300, 1000];
const coloresDensidad = ["#eef5f8", "#cfe4ef", "#9cc9db", "#5c9fb9", "#257491", "#123e59"];
const sinCobertura = "#c3c9cd";
const maximoIndicador = () => Math.max(0, ...DATOS.tablas.map(m => m[indicador()]));
function leyenda() {
  const [unidad, simbolo] = escala[indicador()];
  const maximo = maximoIndicador() / unidad;
  const caja = salida("escala");
  caja.replaceChildren();
  const densidad = indicador() === "densidad_m2_km2";
  salida("nota-densidad").hidden = !densidad || campania() !== oficial;
  const rangos = densidad ? ["0–<10", "10–<30", "30–<100", "100–<300", "300–<1000", "≥1000"] :
    colores.slice(0, maximo > 0 ? 5 : 1).map((_, i) => i ? numero.format((i - 1) * maximo / 4) + "–" + numero.format(i * maximo / 4) : "0");
  const muestrasColor = densidad ? [...coloresDensidad, sinCobertura] : colores.slice(0, rangos.length);
  muestrasColor.forEach((color, i) => {
    const item = document.createElement("span");
    const muestra = document.createElement("span");
    muestra.className = "muestra-color";
    muestra.style.background = color;
    item.append(muestra, rangos[i] === undefined ? "Sin cobertura" : rangos[i] + " " + simbolo);
    caja.append(item);
  });
}
const oficial = t.anio;
const vuelosManuales = DATOS.campanias.filter(anio => anio !== oficial);
const campania = () => Number(salida("anio").value);
const municipal = () => salida("municipio").value;
const nombres = new Map(DATOS.tablas.map(m => [m.codigo, m]));
const muestras = Object.entries(DATOS.muestras);
const detecciones = DATOS.detecciones.features;
const porId = new Map(detecciones.map((f, i) => [f.properties.id_deteccion, i]));
const fuentes = {positiva: "Paneles anotados", ausente: "Ausencia anotada",
  modelo: DATOS.recortes_revisados ? "Inventario regional" : "Segmentación U-Net"};
const coloresFuente = {positiva: "#21aaff", ausente: "#c8d4dd", modelo: "#ffb934"};
const fuenteHuella = p => p.origen_deteccion === "manual" ? "LabelMe" : "U-Net";
const colorHuella = p => coloresFuente[p.origen_deteccion === "manual" ? "positiva" : "modelo"];
let ventanasRegionales;
const urlOrtofoto = anio => {
  const servicio = DATOS.ortofotos[anio];
  return servicio ? servicio + "/tile/{z}/{y}/{x}" : "";
};
function urlRecorte(anio, limites) {
  const consulta = new URLSearchParams({bbox: limites.join(","), bboxSR: 25830, imageSR: 25830,
    size: "400,400", format: "jpg", dpi: 96, f: "image"});
  return DATOS.ortofotos[anio] + "/export?" + consulta;
}
const ortofoto = L.tileLayer(urlOrtofoto(oficial), {
  maxNativeZoom: 19, maxZoom: 22, noWrap: true,
  attribution: 'Ortofoto · <a href="https://mapas.cantabria.es/">Gobierno de Cantabria</a> e IGN/CNIG'
});
const calles = L.tileLayer("https://www.ign.es/wmts/ign-base?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=IGNBaseTodo" +
  "&STYLE=default&FORMAT=image/jpeg&TILEMATRIXSET=GoogleMapsCompatible&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}", {
  maxNativeZoom: 20, maxZoom: 22, noWrap: true,
  attribution: '<a href="https://www.ign.es/">© Instituto Geográfico Nacional</a>'
});
let fondoActivo;
let seleccion;
let pagina = 0;
let seleccionFiltrada = [];
const porPagina = 10;

function estilo(f) {
  const maximo = maximoIndicador();
  const valor = maximo ? f.properties[indicador()] / maximo : 0;
  const clase = valor > 0 ? Math.min(4, Math.ceil(valor * 4)) : 0;
  const densidad = f.properties.densidad_m2_km2;
  const fondo = indicador() !== "densidad_m2_km2" ? colores[clase] : densidad == null ? sinCobertura :
    coloresDensidad[cortesDensidad.filter(corte => densidad >= corte).length];
  const sinFondo = salida("fondo").value === "sin-fondo";
  const regional = campania() === oficial;
  return {color: f.properties.codigo === municipal() ? "#fcba3c" : sinFondo ? "#477287" : "#d8ecf3",
    weight: f.properties.codigo === municipal() ? 2 : 1, fillColor: fondo,
    fillOpacity: regional && mapa.getZoom() < 13 ? (sinFondo ? .85 : .62) : 0};
}

const municipios = L.geoJSON(DATOS.municipios, {
  style: estilo,
  onEachFeature: (f, capa) => {
    capa.bindTooltip(() => {
      const [unidad, simbolo] = escala[indicador()];
      const p = f.properties;
      if (campania() !== oficial) return etiqueta("span", p.municipio);
      const valor = p[indicador()] == null ? "Sin cobertura" : numero.format(p[indicador()] / unidad) + " " + simbolo;
      const cobertura = indicador() === "densidad_m2_km2" ? " · " + numero.format(p.cobertura_pct) + " % del municipio procesado" : "";
      return etiqueta("span", p.municipio + " · " + valor + cobertura);
    });
    capa.on("click", () => seleccionarMunicipio(f.properties.codigo));
  }
}).addTo(mapa);
const municipioCapa = new Map(municipios.getLayers().map(c => [c.feature.properties.codigo, c]));
const limitesRegion = municipios.getBounds();

mapa.createPane("contexto").style.zIndex = 430;
mapa.createPane("mascaras").style.zIndex = 440;
mapa.createPane("puntos").style.zIndex = 450;
const puntosMapa = L.layerGroup().addTo(mapa);
const marcosMapa = L.layerGroup().addTo(mapa);
const mascarasMapa = L.layerGroup().addTo(mapa);
const contextoMapa = L.layerGroup().addTo(mapa);

const contexto = Object.fromEntries(Object.entries(DATOS.contexto).map(([nombre, entrada]) => [
  nombre, {relaciones: entrada.relaciones, entidades: new Map(entrada.geojson.features.map(f =>
    [f.properties[nombre === "edificios" ? "id_edificio" : "id_parcela"], f]))}
]));
const usaContexto = Object.keys(contexto).length > 0;
const usoPorDeteccion = new Map();
for (const [id, ids] of Object.entries(contexto.edificios?.relaciones || {})) {
  usoPorDeteccion.set(id, [...new Set(ids.map(c => contexto.edificios.entidades.get(c).properties.uso_del_suelo).filter(Boolean))]);
}

function opcionesTemporales() {
  for (const anio of DATOS.campanias) salida("anio").add(new Option(anio, anio));
  salida("anio").value = oficial;
  salida("enlace-resultados").textContent = `Resultados de ${oficial}`;
  salida("titulo-resultados").textContent = `Resultados regionales de ${oficial}`;
  salida("nombre-contexto").textContent = `Edificio y parcela de ${DATOS.anio_contexto}`;
  for (const [i, desde] of vuelosManuales.entries()) {
    for (const hasta of vuelosManuales.slice(i + 1)) {
      salida("intervalo-manual").add(new Option(`${desde} → ${hasta}`, `${desde},${hasta}`));
    }
  }
  for (const m of [...DATOS.tablas].sort((a, b) => a.municipio.localeCompare(b.municipio, "es"))) {
    salida("municipio").add(new Option(m.municipio, m.codigo));
  }
  for (const uso of [...new Set([...usoPorDeteccion.values()].flat())].sort((a, b) => a.localeCompare(b, "es"))) {
    salida("uso-registro").add(new Option(uso, uso));
  }
}

function actualizarFondo() {
  const tipo = salida("fondo").value;
  const url = urlOrtofoto(campania());
  const nuevo = tipo === "ortofoto" && url ? ortofoto : tipo === "calles" ? calles : null;
  const sinServicio = tipo === "ortofoto" && !url;
  salida("estado-fondo").textContent = sinServicio ? "Esta campaña no tiene un servicio de ortofoto configurado." : "";
  salida("estado-fondo").hidden = !sinServicio;
  if (fondoActivo && fondoActivo !== nuevo) mapa.removeLayer(fondoActivo);
  if (nuevo === ortofoto) ortofoto.setUrl(url);
  if (nuevo && nuevo !== fondoActivo) nuevo.addTo(mapa);
  fondoActivo = nuevo;
}

for (const capa of [ortofoto, calles]) {
  capa.on("tileerror", () => {
    if (fondoActivo === capa && !capa.getContainer()?.querySelector(".leaflet-tile-loaded")) {
      salida("estado-fondo").textContent =
        "El fondo cartográfico no está disponible. Las capas de resultados siguen visibles en la opción Sin fondo.";
      salida("estado-fondo").hidden = false;
    }
  });
  capa.on("tileload", () => { if (fondoActivo === capa) salida("estado-fondo").hidden = true; });
}

function dibujarContexto() {
  contextoMapa.clearLayers();
  if (!salida("ver-contexto").checked || mapa.getZoom() < 16 || !seleccion) return;
  const ids = seleccion.tipo === "modelo" ? [seleccion.id] : idsEnRecorte(seleccion.id);
  for (const [nombre, {relaciones, entidades}] of Object.entries(contexto)) {
    const objetos = [...new Set(ids.flatMap(id => relaciones[id] || []))].map(id => entidades.get(id));
    L.geoJSON(objetos, {pane: "contexto",
      style: {color: "#e492ff", weight: 2, fill: false, dashArray: nombre === "parcelas" ? "6 5" : null},
      onEachFeature: (f, capa) => {
        const p = f.properties;
        capa.bindTooltip(etiqueta("span", p.referencia_catastral || p.id_parcela || p.uso_del_suelo || p.id_edificio));
      }
    }).addTo(contextoMapa);
  }
}

const limitesMuestra = new Map();
for (const a of Object.values(DATOS.historico)) {
  for (const f of a.ventanas.features) {
    if (!limitesMuestra.has(f.properties.id)) limitesMuestra.set(f.properties.id, L.geoJSON(f).getBounds());
  }
}
function idsEnRecorte(id) {
  const limites = limitesMuestra.get(id);
  return DATOS.puntos.flatMap((p, i) => limites.contains(p) ? [detecciones[i].properties.id_deteccion] : []);
}

function punto(coordenadas, color, capa, texto, activar) {
  const marcador = L.circleMarker(coordenadas, {pane: "puntos", radius: 4, color: "#112e40",
    weight: 1.15, fillColor: color, fillOpacity: .95, bubblingMouseEvents: false});
  marcador.bindTooltip(etiqueta("span", texto)).on("click", activar).addTo(capa);
}

function dibujarDetalle() {
  puntosMapa.clearLayers();
  marcosMapa.clearLayers();
  mascarasMapa.clearLayers();
  const zoom = mapa.getZoom();
  const alrededor = mapa.getBounds().pad(.12);
  const verMascaras = salida("ver-mascaras").checked;
  const verPuntos = salida("ver-puntos").checked;
  if (campania() === oficial) {
    if (DATOS.recortes_revisados && zoom >= 15 && salida("ver-ventanas").checked) {
      ventanasRegionales ??= L.geoJSON(DATOS.recortes_revisados, {
        pane: "contexto", renderer: L.canvas({pane: "contexto"}), interactive: false,
        style: f => ({color: coloresFuente[f.properties.estado], weight: 1.4, dashArray: "5 4", fillOpacity: .05})
      });
      ventanasRegionales.addTo(marcosMapa);
    }
    if (zoom >= 12 && (verPuntos || verMascaras)) {
      const formas = [];
      for (const [i, coord] of DATOS.puntos.entries()) {
        if (!alrededor.contains(coord)) continue;
        const f = detecciones[i];
        const p = f.properties;
        if (municipal() && municipal() !== p.codigo) continue;
        if (verMascaras && zoom >= 16) formas.push(f);
        if (verPuntos && (zoom < 16 || !verMascaras)) {
          punto(coord, colorHuella(p), puntosMapa, fuenteHuella(p) + " · " + numero.format(p.area_m2) + " m²",
                () => seleccionar("modelo", p.id_deteccion));
        }
      }
      L.geoJSON(formas, {pane: "mascaras", bubblingMouseEvents: false,
        style: f => ({color: colorHuella(f.properties), weight: 1.6, fillOpacity: .36}),
        onEachFeature: (f, capa) => capa.on("click", () => seleccionar("modelo", f.properties.id_deteccion, false))
      }).addTo(mascarasMapa);
    }
  } else {
    const datos = DATOS.historico[campania()];
    const visible = id => (!municipal() || DATOS.muestras[id].codigo === municipal()) &&
      limitesMuestra.get(id).intersects(alrededor);
    if (datos && verPuntos && (zoom < 16 || !salida("ver-ventanas").checked)) {
      for (const f of datos.ventanas.features) {
        const {id, estado} = f.properties;
        if (visible(id)) punto(DATOS.muestras[id].centro, coloresFuente[estado], puntosMapa, fuentes[estado],
                              () => seleccionar("manual", id));
      }
    }
    if (datos && zoom >= 15 && salida("ver-ventanas").checked) {
      L.geoJSON(datos.ventanas, {filter: f => visible(f.properties.id), pane: "contexto", bubblingMouseEvents: false,
        style: f => ({color: coloresFuente[f.properties.estado], weight: 1.4, dashArray: "5 4", fillOpacity: .05}),
        onEachFeature: (f, capa) => capa.bindTooltip(fuentes[f.properties.estado]).on("click",
          () => seleccionar("manual", f.properties.id, false))
      }).addTo(marcosMapa);
    }
    if (datos && zoom >= 16 && verMascaras) {
      L.geoJSON(datos.mascaras, {filter: f => visible(f.properties.id), pane: "mascaras", bubblingMouseEvents: false,
        style: {color: coloresFuente.positiva, weight: 1.6, fillOpacity: .4},
        onEachFeature: (f, capa) => capa.on("click", () => seleccionar("manual", f.properties.id, false))
      }).addTo(mascarasMapa);
    }
  }
  dibujarContexto();
}

function svgMascara(dato) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${dato.ancho} ${dato.alto}`);
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("mascara-recorte", dato.estado);
  const forma = dato.mascara;
  const poligonos = forma.type === "Polygon" ? [forma.coordinates] :
    forma.type === "MultiPolygon" ? forma.coordinates : [];
  for (const poligono of poligonos) {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", poligono.map(anillo => "M" + anillo.map(par => par.join(",")).join("L") + "Z").join(" "));
    path.setAttribute("fill-rule", "evenodd");
    svg.append(path);
  }
  return svg;
}

function mostrarRecortes(muestra) {
  salida("comparar").hidden = !muestra;
  const recortes = salida("recortes");
  recortes.replaceChildren();
  if (!muestra) return;
  for (const anio of DATOS.campanias) {
    const dato = muestra.anios[anio];
    const caja = etiqueta("article", "", "recorte");
    const boton = etiqueta("button", String(anio), "enlace-municipio");
    boton.type = "button";
    boton.title = `Ver la ortofoto de ${anio} en el mapa`;
    boton.addEventListener("click", () => {
      salida("anio").value = anio;
      salida("fondo").value = "ortofoto";
      actualizar();
      salida("visor").scrollIntoView();
    });
    caja.append(boton);
    const marco = etiqueta("div", "", "foto-recorte");
    const img = document.createElement("img");
    if (DATOS.ortofotos[anio]) {
      img.src = urlRecorte(anio, muestra.limites);
      img.alt = `Ortofoto pública de ${muestra.municipio}, ${anio}`;
      img.addEventListener("error", () => {
        img.replaceWith(etiqueta("p", "Ortofoto en línea no disponible", "ortofoto-no-disponible"));
      });
      marco.append(img);
    } else {
      marco.append(etiqueta("p", "Ortofoto en línea no disponible", "ortofoto-no-disponible"));
    }
    if (dato) marco.append(svgMascara(dato));
    caja.append(marco);
    const estado = !dato ? (anio === oficial ? "Recorte sin cobertura completa de inferencia" : "Sin revisión manual") :
      dato.estado === "modelo" && !dato.area ? "Sin huellas en el recorte" : fuentes[dato.estado];
    caja.append(etiqueta("p", estado + (dato?.area ? " · " + numero.format(dato.area) + " m² en el recorte" : ""), "nota"));
    recortes.append(caja);
  }
}

function mostrarFicha() {
  const ficha = salida("ficha");
  ficha.replaceChildren();
  salida("cerrar-ficha").hidden = !seleccion;
  if (!seleccion) {
    ficha.append(etiqueta("p", "Selecciona un punto, una máscara o un registro. La ficha permite comparar el mismo recorte en varios vuelos."));
    mostrarRecortes(null);
    return;
  }
  if (seleccion.tipo === "manual") {
    const muestra = DATOS.muestras[seleccion.id];
    ficha.append(etiqueta("h4", muestra.municipio), etiqueta("p", seleccion.id, "identificador"));
    const lista = document.createElement("ul");
    for (const anio of DATOS.campanias) {
      const dato = muestra.anios[anio];
      const texto = !dato ? "Sin revisión registrada" :
        anio === oficial && !dato.area ? "Sin huellas en el recorte" : fuentes[dato.estado];
      lista.append(etiqueta("li", anio + " · " + texto));
    }
    ficha.append(lista, etiqueta("p", "Un positivo acredita presencia en el vuelo. Una ausencia anotada se refiere al recorte revisado.", "nota"));
    const salto = etiqueta("a", "Comparar imágenes y máscaras");
    salto.href = "#comparar";
    ficha.append(salto);
    mostrarRecortes(muestra);
    return;
  }
  const i = porId.get(seleccion.id);
  const p = detecciones[i].properties;
  ficha.append(etiqueta("h4", nombres.get(p.codigo)?.municipio || "Cantabria"),
    etiqueta("p", p.id_deteccion, "identificador"),
    etiqueta("p", numero.format(p.area_m2) + " m² · " + fuenteHuella(p)));
  if (p.potencia_kwp != null) {
    ficha.append(etiqueta("p", numero.format(p.potencia_kwp) + " kWp de referencia · " +
      numero.format(p.produccion_kwh) + " kWh/año de climatología."));
  }
  if (p.area_evidencia_previa_m2 != null) {
    ficha.append(etiqueta("p", numero.format(p.area_evidencia_previa_m2) + " m² con evidencia positiva anterior.", "nota"));
  }
  const usos = usoPorDeteccion.get(p.id_deteccion) || [];
  if (usaContexto) {
    const ids = contexto.parcelas?.relaciones[p.id_deteccion] || [];
    const referencias = [...new Set(ids.map(id => contexto.parcelas.entidades.get(id).properties.referencia_catastral || id))];
    ficha.append(etiqueta("p", usos.join(" · ") || "Sin uso cartográfico asociado", "nota"));
    if (referencias.length) ficha.append(etiqueta("p", "Parcela: " + referencias.join(", "), "identificador"));
  }
  const recorte = [...limitesMuestra].find(([, caja]) => caja.contains(DATOS.puntos[i]));
  if (recorte) {
    const boton = etiqueta("button", "Abrir comparación histórica");
    boton.type = "button";
    boton.addEventListener("click", () => seleccionar("manual", recorte[0], false));
    ficha.append(boton);
  }
  mostrarRecortes(null);
}

function seleccionar(tipo, id, acercar = true) {
  seleccion = {tipo, id};
  if (acercar) {
    const posicion = tipo === "manual" ? DATOS.muestras[id].centro : DATOS.puntos[porId.get(id)];
    mapa.setView(posicion, Math.max(19, mapa.getZoom()), {animate: false});
  }
  mostrarFicha();
  dibujarContexto();
}

function seleccionarMunicipio(codigo) {
  salida("municipio").value = codigo;
  seleccion = null;
  if (codigo && municipioCapa.has(codigo)) {
    mapa.fitBounds(municipioCapa.get(codigo).getBounds(), {padding: [16, 16], maxZoom: 14, animate: false});
  } else if (limitesRegion.isValid()) {
    mapa.fitBounds(limitesRegion, {padding: [12, 12], animate: false});
  }
  mensual(nombres.get(codigo) || null);
  actualizar(true);
}

function registros() {
  const anio = campania();
  const codigo = municipal();
  const busqueda = normalizar(salida("buscar-registro").value.trim());
  const acepta = (id, municipio) => normalizar(id + " " + municipio).includes(busqueda);
  if (anio === oficial) {
    const uso = salida("uso-registro").value;
    return detecciones.flatMap(({properties: p}) => {
      const nombre = nombres.get(p.codigo)?.municipio || "Sin municipio asignado";
      const usos = usoPorDeteccion.get(p.id_deteccion) || [];
      if ((codigo && codigo !== p.codigo) || !acepta(p.id_deteccion, nombre) ||
          (uso === "sin-uso" && usos.length) || (uso && uso !== "sin-uso" && !usos.includes(uso))) return [];
      return [{id: p.id_deteccion, nombre, tipo: "modelo", fuente: fuenteHuella(p),
        detalle: usos.join(" · ") || fuenteHuella(p), area: p.area_m2}];
    });
  }
  const filtro = salida("estado-registro").value;
  const comunes = salida("solo-comunes").checked;
  return muestras.flatMap(([id, muestra]) => {
    const dato = muestra.anios[anio];
    if (!dato || (codigo && codigo !== muestra.codigo) || !acepta(id, muestra.municipio) ||
        (filtro && dato.estado !== filtro) ||
        (comunes && !DATOS.campanias.slice(0, -1).every(a => muestra.anios[a]))) return [];
    return [{id, nombre: muestra.municipio, tipo: "manual", detalle: fuentes[dato.estado], estado: dato.estado, area: dato.area}];
  });
}

function compararRegistros() {
  const intervalo = salida("intervalo-manual").value.split(",");
  const casos = {"positiva,positiva": ["Paneles en ambos", 0], "ausente,positiva": ["Ausencia → paneles", 0],
    "positiva,ausente": ["Paneles → ausencia", 0], "ausente,ausente": ["Ausencia en ambos", 0]};
  const codigo = municipal();
  const texto = normalizar(salida("buscar-registro").value.trim());
  for (const [id, muestra] of muestras) {
    if ((codigo && muestra.codigo !== codigo) || !normalizar(id + " " + muestra.municipio).includes(texto)) continue;
    if (salida("solo-comunes").checked && !DATOS.campanias.slice(0, -1).every(a => muestra.anios[a])) continue;
    const estados = intervalo.map(a => muestra.anios[a]?.estado).join(",");
    if (casos[estados]) casos[estados][1]++;
  }
  const caja = salida("comparacion-observada");
  caja.replaceChildren();
  for (const [nombre, n] of Object.values(casos)) {
    const item = etiqueta("div", "", "metrica");
    item.append(etiqueta("strong", entero.format(n)), nombre);
    caja.append(item);
  }
}

function mostrarRegistros(recalcular = true) {
  if (recalcular) {
    pagina = 0;
    seleccionFiltrada = registros().sort((a, b) => b.area - a.area || a.id.localeCompare(b.id));
  }
  salida("registros").replaceChildren();
  const inicio = pagina * porPagina;
  for (const r of seleccionFiltrada.slice(inicio, inicio + porPagina)) {
    const tr = fila("registros", ["", r.detalle, numero.format(r.area)]);
    const boton = etiqueta("button", r.nombre, "enlace-municipio");
    boton.type = "button";
    boton.addEventListener("click", () => {
      seleccionar(r.tipo, r.id);
      salida("visor").scrollIntoView();
    });
    tr.cells[0].append(boton, etiqueta("small", r.id, "identificador"));
  }
  const n = seleccionFiltrada.length;
  salida("paginas").textContent = n ? `${entero.format(inicio + 1)}–${entero.format(Math.min(inicio + porPagina, n))} de ${entero.format(n)}` : "Sin registros para esta selección";
  salida("pagina-anterior").disabled = pagina === 0;
  salida("pagina-siguiente").disabled = inicio + porPagina >= n;
  salida("exportar-registros").disabled = !n;
  const oficialActivo = campania() === oficial;
  if (oficialActivo) {
    const grupos = [0, 0, 0, 0];
    for (const r of seleccionFiltrada) grupos[r.area < 5 ? 0 : r.area < 20 ? 1 : r.area < 100 ? 2 : 3]++;
    salida("desglose").textContent = "Tamaño de los componentes en la selección · " +
      ["< 5", "5 a < 20", "20 a < 100", "≥ 100"].map((nombre, i) => nombre + " m²: " + entero.format(grupos[i])).join(" · ");
  } else {
    const positivos = seleccionFiltrada.filter(r => r.estado === "positiva").length;
    salida("desglose").textContent = entero.format(positivos) + " recortes positivos y " +
      entero.format(n - positivos) + " con ausencia anotada en la selección.";
    compararRegistros();
  }
}

function descargarSeleccion() {
  const filas = [["campania", "id", "municipio", "fuente", "observacion_o_uso", "area_mascara_m2"],
    ...seleccionFiltrada.map(r => [campania(), r.id, r.nombre, r.fuente || "LabelMe", r.detalle, r.area])];
  const csv = filas.map(r => r.map(v => '"' + String(v).replaceAll('"', '""') + '"').join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", csv], {type: "text/csv;charset=utf-8"}));
  const enlace = document.createElement("a");
  enlace.href = url;
  enlace.download = `registros_${campania()}.csv`;
  enlace.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function actualizarTotalesCampania(anio) {
  const id = "resumen-campania";
  salida(id).replaceChildren();
  if (anio === oficial) {
    metrica("Superficie horizontal detectada", numero.format(t.area_horizontal_m2 / 1e4) + " ha", id);
    metrica("Cobertura procesada", numero.format(t.cobertura_procesada_m2 / 1e6) + " km²", id);
    metrica("Potencia DC de referencia", numero.format(t.potencia_kwp / 1e3) + " MWp", id);
    metrica("Producción climatológica", numero.format(t.produccion_kwh / 1e6) + " GWh/año", id);
    return;
  }
  const resumen = DATOS.totales_observados[anio];
  if (!resumen) return;
  metrica("Superficie horizontal anotada", numero.format(resumen.area_m2 / 1e4) + " ha", id);
  metrica("Cobertura de los recortes", numero.format(resumen.cobertura_m2 / 1e6) + " km²", id);
  metrica("Recortes con paneles", entero.format(resumen.positivos) + " de " + entero.format(resumen.recortes), id);
  metrica("Recortes con ausencia anotada", entero.format(resumen.recortes - resumen.positivos), id);
}

function actualizar(centrado = false) {
  const anio = campania();
  const regional = anio === oficial;
  salida("indicador").disabled = !regional;
  salida("filtro-observacion").hidden = regional;
  salida("comparacion-manual").hidden = regional || vuelosManuales.length < 2;
  salida("filtro-comun").hidden = regional || vuelosManuales.length < 2;
  salida("filtro-uso").hidden = !regional || !contexto.edificios;
  salida("ver-contexto").disabled = !usaContexto;
  salida("ver-ventanas").disabled = regional && !DATOS.recortes_revisados;
  salida("escala").hidden = !regional;
  leyenda();
  salida("alcance").textContent = regional
    ? `${anio} · ${t.alcance === "prueba" ? "Área de prueba" : "Zona procesada"} con U-Net${DATOS.recortes_revisados ? " y revisión manual" : ""}. El municipio filtra el mapa y los registros.`
    : DATOS.historico[anio] ? `${anio} · Total de la muestra manual de esta campaña. La revisión cubre únicamente los recortes. Las campañas históricas carecen de un total regional y de un cálculo de potencia o energía.`
      : `${anio} · Ortofoto disponible en línea. Esta publicación no incluye las anotaciones de la campaña.`;
  actualizarTotalesCampania(anio);
  salida("leyenda").textContent = regional
    ? "Ámbar: U-Net. " + (DATOS.recortes_revisados ? "Azul: anotación manual. Marco gris: ausencia anotada. " : "") +
      "Los puntos aparecen desde zoom 12 y las máscaras desde 16. El borde violeta muestra el contexto cartográfico asociado."
    : "Azul: paneles anotados. Gris: ausencia anotada. Marco discontinuo: recorte revisado. Amplía para ver las máscaras y abre un recorte para comparar vuelos.";
  if (!regional && seleccion?.tipo === "modelo") seleccion = null;
  actualizarFondo();
  municipios.setStyle(estilo);
  dibujarDetalle();
  mostrarFicha();
  mostrarRegistros();
  if (!centrado) mensual(nombres.get(municipal()) || null);
}

opcionesTemporales();
for (let mes = 1; mes <= 12; mes++) salida("mes-horario").add(new Option(nombreMes(mes), mes));
salida("mes-horario").value = 7;
salida("mes-horario").addEventListener("change", () => dibujarPerfil(nombres.get(municipal()) || null));
if (limitesRegion.isValid()) mapa.fitBounds(limitesRegion, {padding: [12, 12]});
if (t.alcance === "prueba" && DATOS.puntos.length) mapa.fitBounds(DATOS.puntos, {maxZoom: 17});
mapa.on("moveend", () => { municipios.setStyle(estilo); dibujarDetalle(); });
salida("anio").addEventListener("change", () => actualizar());
salida("municipio").addEventListener("change", () => seleccionarMunicipio(municipal()));
salida("vista-regional").addEventListener("click", () => seleccionarMunicipio(""));
salida("fondo").addEventListener("change", () => { actualizarFondo(); municipios.setStyle(estilo); });
salida("indicador").addEventListener("change", () => { municipios.setStyle(estilo); tablaMunicipios(); leyenda(); });
salida("filtro").addEventListener("input", tablaMunicipios);
for (const id of ["ver-mascaras", "ver-puntos", "ver-ventanas", "ver-contexto"]) {
  salida(id).addEventListener("change", dibujarDetalle);
}
salida("cerrar-ficha").addEventListener("click", () => { seleccion = null; mostrarFicha(); dibujarContexto(); });
salida("mascaras-recorte").addEventListener("change", () => {
  salida("recortes").classList.toggle("ocultar-mascaras", !salida("mascaras-recorte").checked);
});
for (const id of ["estado-registro", "uso-registro", "solo-comunes"]) {
  salida(id).addEventListener("change", () => mostrarRegistros());
}
salida("buscar-registro").addEventListener("input", () => mostrarRegistros());
salida("intervalo-manual").addEventListener("change", compararRegistros);
salida("pagina-anterior").addEventListener("click", () => { pagina--; mostrarRegistros(false); });
salida("pagina-siguiente").addEventListener("click", () => { pagina++; mostrarRegistros(false); });
salida("exportar-registros").addEventListener("click", descargarSeleccion);

tablaMunicipios();
leyenda();
actualizar();
