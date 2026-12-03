// The interactive map. Python sends `data` (layers, camera, overlay), the map reports clicks back as "selection".
const STATIC = "/app/static/";
const IMAGERY = "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
const NAME_TILES = "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}";
const COVERAGE = { night_lights: "Night lights", no2: "Air pollutant NO₂", sea: "Ocean temperature, deviation", daily_image: "Daily image (with clouds)" };
// Push the labels of straits that lie close together in different directions
const ANCHORS = { chokepoint1: "right", chokepoint3: "bottom", chokepoint4: "right", chokepoint6: "left" };
const EMPTY = { type: "FeatureCollection", features: [] };

const percent = v => typeof v === "number" ? (v > 0 ? "+" : "") + v.toFixed(0).replace("-", "−") + "%" : "no data";
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const readable = d => { const [y, m, t] = d.split("-"); return `${+t} ${MONTHS[m - 1]} ${y}`; };
const el = (day, cls, text) => { const e = document.createElement(day); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

function color(v) {
  if (typeof v !== "number") return "#73838f";
  return v <= -25 ? "#e0524f" : v <= -5 ? "#e79a94" : v < 5 ? "#d5d3cc" : v < 25 ? "#8fb6ea" : "#2f7fe0";
}
const colorExpression = field => ["case", ["==", ["typeof", ["get", field]], "number"],
  ["interpolate", ["linear"], ["get", field], -40, "#e0524f", -10, "#e79a94", 0, "#d5d3cc", 10, "#8fb6ea", 40, "#2f7fe0"], "#73838f"];

// Load MapLibre only once. Via fetch, because Streamlit does not serve .js files as scripts.
function library() {
  window.__maplibre ??= (async () => {
    const [js, css] = await Promise.all(["maplibre-gl.js", "maplibre-gl.css"].map(async f => {
      const r = await fetch(STATIC + "lib/" + f);
      if (!r.ok) throw new Error(f + " " + r.status);
      return r.text();
    }));
    document.head.append(Object.assign(document.createElement("style"), { textContent: css }));
    await new Promise((ok, failed) => {
      const s = document.createElement("script");
      s.src = URL.createObjectURL(new Blob([js], { type: "text/javascript" }));
      s.onload = ok; s.onerror = failed;
      document.head.append(s);
    });
    return window.maplibregl;
  })();
  return window.__maplibre;
}

const raster = (url, max, source) => ({ type: "raster", tiles: [url], tileSize: 256, maxzoom: max, attribution: source });

class AreaMap {
  constructor(gl, frame, data, report) {
    Object.assign(this, { gl, frame, data, report, visible: new Set(data.camera.layers), metric: data.camera.metric || "import",
      background: data.camera.background || "satellite", markers: [], divider: 0.5, comparing: false, kind: "aerial" });
    this.buildControls();
    this.map = new gl.Map({
      container: this.surface, center: data.camera.center, zoom: data.camera.zoom, minZoom: 0.8, maxZoom: 18, attributionControl: { compact: true },
      style: { version: 8, sources: { satellite: raster(IMAGERY, 18, "Imagery: Esri, Maxar, Earthstar Geographics") }, layers: [
        { id: "backdrop", type: "background", paint: { "background-color": "#0c1a26" } },
        { id: "satellite", type: "raster", source: "satellite", paint: {
          "raster-brightness-max": ["interpolate", ["linear"], ["zoom"], 3, 0.6, 9, 1], "raster-saturation": ["interpolate", ["linear"], ["zoom"], 3, -0.35, 9, 0] } }] },
    });
    this.map.addControl(new gl.NavigationControl({ visualizePitch: false }), "top-right");
    this.map.addControl(new gl.GlobeControl(), "top-right");
    this.map.addControl(new gl.ScaleControl({ unit: "metric" }), "bottom-right");
    this.map.once("style.load", () => { this.ready = true; this.addLayers(); this.applyState(); });
    this.map.on("move", () => this.syncMaps());
    this.map.on("zoom", () => this.updateFarState());
    this.map.on("moveend", () => { this.naip.moved(); this.overlayPanel.moved(); });
    this.map.on("click", e => this.onClick(e));
    this.map.on("mousemove", e => this.show(e));
    this.map.on("mouseout", () => this.hint?.remove());
    this.observer = new ResizeObserver(() => { this.map.resize(); this.second?.resize(); this.split(this.divider); });
    this.observer.observe(frame);
    this.updateFarState();
  }

  updateFarState() { this.frame.classList.toggle("k-far", this.map.getZoom() < 4); }

  // --- Controls ---
  buildControls() {
    this.frame.replaceChildren();
    this.surface = el("div", "k-map"); this.before = el("div", "k-map k-before"); this.handle = el("div", "k-handle");
    Object.assign(this.handle, { tabIndex: 0 });
    for (const [k, v] of Object.entries({ role: "slider", "aria-label": "Divider between before and after", "aria-valuemin": 0, "aria-valuemax": 100 })) this.handle.setAttribute(k, v);
    this.dateA = el("div", "k-date"); this.dateB = el("div", "k-date");
    this.box = el("details", "k-box k-layers"); this.box.open = this.frame.clientWidth > 820;
    this.legend = el("div", "k-box k-legend");
    this.compareBar = el("div", "k-box k-compare");
    this.naip = new Naip(this);
    this.frame.append(this.surface, this.before, this.handle, this.dateA, this.dateB, this.box, this.legend, this.compareBar, this.naip.field);

    this.box.append(el("summary", "", "Layers"));
    this.checks = {};
    for (const [id, name] of [["places", "My locations"], ["straits", "Straits"], ["ports", "Ports"], ["routes", "Shipping routes"], ["countries", "Countries"], ["cropland", "Growing regions"], ["names", "Names and borders"]]) {
      const l = el("label"), h = Object.assign(el("input"), { type: "checkbox" });
      h.onchange = () => { h.checked ? this.visible.add(id) : this.visible.delete(id); this.applyState(); };
      this.checks[id] = h; l.append(h, name); this.box.append(l);
    }
    const field = (text, values, assign) => {
      const l = el("label", "k-field", text), s = el("select");
      for (const [w, n] of Object.entries(values)) s.append(new Option(n, w));
      s.onchange = () => { assign(s.value); this.applyState(); };
      l.append(s); this.box.append(l); return s;
    };
    this.metricSelect = field("Colour countries by", this.data.metrics, w => { this.metric = w; this.visible.add("countries"); });
    this.backgroundSelect = field("Background", { satellite: "Aerial imagery", naip: "US aerial imagery with time slider (NAIP)", ...Object.fromEntries(Object.keys(this.data.nasa).map(k => [k, COVERAGE[k]])) }, w => this.background = w);

    this.overlayPanel = new Overlay(this, this.box);

    const l = el("label"); this.toggle = Object.assign(el("input"), { type: "checkbox" });
    l.append(this.toggle, "Before/after"); this.compareBar.append(l);
    const choice = el("div", "k-choice"); this.compareBar.append(choice);
    this.kindSelect = el("select"); this.kindSelect.setAttribute("aria-label", "What to compare");
    this.seriesOf = { aerial: this.data.aerial_images.map(v => ({ day: v.date, url: v.url, max: 18 })) };
    for (const [k, n] of Object.entries(this.data.nasa)) if (n.days.length > 1) this.seriesOf[k] = n.days.map(t => ({ ...t, max: n.max }));
    for (const k of Object.keys(this.seriesOf)) if (this.seriesOf[k].length > 1) this.kindSelect.append(new Option(k === "aerial" ? "Aerial imagery" : COVERAGE[k], k));
    this.seriesOf.naip = []; this.kindSelect.append(new Option("US aerial imagery (NAIP)", "naip"));
    this.selectA = el("select"); this.selectB = el("select");
    this.selectA.setAttribute("aria-label", "Date before"); this.selectB.setAttribute("aria-label", "Date after");
    choice.append(this.kindSelect, this.selectA, "and", this.selectB);
    this.toggle.disabled = !this.kindSelect.options.length;
    this.toggle.onchange = () => { this.comparing = this.toggle.checked; this.showComparison(); if (this.kind === "naip") this.naip.search(); };
    this.kindSelect.onchange = () => { this.kind = this.kindSelect.value; this.fillDays(); this.showComparison(); if (this.kind === "naip") this.naip.search(); };
    this.selectA.onchange = this.selectB.onchange = () => this.showComparison();
    this.fillDays();

    const drag = e => this.split((e.clientX - this.frame.getBoundingClientRect().left) / this.frame.clientWidth);
    this.handle.onpointerdown = e => { this.handle.setPointerCapture(e.pointerId); this.handle.onpointermove = drag; };
    this.handle.onpointerup = this.handle.onpointercancel = () => { this.handle.onpointermove = null; };
    this.handle.onkeydown = e => { const d = { ArrowLeft: -0.03, ArrowRight: 0.03 }[e.key]; if (d) { e.preventDefault(); this.split(this.divider + d); } };
  }

  fillDays() {
    const r = this.seriesOf[this.kind] || [];
    for (const [s, i] of [[this.selectA, 0], [this.selectB, r.length - 1]]) { s.replaceChildren(...r.map((t, n) => new Option(readable(t.day), n))); s.value = i; }
  }

  // NAIP years depend on the location. Keep the chosen years as long as they exist here.
  naipFound(years) {
    const update = years.map(j => ({ day: j.day, url: j.url, max: 18 })), previous = this.seriesOf.naip;
    if (update.length === previous.length && update.every((t, i) => t.day === previous[i].day && t.url === previous[i].url)) return;
    this.seriesOf.naip = update;
    if (this.kind !== "naip") return;
    const before = [this.selectA, this.selectB].map(s => previous[s.value]?.day.slice(0, 4));
    this.fillDays();
    [this.selectA, this.selectB].forEach((s, n) => { const i = update.findIndex(t => t.day.slice(0, 4) === before[n]); if (i >= 0) s.value = i; });
    this.showComparison();
  }

  split(x) {
    this.divider = Math.min(0.97, Math.max(0.03, x));
    const p = this.divider * 100;
    this.handle.style.left = p + "%"; this.handle.setAttribute("aria-valuenow", Math.round(p));
    this.before.style.clipPath = `inset(0 ${100 - p}% 0 0)`;
    this.dateA.style.right = `calc(${100 - p}% + 26px)`; this.dateB.style.left = `calc(${p}% + 26px)`;
  }

  syncMaps() {
    if (!this.comparing || !this.second) return;
    const k = this.map;
    this.second.jumpTo({ center: k.getCenter(), zoom: k.getZoom(), bearing: k.getBearing(), pitch: k.getPitch() });
  }

  tileLayer(map, id, t, beforeId) {
    if (map.getLayer(id)) map.removeLayer(id);
    if (map.getSource(id)) map.removeSource(id);
    if (!t) return;
    map.addSource(id, raster(t.url, t.max, t.url.includes("nasa") ? "NASA GIBS" : t.url.includes("collection=naip") ? "Imagery: USDA NAIP" : "Esri Wayback"));
    map.addLayer({ id, type: "raster", source: id }, beforeId && map.getLayer(beforeId) ? beforeId : undefined);
  }

  showComparison() {
    if (!this.ready) return;
    this.frame.classList.toggle("k-comparing", this.comparing);
    const r = this.seriesOf[this.kind] || [], a = r[this.selectA.value], b = r[this.selectB.value];
    this.tileLayer(this.map, "after", this.comparing ? b : null, "countries");
    this.layersWhileComparing();
    if (!this.comparing) return;
    this.dateA.textContent = a ? readable(a.day) : this.kind === "naip" ? "NAIP: zoom into the US" : ""; this.dateB.textContent = b ? readable(b.day) : "";
    if (!this.second) {
      this.second = new this.gl.Map({ container: this.before, interactive: false, attributionControl: false, center: this.map.getCenter(), zoom: this.map.getZoom(), maxZoom: 18,
        style: { version: 8, sources: {}, layers: [{ id: "backdrop", type: "background", paint: { "background-color": "#0c1a26" } }] } });
      this.second.once("style.load", () => { this.secondReady = true; this.showComparison(); });
    }
    this.second.resize(); this.split(this.divider); this.syncMaps();
    if (this.secondReady) this.tileLayer(this.second, "before", a);
  }

  // Coloured areas get in the way when comparing images, so hide them meanwhile
  layersWhileComparing() { if (this.map.getLayer("image")) this.map.setLayoutProperty("image", "visibility", this.comparing ? "none" : "visible"); }

  // --- Layers ---
  addLayers() {
    const k = this.map, v = "?v=" + this.data.version;
    for (const n of ["countries", "routes", "ports", "cropland"]) k.addSource(n, { type: "geojson", data: this.data.layers.includes(n) ? STATIC + "geo/" + n + ".geojson" + v : EMPTY });
    k.addSource("scope", { type: "geojson", data: EMPTY });
    k.addSource("names", raster(NAME_TILES, 18, "Names: Esri"));
    k.addSource("selection", { type: "geojson", data: EMPTY });
    k.addLayer({ id: "countries", type: "fill", source: "countries", maxzoom: 7, paint: { "fill-opacity": ["interpolate", ["linear"], ["zoom"], 4, 0.55, 7, 0], "fill-color": colorExpression(this.metric) } });
    k.addLayer({ id: "countries-rand", type: "line", source: "countries", maxzoom: 7, paint: { "line-color": "#0c1a26", "line-width": 0.8, "line-opacity": 0.7 } });
    k.addLayer({ id: "scope", type: "line", source: "scope", paint: { "line-color": "#ffffff", "line-width": 2 } });
    k.addLayer({ id: "routes", type: "line", source: "routes", maxzoom: 9, paint: { "line-color": "#a9d4ee", "line-width": ["interpolate", ["linear"], ["zoom"], 1, 0.5, 6, 1.5], "line-opacity": 0.45 } });
    k.addLayer({ id: "names", type: "raster", source: "names" });
    k.addLayer({ id: "ports", type: "circle", source: "ports", paint: {
      "circle-color": colorExpression("change"), "circle-stroke-color": "#0c1a26", "circle-stroke-width": 1,
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, ["interpolate", ["linear"], ["sqrt", ["get", "current"]], 8, 2, 50, 8], 8, ["interpolate", ["linear"], ["sqrt", ["get", "current"]], 8, 6, 50, 22]] } });
    k.addLayer({ id: "cropland", type: "circle", source: "cropland", paint: {
      "circle-color": ["case", ["==", ["typeof", ["get", "color"]], "number"], ["interpolate", ["linear"], ["get", "color"], -40, "#c2703a", -10, "#dfb58c", 0, "#d5d3cc", 10, "#9cc98f", 40, "#2f8f45"], "#73838f"],
      "circle-stroke-color": "#0c1a26", "circle-stroke-width": 1.5, "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, 9, 6, 20] } });
    k.addLayer({ id: "selection", type: "circle", source: "selection", paint: { "circle-radius": 13, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": "#fff", "circle-stroke-width": 2 } });
  }

  marker(lon, lat, cls, onClick, anchor) {
    const m = el(onClick ? "button" : "div", "k-marker " + cls);
    if (onClick) m.onclick = e => { e.stopPropagation(); onClick(); };
    this.markers.push(new this.gl.Marker({ element: m, anchor: anchor || (cls === "k-evidence" ? "bottom-left" : "center") }).setLngLat([lon, lat]).addTo(this.map));
    return m;
  }

  drawMarkers() {
    this.markers.forEach(m => m.remove()); this.markers = [];
    const a = this.data.selection || {};
    if (this.visible.has("straits")) for (const p of this.data.straits) {
      const m = this.marker(p.lon, p.lat, a.kind === "strait" && a.id === p.id ? "k-active" : "", () => this.report({ kind: "strait", id: p.id }), ANCHORS[p.id]);
      const point = el("i"); point.style.background = color(p.change);
      m.append(point, el("span", "", p.name), el("b", "", percent(p.change)));
    }
    if (this.visible.has("places")) for (const p of this.data.places) {
      const m = this.marker(p.lon, p.lat, "k-place" + (a.kind === "place" && a.id === p.name ? " k-active" : ""), () => this.report({ kind: "place", id: p.name }));
      m.title = p.name; m.setAttribute("aria-label", p.name); m.append(el("i"), el("span", "", p.name));
    }
    for (const b of this.data.evidence) { const m = this.marker(b.lon, b.lat, "k-evidence"); m.append(el("span", "", b.title), el("b", "", b.value)); }
  }

  drawLegend() {
    this.legend.replaceChildren();
    const l = this.legend, s = this.visible, row = t => l.append(el("div", "", t));
    if (this.data.overlay?.colors) for (const [f, n] of this.data.overlay.colors) { const z = el("div"), q = el("span", "k-swatch"); q.style.background = f; z.append(q, n); l.append(z); }
    else if (s.has("countries") || s.has("ports") || s.has("straits")) {
      if (s.has("countries")) row("Countries: " + this.data.metrics[this.metric] + " on the previous year");
      if (s.has("ports")) row("Ports: ships on the previous year");
      if (s.has("straits")) row("Straits: ships against 2023");
      l.append(el("div", "k-scale")); const e = el("div", "k-ends"); e.append(el("span", "", "−40%"), el("span", "", "0"), el("span", "", "+40%")); l.append(e);
    }
    if (s.has("cropland") && !this.data.overlay?.colors) {
      row("Growing regions: plant condition against the last 20 years");
      l.append(el("div", "k-scale k-cropland")); const e = el("div", "k-ends"); e.append(el("span", "", "weak"), el("span", "", "medium"), el("span", "", "good")); l.append(e);
    }
    const n = this.data.nasa[this.background];
    if (n) row(COVERAGE[this.background] + ", " + readable(n.days.at(-1).day) +
      ({ no2: ". Dark red: high emissions. Gaps are clouds", sea: ". Red and yellow: warmer than usual", night_lights: ". Brighter: more light" }[this.background] || ""));
  }

  applyState() {
    for (const [id, h] of Object.entries(this.checks)) h.checked = this.visible.has(id);
    this.metricSelect.value = this.metric; this.backgroundSelect.value = this.background;
    if (!this.ready) return;
    const k = this.map, setVisible = (id, an) => k.setLayoutProperty(id, "visibility", an ? "visible" : "none");
    for (const id of ["routes", "ports", "names", "countries", "cropland"]) setVisible(id, this.visible.has(id));
    setVisible("countries-rand", this.visible.has("countries"));
    k.setPaintProperty("countries", "fill-color", colorExpression(this.metric));
    if (this.background !== this.shownBackground) {
      const n = this.data.nasa[this.background];
      this.tileLayer(k, "nasa", n ? { ...n.days.at(-1), max: n.max } : null, k.getLayer("after") ? "after" : "countries");
      this.shownBackground = this.background;
    }
    this.naip.an(this.background === "naip");
    k.getSource("scope").setData(this.data.scope || EMPTY);
    const p = this.data.point;
    k.getSource("selection").setData(p ? { type: "Feature", properties: {}, geometry: { type: "Point", coordinates: p } } : EMPTY);
    this.overlay(); this.drawMarkers(); this.drawLegend();
  }

  overlay() {
    const o = this.data.overlay, k = this.map, key = o ? o.url : "";
    if (key === this.shownOverlay) return;
    if (k.getLayer("image")) k.removeLayer("image");
    if (k.getSource("image")) k.removeSource("image");
    if (o) {
      k.addSource("image", { type: "image", url: STATIC + o.url, coordinates: o.corners });
      k.addLayer({ id: "image", type: "raster", source: "image", paint: { "raster-resampling": "nearest", "raster-fade-duration": 0, "raster-opacity": o.colors ? 0.8 : 1 } }, "names");
    }
    this.shownOverlay = key;
    this.layersWhileComparing();
  }

  update(data, report) {
    const previous = this.data; this.data = data; this.report = report;
    if (data.version !== previous.version && this.ready) for (const n of ["countries", "routes", "ports", "cropland"]) if (data.layers.includes(n)) this.map.getSource(n).setData(STATIC + "geo/" + n + ".geojson?v=" + data.version);
    if (data.camera.no !== previous.camera.no) {
      const c = data.camera;
      if (c.layers) this.visible = new Set(c.layers);
      if (c.metric) this.metric = c.metric;
      if (c.background) this.background = c.background;
      if (c.center) this.map.flyTo({ center: c.center, zoom: c.zoom, duration: matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 1800 });
    }
    this.applyState();
  }

  // --- Mouse ---
  hits(e) {
    const layers = ["cropland", "ports", "countries"].filter(l => this.ready && this.visible.has(l)), r = 6;
    return layers.length ? this.map.queryRenderedFeatures([[e.point.x - r, e.point.y - r], [e.point.x + r, e.point.y + r]], { layers: layers }) : [];
  }
  onClick(e) {
    const f = this.hits(e), port = f.find(x => x.layer.id === "ports"), place = e.lngLat.wrap();
    const cropland = f.find(x => x.layer.id === "cropland");
    if (cropland) return this.report({ kind: "cropland", id: cropland.properties.id });
    if (port) return this.report({ kind: "port", id: port.properties.id });
    const country = this.map.getZoom() < 5 && this.map.queryRenderedFeatures(e.point, { layers: ["countries"] })[0];
    if (country) return this.report({ kind: "country", id: country.properties.id });
    this.report({ kind: "point", lon: +place.lng.toFixed(5), lat: +place.lat.toFixed(5) });
  }
  show(e) {
    const f = this.hits(e)[0];
    this.map.getCanvas().style.cursor = f ? "pointer" : "crosshair";
    this.hint?.remove();
    if (!f || (f.layer.id === "countries" && this.map.getZoom() >= 5)) return;
    if (f.layer.id === "cropland") { const r = f.properties.vhi_rank; this.hint = new this.gl.Popup({ closeButton: false, closeOnClick: false, offset: 10 }).setLngLat(e.lngLat).setText(`${f.properties.name}: rank ${r ?? "?"} of 100${f.properties.season ? "" : ", outside the season"}`).addTo(this.map); return; }
    const value = f.properties[f.layer.id === "ports" ? "change" : this.metric];
    this.hint = new this.gl.Popup({ closeButton: false, closeOnClick: false, offset: 10 }).setLngLat(e.lngLat).setText(`${f.properties.name}: ${percent(value)}`).addTo(this.map);
  }

  destroy() { this.observer.disconnect(); this.map.remove(); this.second?.remove(); }
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const frame = parentElement.querySelector(".k-frame"), report = value => setTriggerValue("selection", value);
  frame.__open = true;
  if (frame.__map) frame.__map.update(data, report);
  else {
    frame.__latest = { data, report };
    frame.__loading ??= library().then(gl => {
      if (frame.isConnected) frame.__map = new AreaMap(gl, frame, frame.__latest.data, frame.__latest.report);
    }).catch(f => { console.error(f); frame.replaceChildren(el("div", "k-error", "The map could not be loaded. Please reload the page. Details are in the browser console.")); });
  }
  return () => { // Streamlit also calls this on mere updates. Only clean up once the map is really gone.
    frame.__open = false;
    setTimeout(() => { if (!frame.__open && !frame.isConnected) { frame.__map?.destroy(); frame.__map = null; } }, 500);
  };
}
