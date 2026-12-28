// The map: findings as dots, before/after swipe, coloured result images, optional layers.
import { el, colorOf, day, fmt, api, icon, calm, MORE, LESS, STILL } from "./util.js";

const IMAGERY = "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
const NAMES = "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}";
const PLANETARY = "https://planetarycomputer.microsoft.com/api/";
const EMPTY = { type: "FeatureCollection", features: [] };
const NASA = { night_lights: "Lights at night", no2: "Air pollution (NO₂)", sea: "Sea temperature against usual", daily_image: "Yesterday's image, with clouds" };
const OVERLAYS = {
  radar: { name: "Radar", since: 2015, collection: "sentinel-1-rtc", source: "Copernicus Sentinel-1", tiles: "collection=sentinel-1-rtc&assets=vv&rescale=0,0.45&colormap_name=gray&nodata=-32768", text: "Bright: buildings, metal, ships. Dark: water and smooth ground." },
  heat: { name: "Surface heat", since: 2013, collection: "landsat-c2-l2", source: "USGS Landsat", filter: { op: "and", args: [{ op: "<", args: [{ property: "eo:cloud_cover" }, 10] }, { op: "in", args: [{ property: "platform" }, ["landsat-8", "landsat-9"]] }] },
    tiles: "collection=landsat-c2-l2&assets=lwir11&rescale=39200,52400&colormap_name=inferno&nodata=0", text: "Summer mornings, 10 °C dark to 55 °C bright. Mostly sun on roofs and asphalt." },
};
maplibregl.setMaxParallelImageRequests(32);  // 16 for each of the two maps that are compared: a tile takes the service seconds, but it answers many at once
const raster = (url, max, attribution, size = 256) => ({ type: "raster", tiles: [url], tileSize: size, maxzoom: max, attribution });
const diverging = field => ["case", ["==", ["typeof", ["get", field]], "number"], ["interpolate", ["linear"], ["get", field], -40, LESS, -8, "#2d4655", 0, "#2e2e30", 8, "#5c3246", 40, MORE], "#3a3a3c"];
// Where many ships sail without a signal, a change in the signals is no change in traffic: grey instead of a colour
const ring = ([w, s, e, n]) => [[[w, s], [e, s], [e, n], [w, n], [w, s]]];
const portColor = areas => ["case", ["within", { type: "MultiPolygon", coordinates: areas.map(ring) }], STILL, diverging("change")];
const tradeColor = (metric, countries) => ["case", ["in", ["get", "name"], ["literal", countries]], STILL, diverging(metric)];

// One mosaic per year on Microsoft's Planetary Computer. The service forgets it after a day.
const mosaics = new Map();
function mosaic(collection, range, filter) {
  const key = collection + range, old = mosaics.get(key);
  if (old && Date.now() - old.since < 12 * 3600e3) return old.id;
  const id = fetch(PLANETARY + "data/v1/mosaic/register", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ collections: [collection], datetime: range, "filter-lang": "cql2-json", ...(filter ? { filter } : {}) }) })
    .then(r => { if (!r.ok) throw new Error("mosaic " + r.status); return r.json(); }).then(d => d.searchid);
  mosaics.set(key, { since: Date.now(), id }); id.catch(() => mosaics.delete(key));
  return id;
}
async function naip(lon, lat) {
  const r = await fetch(PLANETARY + "stac/v1/search", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ collections: ["naip"], intersects: { type: "Point", coordinates: [lon, lat] }, limit: 100, fields: { include: ["properties.datetime"], exclude: ["assets", "links"] } }) });
  if (!r.ok) throw new Error("naip " + r.status);
  const years = new Map();
  for (const f of (await r.json()).features) { const d = f.properties.datetime.slice(0, 10); if (!years.has(d.slice(0, 4)) || years.get(d.slice(0, 4)) < d) years.set(d.slice(0, 4), d); }
  return Promise.all([...years].sort().map(async ([y, date]) => ({ date, exact: true, min: 12, url: `${PLANETARY}data/v1/mosaic/${await mosaic("naip", `${y}-01-01T00:00:00Z/${y}-12-31T23:59:59Z`)}/tiles/WebMercatorQuad/{z}/{x}/{y}@2x.jpg?collection=naip&assets=image&asset_bidx=image%7C1,2,3` })));
}

// CBERS-4A: 2 m per pixel, South America only and mostly since 2025. The server puts the images in their right place. Years before the first one
// are filled with Sentinel-2, so that there is always something to compare with.
async function cbers(lon, lat) {
  const found = (await api(`cbers?lat=${lat}&lon=${lon}`)).map(i => ({ date: i.date, exact: true, min: 12, max: 16, source: "CBERS-4A, INPE, CC BY-SA 3.0", url: `${location.origin}/api/cbers/${i.id}/{z}/{x}/{y}@2x.jpg` }));
  if (!found.length) return [];
  const year = v => +v.date.slice(0, 4), older = recent(lat, []).filter(v => year(v) < year(found[0])).map(v => ({ ...v, name: `${v.name} (10 m)` })), list = [...older, ...found];
  if (year(found.at(-1)) - year(found[0]) > 2) list.first = older.length;  // far enough apart: begin with two sharp images
  return list;
}

// Sentinel-2: 10 m per pixel but up to date everywhere. One dry-season image per year plus the last three months.
// `days`: dates with an image known to be clear at this place. It lies on top, clear images of the three months before fill what it does not cover.
// The ready-made colour pictures of the service turn every desert into a bright yellow area, so the colours are made from the bands.
// Their values are 1000 higher since January 2022.
const clear = { op: "<", args: [{ property: "eo:cloud_cover" }, 10] };
const colours = until => `assets=B04&assets=B03&assets=B02&nodata=0&rescale=${until > "2022-01-25" ? "1000,6500" : "0,5500"}&color_formula=${encodeURIComponent("Gamma RGB 1.8 Saturation 1.2")}`;
function recent(lat, days) {
  const now = new Date(), iso = d => new Date(d).toISOString().slice(0, 10), out = [];
  const image = (from, to, name, date, filter = clear) => out.push({ date, name, known: filter !== clear, min: 9, max: 14, source: "Copernicus Sentinel-2", load: () => mosaic("sentinel-2-l2a", `${from}T00:00:00Z/${to}T00:00:00Z`, filter).then(id => `${PLANETARY}data/v1/mosaic/${id}/tiles/WebMercatorQuad/{z}/{x}/{y}@2x.jpg?collection=sentinel-2-l2a&${colours(to)}`) });
  const add = (from, to, name, date) => { if (to <= iso(now)) image(from, to, name, date); };
  for (let y = 2017; y <= now.getUTCFullYear(); y++)  // the season with the fewest clouds, as soon as it is over
    if (lat > 27 || (lat <= 0 && lat > -23)) add(`${y}-06-01`, `${y}-10-01`, lat > 27 ? `Summer ${y}` : `Mid ${y}`, `${y}-06-01`);
    else if (lat > 0) add(`${y - 1}-11-15`, `${y}-04-15`, `Early ${y}`, `${y}-01-01`);
    else add(`${y}-01-01`, `${y}-04-01`, `Early ${y}`, `${y}-01-01`);
  for (const d of days) image(iso(Date.parse(d) - 90 * 864e5), iso(Date.parse(d) + 864e5), new Date(d).toLocaleDateString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" }), d, { op: "or", args: [clear, { op: ">=", args: [{ property: "datetime" }, { timestamp: d + "T00:00:00Z" }] }] });
  out.sort((a, b) => a.date.localeCompare(b.date));
  image(iso(now - 92 * 864e5), iso(now), "Last 3 months", iso(now));
  return out;
}

async function covers(url, lon, lat) {
  const n = 2 ** 12, s = Math.sin(lat * Math.PI / 180), x = Math.floor((lon + 180) / 360 * n), y = Math.floor((.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * n);
  try { const r = await fetch(url.replace("{z}", 12).replace("{x}", x).replace("{y}", y)); return r.ok && (await r.blob()).size > 6000; } catch { return true; }
}

// Drawn above the images. The earlier image covers the left part of the map, so there it gets its own copy of them
const ABOVE = ["names", "ports", "box-under", "box", "point", "findings"];

// Tiles of the site search are drawn here from one grey value per square of 0.1 degree. From far away several squares fall on
// one pixel, then their average counts and thinly settled land stays darker.
let fit = null;
export const CLOSE = 9.3;  // from this zoom on the squares give way to the images
maplibregl.addProtocol("fit", async ({ url }) => {
  const [z, x, y] = url.split("/").slice(-3).map(Number), n = 2 ** z, S = 256, k = z < 3 ? 3 : z < 5 ? 2 : 1, image = new ImageData(S, S), out = new Uint32Array(image.data.buffer), cols = Int32Array.from({ length: S * k }, (_, i) => Math.floor((x + (i + .5) / (S * k)) / n * 3600));
  const rows = Int32Array.from({ length: S * k }, (_, j) => Math.floor((90 - Math.atan(Math.sinh(Math.PI * (1 - 2 * (y + (j + .5) / (S * k)) / n))) * 180 / Math.PI) * 10));
  if (fit) for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
    let sum = 0, seen = 0;
    for (let b = 0; b < k; b++) for (let a = 0; a < k; a++) { const q = fit.at[rows[j * k + b] * 3600 + cols[i * k + a]], g = q >= 0 ? fit.grey[q] : 0; if (g) { sum += g; seen++; } }
    if (seen) { const g = Math.round(sum / seen); out[j * S + i] = (Math.round(255 * seen / (k * k)) << 24 | g << 16 | g << 8 | g) >>> 0; }
  }
  return { data: await createImageBitmap(image) };
});

export class MapView {
  constructor(root, info, on) {
    Object.assign(this, { root, info, on, findings: [], labels: [], divider: .5, swipe: null, layers: new Set(["names"]), background: "imagery", metric: "import", overlayKind: "", overlayYear: new Date().getFullYear() });
    this.surface = el("div.map"); this.before = el("div.map.before", { inert: true });
    this.handle = el("div.handle", { tabindex: 0, role: "slider", "aria-label": "Divider between the earlier and the later image", "aria-valuemin": 0, "aria-valuemax": 100 }, el("span", { "aria-hidden": "true" }));
    this.dateA = el("div.date.a"); this.dateB = el("div.date.b");
    this.bar = el("div.bar", { hidden: true }); this.barExtra = el("div"); this.legend = el("div.legend", { hidden: true });
    this.menu = el("div.menu");
    root.append(this.surface, this.before, this.handle, this.dateA, this.dateB, this.legend, this.bar, this.menu);
    this.map = new maplibregl.Map({ container: this.surface, center: [18, 24], zoom: this.worldZoom(), minZoom: 0, maxZoom: 18, attributionControl: { compact: true }, dragRotate: false, pitchWithRotate: false,
      style: { version: 8, projection: { type: "globe" }, sources: { imagery: raster(IMAGERY, 18, "Imagery: Esri, Maxar, Earthstar Geographics") }, layers: [{ id: "ground", type: "background", paint: { "background-color": "#0d0e0f" } },
        { id: "imagery", type: "raster", source: "imagery", paint: { "raster-opacity": ["interpolate", ["linear"], ["zoom"], 4, 0, 6.5, 1] } }] } });
    this.map.touchZoomRotate.disableRotation();
    this.map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
    this.map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-right");
    this.map.once("idle", () => { const a = root.querySelector(".maplibregl-ctrl-attrib"); a?.removeAttribute("open"); a?.classList.remove("maplibregl-compact-show"); });
    this.ready = new Promise(r => this.map.once("style.load", () => { this.addLayers(); r(); }));
    this.map.on("move", () => { this.follow(); this.placeLabels(); });
    this.map.on("moveend", () => this.reach());
    this.map.on("click", e => this.click(e));
    this.map.on("mousemove", e => this.hover(e));
    this.map.on("mouseout", () => { this.hint?.remove(); this.over(null); });
    new ResizeObserver(() => { this.map.resize(); this.second?.resize(); this.split(this.divider); }).observe(root);
    const drag = e => this.split((e.clientX - root.getBoundingClientRect().left) / root.clientWidth);
    this.handle.onpointerdown = e => { e.preventDefault(); this.touched = true; this.handle.focus(); this.handle.setPointerCapture(e.pointerId); this.handle.onpointermove = drag; };
    this.handle.onpointerup = this.handle.onpointercancel = () => { this.handle.onpointermove = null; };
    this.handle.onkeydown = e => { const d = { ArrowLeft: -.04, ArrowRight: .04 }[e.key]; if (d) { e.preventDefault(); this.touched = true; this.split(this.divider + d); } };
    this.buildMenu();
  }
  // The whole globe, with a little room around it. The camera stands 1.5 times the height of the map away, so the edge of the globe
  // appears smaller than its radius: solved here for a visible radius of 46 % of the shorter side, seen from 24° north
  worldZoom() {
    const h = this.root.clientHeight || 600, s = .46 * Math.min(h, this.root.clientWidth || 600), r = s * (2 * s + Math.sqrt(4 * s * s + 9 * h * h)) / (3 * h);
    return Math.log2(2 * Math.PI * r * Math.cos(24 * Math.PI / 180) / 512);
  }

  addLayers() {
    const m = this.map, v = "?v=" + this.info.version, src = n => this.info.layers.includes(n) ? `/static/geo/${n}.geojson${v}` : EMPTY;
    m.addSource("names", raster(NAMES, 18, "Names: Esri"));
    for (const n of ["countries", "routes", "ports"]) m.addSource(n, { type: "geojson", data: src(n) });
    for (const n of ["findings", "box", "point"]) m.addSource(n, { type: "geojson", data: EMPTY });
    const hidden = { visibility: "none" };
    // From far away a plain map keeps the findings readable, the images fade in on the way down
    m.addLayer({ id: "land", type: "fill", source: "countries", maxzoom: 7, paint: { "fill-color": "#29292b" } }, "imagery");
    m.addLayer({ id: "borders", type: "line", source: "countries", maxzoom: 7, paint: { "line-color": "#4a4a4c", "line-width": .7 } }, "imagery");
    m.addLayer({ id: "countries", type: "fill", source: "countries", maxzoom: 7, layout: hidden, paint: { "fill-color": tradeColor("import", this.info.silent_countries), "fill-opacity": .8, "fill-outline-color": "#fff" } });
    // Countries and regions of the world view, coloured by change. Regions take over from countries on the way in.
    for (const [k, n] of [["c", "countries"], ["r", "regions"]]) {
      const look = { "fill-color": ["coalesce", ["feature-state", "color"], "#222223"], "fill-opacity": ["interpolate", ["linear"], ["zoom"], 5, .92, 8.5, .28, 10.5, 0] };
      m.addSource("area-" + k, { type: "geojson", data: EMPTY, promoteId: "id" });
      m.addLayer({ id: "area-" + k, type: "fill", source: "area-" + k, maxzoom: 10.5, layout: hidden, paint: look });
      m.addLayer({ id: "area-line-" + k, type: "line", source: "area-" + k, maxzoom: 12, layout: hidden, paint: { "line-color": k === "c" ? "#000" : "#000000b3", "line-width": k === "c" ? .8 : .5 } });
    }
    m.addLayer({ id: "area-on", type: "line", source: "area-r", layout: hidden, filter: ["==", ["get", "id"], ""], paint: { "line-color": "#fff", "line-width": 1.6 } });
    m.addLayer({ id: "routes", type: "line", source: "routes", maxzoom: 9, layout: hidden, paint: { "line-color": "#fff", "line-opacity": .4, "line-width": .8 } });
    m.addLayer({ id: "names", type: "raster", source: "names", paint: { "raster-saturation": ["interpolate", ["linear"], ["zoom"], 5, -1, 8, 0], "raster-opacity": ["interpolate", ["linear"], ["zoom"], 5, 0, 6.5, .9] } });
    m.addLayer({ id: "ports", type: "circle", source: "ports", layout: hidden, paint: { "circle-color": portColor(this.info.silent_areas), "circle-stroke-color": "#000", "circle-stroke-width": .8, "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, ["interpolate", ["linear"], ["sqrt", ["get", "current"]], 0, 2, 50, 7], 8, ["interpolate", ["linear"], ["sqrt", ["get", "current"]], 0, 5, 50, 20]] } });
    m.addLayer({ id: "box-under", type: "line", source: "box", paint: { "line-color": "#10222e", "line-width": 4.5, "line-opacity": .45 } });
    m.addLayer({ id: "box", type: "line", source: "box", paint: { "line-color": "#fff", "line-width": 2 } });
    m.addLayer({ id: "point", type: "circle", source: "point", paint: { "circle-radius": 9, "circle-color": "rgba(255,255,255,.15)", "circle-stroke-color": "#fff", "circle-stroke-width": 2.5 } });
    const r = f => ["+", ["*", ["get", "r"], f], ["case", ["get", "active"], 3, 0]];
    m.addLayer({ id: "findings", type: "circle", source: "findings", layout: { "circle-sort-key": ["get", "score"] }, paint: { "circle-color": ["get", "color"], "circle-opacity": ["case", ["get", "changed"], .92, .0], "circle-stroke-color": ["case", ["get", "changed"], "#000", "#9c9c9c"], "circle-stroke-width": ["case", ["get", "changed"], 1.8, 1.4],
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, r(.8), 6, r(1.3)] } });
    // Ring around the finding whose row is under the pointer
    m.addLayer({ id: "hot", type: "circle", source: "findings", filter: ["==", ["get", "id"], ""], paint: { "circle-color": "transparent", "circle-stroke-color": "#fff", "circle-stroke-width": 2.2, "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, ["+", 4, r(.8)], 6, ["+", 4, r(1.3)]] } });
  }

  put(source, data) { for (const m of [this.map, this.second]) m?.getSource(source)?.setData(data); }

  // --- Findings ---
  // `dots`: false for names only, "at" for dots on places but not on areas
  show(findings, activeId, { dots = true } = {}) {
    this.findings = findings; this.activeId = activeId;
    this.ready.then(() => {
      const hide = f => f.id === activeId && f.half_km;  // the square marks it already
      this.put("findings", { type: "FeatureCollection", features: findings.filter(f => dots && !hide(f) && (dots !== "at" || f.id.startsWith("at/"))).map(f => ({ type: "Feature", geometry: { type: "Point", coordinates: [f.lon, f.lat] },
        properties: { id: f.id, score: f.score, color: f.color || colorOf(f.direction), changed: f.direction !== "none", active: f.id === activeId, r: f.direction === "none" ? 3.5 : 5 + Math.min(f.score, 100) / 100 * 9 } })) });
      this.labels.forEach(l => l.remove()); this.labels = [];
      if (!activeId) for (const f of findings.filter(f => f.direction !== "none" && !f.id.startsWith("at/")).slice(0, 30)) {
        const l = el("button.label", { onclick: () => this.on.select(f.id), tabindex: -1 }, el("span", f.name.replace(/ \(.*\)/, "").split(",")[0]), el("b", { style: `color:${f.color || colorOf(f.direction)}` }, f.value));
        l.f = f; this.root.append(l); this.labels.push(l);
      }
      this.placeLabels();
    });
  }
  highlight(id) {
    if (id === this.hotId) return;
    this.hotId = id;
    this.ready.then(() => { this.map.setFilter("hot", ["==", ["get", "id"], this.hotId || ""]); this.placeLabels(); });
  }

  // --- Areas of the world view ---
  // countries and regions: [[id, colour]], active: "c/CHN" or "r/12", null hides everything
  areas(countries, regions, active = null, legend, choice) {
    this.areaOn = !!countries;
    this.ready.then(() => {
      const m = this.map, on = this.areaOn, [kind, id] = (active || "").split("/");
      if (on && !this.areaLoaded) { this.areaLoaded = true; m.getSource("area-c").setData("/static/world/countries.geojson"); m.getSource("area-r").setData("/static/world/regions.geojson"); }
      if (on) { for (const [i, c] of countries) m.setFeatureState({ source: "area-c", id: i }, { color: c }); for (const [i, c] of regions) m.setFeatureState({ source: "area-r", id: i }, { color: c }); }
      for (const l of ["area-c", "area-r", "area-line-c", "area-line-r", "area-on"]) m.setLayoutProperty(l, "visibility", on ? "visible" : "none");
      if (!on) { this.areaKey?.remove(); this.areaKey = null; return; }
      // Around an open country its regions are always visible, elsewhere they appear from zoom 4 on
      const a3 = kind === "c" ? id : kind === "r" ? this.areaCountry : null, near = 4;
      for (const l of ["area-r", "area-line-r"]) { m.setLayerZoomRange(l, a3 ? 0 : near, l === "area-r" ? 10.5 : 12); m.setFilter(l, a3 ? ["any", ["==", ["get", "a3"], a3], [">=", ["zoom"], near]] : null); }
      m.setLayerZoomRange("area-c", 0, near); m.setFilter("area-c", a3 ? ["!=", ["get", "a3"], a3] : null);
      // An open country stands out, its neighbours step back
      const own = strong => a3 ? ["case", ["==", ["get", "a3"], a3], strong, strong * .28] : strong;
      for (const l of ["area-c", "area-r"]) m.setPaintProperty(l, "fill-opacity", ["interpolate", ["linear"], ["zoom"], 5, own(.92), 8.5, own(.28), 10.5, 0]);
      m.setFilter("area-on", kind === "r" ? ["==", ["get", "id"], +id] : ["==", ["get", "id"], ""]);
      this.areaKey?.remove(); this.areaKey = el("div.area-key", choice, legend); this.root.append(this.areaKey); this.placeLabels();
    });
  }
  // How well each square fits what is searched for: { at: number of the square per cell, grey: 1 to 255, 0 for nothing }, null hides it
  fit(o, legend) {
    this.ready.then(() => {
      const m = this.map; fit = o; this.fitNo = (this.fitNo || 0) + 1;
      this.areaKey?.remove(); this.areaKey = null;
      const tiles = [`fit://${this.fitNo}/{z}/{x}/{y}`];
      if (!o) { if (m.getLayer("fit")) { m.removeLayer("fit"); m.removeSource("fit"); } return; }
      if (m.getSource("fit")) m.getSource("fit").setTiles(tiles);
      else { m.addSource("fit", { type: "raster", tiles, tileSize: 256, maxzoom: 7, attribution: "Site search: see the sources of each criterion" }); m.addLayer({ id: "fit", type: "raster", source: "fit", maxzoom: CLOSE, paint: { "raster-resampling": "nearest", "raster-fade-duration": 0, "raster-opacity": ["interpolate", ["linear"], ["zoom"], 6, .95, 8, .7, 9, .5, CLOSE, 0] } }, "names"); }
      const key = this.areaKey = el("div.area-key", legend); this.root.append(key); this.placeLabels();
      const seen = () => { if (!key.isConnected) m.off("zoom", seen); else if (key.hidden !== m.getZoom() >= CLOSE) { key.hidden = !key.hidden; this.placeLabels(); } };
      m.on("zoom", seen); seen();
    });
  }
  areaHot(id) { this.highlight(id); }
  // `side`: share of the map that stays free on the left, for the earlier image
  box([w, s, e, n], { side = 0, closest = 9, least = 0 } = {}) {
    const bar = !this.bar.hidden, to = this.map.cameraForBounds([[w, s], [e, n]], { padding: { top: bar ? 64 : 30, right: 30, left: 30 + side * this.root.clientWidth, bottom: this.root.clientHeight > 500 ? 120 : bar ? 66 : 30 }, maxZoom: closest });
    if (to) this.map.flyTo({ center: to.center, zoom: Math.max(least, to.zoom), duration: calm() ? 0 : 1100, essential: false });
  }
  areaAt(e) {
    if (!this.areaOn) return null;
    const f = this.map.queryRenderedFeatures(e.point, { layers: ["area-r", "area-c"] })[0];
    return f && this.map.getZoom() < 10 ? [f.source === "area-r" ? "r" : "c", f.properties.id] : null;
  }
  over(id) { if (id !== this.overId) { this.overId = id; this.on.over?.(id); } }
  // The one pointed at first, then strongest first. A label that would cover another one stays hidden
  placeLabels() {
    const k = this.areaKey, taken = k ? [[k.offsetLeft, k.offsetTop, k.offsetLeft + k.offsetWidth, k.offsetTop + k.offsetHeight]] : [], W = this.root.clientWidth, H = this.root.clientHeight;
    for (const l of [...this.labels].sort((a, b) => (b.f.id === this.hotId) - (a.f.id === this.hotId))) {
      l.classList.toggle("hot", l.f.id === this.hotId);
      const p = this.map.project([l.f.lon, l.f.lat]), w = l.w ??= l.offsetWidth, h = 24, r = 9 + l.f.score / 11;
      const left = p.x + r + w > W - 8, x = left ? p.x - r - w : p.x + r, y = p.y - h / 2, b = [x - 4, y - 3, x + w + 4, y + h + 3];
      const ok = !this.map.transform.isLocationOccluded?.({ lng: l.f.lon, lat: l.f.lat }) && p.x > 0 && p.y > 0 && p.x < W && p.y < H && x > 4 && y > 4 && y + h < H - 34 && !(x + w > W - 130 && y < 60) && !taken.some(t => b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1]);
      l.style.transform = `translate(${Math.round(x)}px,${Math.round(y)}px)`; l.classList.toggle("off", !ok);
      if (ok) taken.push(b, [p.x - 8, p.y - 8, p.x + 8, p.y + 8]);
    }
  }
  // Zoom at which a square of 2 × half km fits on the map
  whole(lat, half) { return Math.log2(40075 * Math.cos(lat * Math.PI / 180) * (Math.min(this.root.clientHeight, this.root.clientWidth) - 48) / (512 * 2 * half)); }
  fly(lon, lat, zoom) { this.map.flyTo({ center: [lon, lat], zoom, duration: calm() ? 0 : 1600, essential: false }); }
  world() { const { lng, lat } = this.map.getCenter(), z = this.worldZoom(); if (Math.abs(lng - 18) + Math.abs(lat - 24) + Math.abs(this.map.getZoom() - z) > .01) this.fly(18, 24, z); }
  mark(square, point) {
    this.ready.then(() => {
      const [lat, lon, half, wide = half] = square || [], dy = half / 110.57, dx = wide / (111.32 * Math.cos(lat * Math.PI / 180));
      this.put("box", square ? { type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [[[lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy], [lon - dx, lat + dy], [lon - dx, lat - dy]]] } } : EMPTY);
      this.put("point", point ? { type: "Feature", properties: {}, geometry: { type: "Point", coordinates: point } } : EMPTY);
    });
  }
  hits(e) {
    if (!this.map.getLayer("findings")) return [];
    const r = 7, layers = ["findings", "ports", "countries"].filter(l => this.map.getLayoutProperty(l, "visibility") !== "none");
    return this.map.queryRenderedFeatures([[e.point.x - r, e.point.y - r], [e.point.x + r, e.point.y + r]], { layers });
  }
  click(e) {
    const h = this.hits(e), f = h.find(x => x.layer.id === "findings"), p = h.find(x => x.layer.id === "ports"), at = e.lngLat.wrap();
    if (f) return this.on.select(f.properties.id);
    if (p) { const [lon, lat] = p.geometry.coordinates; return this.on.point(lat, lon, p.properties.name + " port"); }
    if (this.square?.open(at.lat, at.lng)) return;
    const area = this.areaAt(e); if (area) return this.on.select(area.join("/"));
    this.on.point(+at.lat.toFixed(5), +at.lng.toFixed(5), "");
  }
  hover(e) {
    const h = this.hits(e)[0]; this.map.getCanvas().style.cursor = h ? "pointer" : "";
    this.hint?.remove(); this.over(h?.layer.id === "findings" ? h.properties.id : null);
    const area = !h && this.areaAt(e), at = e.lngLat.wrap(), about = area ? this.areaHint?.(...area) : !h && this.square?.hint(at.lat, at.lng);
    if (about) { this.map.getCanvas().style.cursor = "pointer"; this.hint = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 14, maxWidth: "260px" }).setLngLat(e.lngLat).setDOMContent(about).addTo(this.map); }
    if (!h) return;
    const p = h.properties, f = h.layer.id === "findings" && this.findings.find(x => x.id === p.id), v = p[h.layer.id === "ports" ? "change" : this.metric];
    const { lng, lat } = e.lngLat, silent = !f && (h.layer.id === "ports" ? this.info.silent_areas.some(([w, s, x, n]) => lng >= w && lng <= x && lat >= s && lat <= n) : this.info.silent_countries.includes(p.name));
    const text = f ? el("div", el("b", f.name), el("div", f.headline)) : el("div", el("b", p.name), el("div", v == null || v === "null" ? "Too little traffic for a comparison" : `${fmt(+v, 0, true)}% ship signals against a year ago`), silent ? el("div", "Many ships here sail without a signal, so the real change is unknown.") : null);
    this.hint = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 14, maxWidth: "260px" }).setLngLat(e.lngLat).setDOMContent(text).addTo(this.map);
  }

  // --- Before and after ---
  tiles(map, id, t, before, opacity = 1) {
    for (const i of [id, id + "-far"]) { if (map.getLayer(i)) map.removeLayer(i); if (map.getSource(i)) map.removeSource(i); }
    if (!t) return;
    const name = t.source ? "Imagery: " + t.source : t.exact ? "Imagery: USDA NAIP" : t.url.includes("nasa") ? "NASA GIBS" : "Imagery: Esri Wayback";
    const add = (i, url, size, range) => {
      map.addSource(i, { ...raster(url, t.max || 18, name, size), minzoom: t.min || 0 });
      map.addLayer({ id: i, type: "raster", source: i, ...range, paint: { "raster-opacity": opacity } }, before && map.getLayer(before) ? before : undefined);
    };
    add(id, t.url, 256);
    // Some services have nothing for a view from far away (`min`). Tiles of half the size reach one level further out, see also reach()
    if (t.min) add(id + "-far", t.url.replace("@2x", "@1x"), 128, { maxzoom: t.min - 1.5 });
  }
  // Offers imagery of different years at this place. `from`: year to start with, null hides the bar. `until`: year to end with, otherwise the
  // latest image. `days`: see recent(), the first and the last one are compared. `rest`: where the divider comes to rest
  imagery(from, lon, lat, start_with = "world", { until, days = [], rest = .5 } = {}) {
    const no = this.imageryNo = (this.imageryNo || 0) + 1;
    this.stopSwipe(); this.bar.hidden = from == null; this.touched = false; this.fresh = true; this.rest = rest; this.barExtra.replaceChildren();
    if (from == null) return;
    const lists = { world: this.info.imagery, recent: recent(lat, days) }, label = v => v.name || (v.exact ? day(v.date) : v.date.slice(0, 4)), pick = (list, y) => Math.max(0, list.findLastIndex(v => +v.date.slice(0, 4) <= y));
    const a = el("select", { "aria-label": "Earlier image" }), b = el("select", { "aria-label": "Later image" }), kind = el("select", { "aria-label": "Image source" }, el("option", { value: "recent" }, "Satellite, up to date (10 m)"), el("option", { value: "world" }, "Aerial, sharp but older"));
    const button = el("button.primary", { type: "button", onclick: () => { this.waits = false; this.clearLayers(); start(); close.focus(); } }, "Compare before and after"), close = el("button.round", { type: "button", "aria-label": "Hide comparison", title: "Hide comparison", onclick: () => { this.stopSwipe(); button.focus(); } }, icon("close")), arrow = icon("chevron", "to"), note = el("p");
    kind.value = start_with;
    const NOTE = { recent: "Sentinel-2, 10 m per pixel. Current, but single buildings are only just visible.", world: "Years show when the map was published. The photo itself can be one to three years older.", naip: "Exact flight dates. US government imagery (NAIP).", cbers: "CBERS-4A, 2 m per pixel, exact dates. Years marked 10 m come from Sentinel-2." };
    const fill = () => {
      const list = lists[kind.value], own = kind.value === "recent", known = d => own && d ? list.findIndex(v => v.date === d) : -1, first = list.first ?? known(days[0]), last = known(days.at(-1));
      for (const [s, i] of [[a, first < 0 ? pick(list, from) : first], [b, last >= 0 ? last : own && until ? pick(list, until) : list.length - 1]]) { s.replaceChildren(...list.map((v, n) => el("option", { value: n }, label(v)))); s.value = i; }
    };
    const show = on => { this.bar.toggleAttribute("data-swipe", on); button.hidden = on; for (const x of [a, b, kind, note, close]) x.hidden = !on; arrow.toggleAttribute("hidden", !on); }, say = (text, wait = false) => { note.textContent = text; note.classList.toggle("wait", wait); };
    this.syncBar = () => show(!!this.swipe);
    const start = async () => {
      show(true);
      const mine = this.swipeNo = (this.swipeNo || 0) + 1, which = kind.value, list = lists[which]; say("Loading images", true);
      const late = () => mine !== this.swipeNo || no !== this.imageryNo;
      try {
        for (const s of [a, b]) list[s.value].load?.().catch(() => {});  // both at once, the service's answers are kept
        for (const s of [a, b]) for (let tries = 0; list[s.value].load; tries++) {
          const v = list[s.value]; v.url = await v.load();
          if (late()) return;
          if (s === b || v.known || tries > 3 || +s.value + 1 >= +b.value || await covers(v.url, lon, lat)) break;
          s.value = +s.value + 1;  // no clear image that year: take the next one
        }
      } catch { if (mine === this.swipeNo && no === this.imageryNo) { say("This image service is not responding right now. Choose another source."); } return; }
      if (mine !== this.swipeNo || no !== this.imageryNo) return;
      this.startSwipe(list[a.value], list[b.value], label);
      this.ready.then(() => this.secondReady).then(() => Promise.all([this.map, this.second].map(m => new Promise(r => { m.once("idle", r); m.triggerRepaint(); setTimeout(r, 25000); })))).then(() => { if (mine === this.swipeNo && no === this.imageryNo) { say(NOTE[which]); this.reveal(); } });
      setTimeout(() => { if (!late()) this.reveal(); }, 15000);
    };
    let chosen = false;
    a.onchange = b.onchange = () => { chosen = true; start(); }; kind.onchange = () => { chosen = true; fill(); start(); };
    this.bar.replaceChildren(el("div.controls", button, a, arrow, b, kind, close, this.barExtra), note, el("p.near", "Zoom in to see these images."));
    if (!lists.world.length) { kind.value = "recent"; kind.lastChild.remove(); }
    this.compare = start; fill();
    if (this.covered()) { show(false); this.waits = true; } else start();
    if (lat > 17 && lat < 50 && lon > -161 && lon < -65) naip(lon, lat).then(y => { if (no !== this.imageryNo || y.length < 2) return; lists.naip = y; kind.append(el("option", { value: "naip" }, "US aerial, exact dates")); }).catch(e => console.warn(e));
    if (lat > -57 && lat < 14 && lon > -83 && lon < -33) cbers(lon, lat).then(y => {
      if (no !== this.imageryNo || !y.length) return;
      lists.cbers = y; kind.append(el("option", { value: "cbers" }, "South America, sharp (2 m)"));
      if (chosen || this.touched || days.length || until) return;  // somebody is looking already, or the place comes with dates of its own
      kind.value = "cbers"; fill(); if (this.swipe) start();
    }).catch(e => console.warn(e));
  }
  startSwipe(a, b, label) {
    this.swipe = [a, b]; this.root.classList.add("swiping");
    if (this.fresh) { this.split(calm() ? this.rest : .84); this.root.classList.add("loading"); this.root.classList.toggle("arriving", !calm()); }  // nothing to compare yet, reveal() begins with the earlier image
    this.dateA.textContent = label(a); this.dateB.textContent = label(b); if (!this.map.isMoving()) this.reach();
    this.ready.then(() => {
      if (!this.swipe) return;
      this.tiles(this.map, "later", b, "countries", this.fresh ? 0 : 1);
      if (!this.second) {
        this.second = new maplibregl.Map({ container: this.before, interactive: false, attributionControl: false, center: this.map.getCenter(), zoom: this.map.getZoom(), maxZoom: 18, style: { version: 8, projection: { type: "globe" }, sources: {}, layers: [{ id: "ground", type: "background", paint: { "background-color": "#0d0e0f" } }] } });
        this.secondReady = new Promise(r => this.second.once("style.load", () => {
          const { sources, layers } = this.map.getStyle();
          for (const l of layers.filter(l => ABOVE.includes(l.id))) { if (!this.second.getSource(l.source)) this.second.addSource(l.source, sources[l.source]); this.second.addLayer(l); }
          r();
        }));
      }
      this.second.resize(); this.follow(); this.split(this.divider);
      this.secondReady.then(() => { if (this.swipe) this.tiles(this.second, "earlier", this.swipe[0], "names"); });
    });
  }
  // Once per place, as soon as both images are there: the earlier one appears, then the divider moves aside and shows what has become of it.
  // Taking hold of it ends the movement.
  reveal() {
    if (!this.fresh || !this.swipe) return;
    this.fresh = false; this.root.classList.remove("loading"); for (const i of ["later", "later-far"]) if (this.map.getLayer(i)) this.map.setPaintProperty(i, "raster-opacity", 1);
    const start = performance.now() + 600, from = this.divider, to = this.rest, no = this.imageryNo, arrived = () => this.root.classList.remove("arriving");
    if (calm() || document.hidden) { arrived(); return this.split(to); }
    const step = now => {
      if (!this.swipe || no !== this.imageryNo) return;
      const t = Math.min(1, Math.max(0, (now - start) / 1300)); if (t || this.touched) arrived();
      if (this.touched) return;
      this.split(from + (to - from) * (1 - (1 - t) ** 3)); if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  stopSwipe() { this.waits = false; this.root.classList.remove("arriving", "loading", "far"); this.swipe = null; this.swipeNo = (this.swipeNo || 0) + 1; this.root.classList.remove("swiping"); if (this.map.getLayer("later")) this.tiles(this.map, "later", null); this.syncBar?.(); }
  // Even further out there is nothing to compare
  reach() { this.root.classList.toggle("far", !!this.swipe && this.map.getZoom() < Math.max(...this.swipe.map(t => t.min || 0)) - 2.5); }
  follow() { if (this.swipe && this.second) this.second.jumpTo({ center: this.map.getCenter(), zoom: this.map.getZoom() }); }
  split(x) {
    this.divider = Math.min(.96, Math.max(.04, x)); const p = this.divider * 100;
    this.handle.style.left = p + "%"; this.handle.setAttribute("aria-valuenow", Math.round(p));
    this.before.style.clipPath = `inset(0 ${100 - p}% 0 0)`;
    this.dateA.style.right = `calc(${100 - p}% + 28px)`; this.dateB.style.left = `calc(${p}% + 28px)`;
  }

  // --- Coloured result images ---
  overlay(o) {
    this.ready.then(() => {
      const m = this.map;
      if (m.getLayer("result")) m.removeLayer("result"); if (m.getSource("result")) m.removeSource("result");
      this.legend.hidden = !o;
      if (!o) return;
      m.addSource("result", { type: "image", url: o.url, coordinates: o.corners });
      m.addLayer({ id: "result", type: "raster", source: "result", paint: { "raster-resampling": "nearest", "raster-fade-duration": 0, "raster-opacity": o.opacity ?? .9 } }, "names");
      this.legend.hidden = !o.legend;
      if (o.legend) this.legend.replaceChildren(el("b", o.title), ...o.legend.map(l => el("div", el("i", { style: `background:${l.color}` }), l.label, l.km2 != null ? el("span", `${fmt(l.km2, l.km2 < 10 ? 1 : 0)} km²`) : null)));
    });
  }

  // --- Extra layers ---
  // A satellite layer or another background would lie under the two images that are compared. So the last choice counts: with a layer on, the comparison
  // waits, also at the next places, and returns once the layer is off. Whoever starts the comparison takes the layer away.
  covered() { return !!this.map.getLayer("extra") || this.background !== "imagery"; }
  buildMenu() {
    const check = (id, name) => { const i = el("input", { type: "checkbox" }); i.checked = this.layers.has(id); i.onchange = () => { i.checked ? this.layers.add(id) : this.layers.delete(id); this.applyLayers(); }; return el("label.check", i, name); };
    const select = (name, options, value, change) => { const s = el("select", options.map(([v, n]) => el("option", { value: v }, n))); s.value = value; s.onchange = () => change(s.value); return el("label.field", el("span", name), s); };
    const year = el("input", { type: "range", min: 2015, max: this.overlayYear, value: this.overlayYear, "aria-label": "Year" }), yearText = el("span", String(this.overlayYear)), yearField = el("label.field", { hidden: true }, el("span", "Year ", yearText), year), about = el("p.quiet");
    const show = async () => {
      const o = OVERLAYS[this.overlayKind]; yearField.hidden = !o; about.textContent = o ? o.text + " Visible once you zoom in." : "";
      const no = this.overlayNo = (this.overlayNo || 0) + 1;
      let t = null;
      if (o) { const y = Math.max(o.since, this.overlayYear); try { t = { ...raster(`${PLANETARY}data/v1/mosaic/${await mosaic(o.collection, `${y}-05-01T00:00:00Z/${y}-09-30T23:59:59Z`, o.filter)}/tiles/WebMercatorQuad/{z}/{x}/{y}@2x.png?${o.tiles}`, 15, o.source), minzoom: 8 }; } catch { about.textContent = "The image service is not responding right now."; } }
      if (no !== this.overlayNo) return;
      if (this.map.getLayer("extra")) this.map.removeLayer("extra"); if (this.map.getSource("extra")) this.map.removeSource("extra");
      if (t) { this.map.addSource("extra", t); this.map.addLayer({ id: "extra", type: "raster", source: "extra", paint: { "raster-opacity": .85 } }, "countries"); }
      settle();
    };
    year.oninput = () => { yearText.textContent = year.value; }; year.onchange = () => { this.overlayYear = +year.value; show(); };
    const settle = () => {
      const on = this.covered(); shown.textContent = on ? ": " + (this.map.getLayer("extra") ? OVERLAYS[this.overlayKind].name : NASA[this.background]) : "";
      if (on && this.bar.hasAttribute("data-swipe")) { this.stopSwipe(); this.waits = true; } else if (!on && this.waits) this.compare();
    };
    const shown = el("span"), toggle = this.toggleMenu = on => { this.menu.toggleAttribute("data-on", on); button.setAttribute("aria-expanded", String(on)); };
    const button = el("button", { type: "button", "aria-expanded": "false", onclick: () => { toggle(true); this.menu.querySelector("input").focus({ preventScroll: true }); } }, icon("layers"), el("span", "Layers", shown));
    this.menu.addEventListener("keydown", e => { if (e.key === "Escape" && this.menu.hasAttribute("data-on")) { toggle(false); button.focus(); } });
    const background = select("Background", [["imagery", "Aerial images"], ...Object.keys(this.info.nasa).filter(k => this.info.nasa[k]?.days?.length).map(k => [k, NASA[k]])], "imagery", v => { const n = this.info.nasa[v]; this.background = v; this.tiles(this.map, "nasa", n ? { url: n.days.at(-1).url, max: n.max } : null, this.map.getLayer("extra") ? "extra" : "countries"); settle(); });
    const satellite = select("Satellite layer", [["", "None"], ...Object.entries(OVERLAYS).map(([k, o]) => [k, o.name])], "", v => { this.overlayKind = v; show(); });
    this.clearLayers = () => { for (const s of [background, satellite].map(l => l.lastChild)) if (s.selectedIndex) { s.selectedIndex = 0; s.onchange(); } };
    this.menu.append(button, el("div.sheet", { role: "group", "aria-label": "Layers" }, el("header", "Layers", el("button.round", { type: "button", "aria-label": "Close layers", onclick: () => { toggle(false); button.focus(); } }, icon("close"))),
      check("names", "Names and borders"), check("ports", "All ports, against a year ago"), check("routes", "Shipping routes"), check("countries", "Sea trade by country"),
      select("Trade shown", Object.entries(this.info.metrics), this.metric, v => { this.metric = v; this.map.setPaintProperty("countries", "fill-color", tradeColor(v, this.info.silent_countries)); this.layers.add("countries"); this.menu.querySelectorAll("input[type=checkbox]")[3].checked = true; this.applyLayers(); }),
      background, satellite, yearField, about,
      el("p.scale", el("span", "−40%"), el("i"), el("span", "+40%")), el("p.quiet", "Grey: many ships sail without a signal, change unknown.")));
    document.addEventListener("pointerdown", e => { if (!this.menu.contains(e.target)) toggle(false); });
  }
  applyLayers() { this.ready.then(() => { for (const m of [this.map, this.second]) for (const l of ["names", "ports", "routes", "countries"]) if (m?.getLayer(l)) m.setLayoutProperty(l, "visibility", this.layers.has(l) ? "visible" : "none"); }); }
}
