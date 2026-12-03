// NAIP aerial imagery of the US (USDA, public domain, 0.3 to 1 m, from 2010) with a time slider.
// The source is Microsoft's Planetary Computer, no account. Only what is currently visible on the map is loaded.
// Each state is flown every 2 to 3 years, so the map asks which years exist at its centre.
const NAIP_API = "https://planetarycomputer.microsoft.com/api/";
const NAIP_FROM_ZOOM = 11;
const NAIP_COLORS = { natural: "1,2,3", infrared: "4,1,2" };
const naipDirectory = new Map();  // year -> { since, promise }. The service forgets the identifier after a day.

async function naipRequest(path, payload) {
  const r = await fetch(NAIP_API + path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(payload) });
  if (!r.ok) throw new Error("NAIP " + r.status);
  return r.json();
}

// Tile address for a whole year
function naipTiles(year, colors = "natural") {
  let e = naipDirectory.get(year);
  if (!e || Date.now() - e.since > 12 * 3600e3) {
    e = { since: Date.now(), promise: naipRequest("data/v1/mosaic/register", { collections: ["naip"], datetime: `${year}-01-01T00:00:00Z/${year}-12-31T23:59:59Z`, "filter-lang": "cql2-json" }).then(d => d.searchid) };
    naipDirectory.set(year, e);
    e.promise.catch(() => naipDirectory.delete(year));
  }
  return e.promise.then(id => `${NAIP_API}data/v1/mosaic/${id}/tiles/WebMercatorQuad/{z}/{x}/{y}@2x.jpg?collection=naip&assets=image&asset_bidx=image%7C${NAIP_COLORS[colors]}`);
}

// Which years exist at this point? Oldest first: [{ year, day, meter }]
async function naipYears(lon, lat) {
  const d = await naipRequest("stac/v1/search", { collections: ["naip"], intersects: { type: "Point", coordinates: [lon, lat] }, limit: 100,
    fields: { include: ["properties.datetime", "properties.gsd"], exclude: ["assets", "links"] } });
  const je = new Map();
  for (const f of d.features) {
    const day = f.properties.datetime.slice(0, 10), year = +day.slice(0, 4);
    if (!je.has(year) || je.get(year).day < day) je.set(year, { year, day, meter: f.properties.gsd });
  }
  return [...je.values()].sort((a, b) => a.year - b.year);
}

// Controls and map layers. `map` is the map from area_map.js.
class Naip {
  constructor(main) {
    Object.assign(this, { main, years: [], wanted: null, colors: "natural", layers: new Set(), requestNo: 0, active: false });
    this.field = el("div", "k-box k-naip");
    this.header = el("div", "k-naip-header"); this.title = el("b"); this.info = el("span"); this.header.append(this.title, this.info);
    this.slider = Object.assign(el("input"), { type: "range", min: 0, step: 1 }); this.slider.setAttribute("aria-label", "Capture year");
    this.slider.oninput = () => { this.wanted = this.years[this.slider.value].year; this.show(); };
    this.ticks = el("div", "k-naip-years");
    const l = el("label"), h = Object.assign(el("input"), { type: "checkbox" });
    h.onchange = () => { this.colors = h.checked ? "infrared" : "natural"; this.clear(); this.show(); };
    l.append(h, "Infrared (plants red, buildings and asphalt grey)");
    this.parts = [this.slider, this.ticks, l];
    this.field.append(this.header, ...this.parts);
  }

  an(active) {
    const update = active && !this.active;
    this.active = active;
    this.field.classList.toggle("k-on", active);
    if (!active) this.clear();
    if (update) this.search();
  }

  report(text) { this.title.textContent = text; this.info.textContent = ""; for (const t of this.parts) t.hidden = true; }

  // After every map movement: fetch the years for the new centre
  moved() { clearTimeout(this.timer); this.timer = setTimeout(() => this.search(), 300); }

  async search() {
    const k = this.main.map, comparison = this.main.comparing && this.main.kind === "naip";
    if (!this.active && !comparison) return;
    if (k.getZoom() < NAIP_FROM_ZOOM) { this.requestNo++; this.years = []; this.clear(); this.report("NAIP: zoom in closer on a place in the US"); return; }
    const m = k.getCenter().wrap(), no = ++this.requestNo;
    if (!this.years.length) this.report("NAIP: looking for images");
    let years;
    try {
      years = await naipYears(m.lng, m.lat);
      for (const j of years) j.url = await naipTiles(j.year);
    } catch (f) {
      console.error(f);
      if (no === this.requestNo) { this.years = []; this.clear(); this.report("NAIP: the image service is not responding right now"); }
      return;
    }
    if (no !== this.requestNo) return;  // the map has moved on in the meantime
    this.years = years;
    this.main.naipFound(years);
    if (!this.active) return;
    if (!years.length) { this.clear(); this.report("NAIP: no images here (US only, without Alaska)"); return; }
    for (const t of this.parts) t.hidden = false;
    this.slider.max = years.length - 1; this.slider.disabled = years.length < 2;
    this.ticks.replaceChildren(...years.map(j => el("span", "", "’" + String(j.year).slice(2))));
    this.show();
  }

  // The requested year or, if it is missing here, the closest one
  async show() {
    if (!this.active || !this.years.length) return;
    const target = this.wanted ?? Infinity, distance = j => Math.abs(j.year - Math.min(target, 9999));
    const i = this.years.reduce((b, j, n) => distance(j) < distance(this.years[b]) ? n : b, 0), j = this.years[i];
    this.slider.value = i; this.slider.setAttribute("aria-valuetext", j.year);
    this.title.textContent = "NAIP " + j.year;
    this.info.textContent = `${readable(j.day)}, ${j.meter} m per pixel`;
    [...this.ticks.children].forEach((s, n) => s.classList.toggle("k-active", n === i));
    const id = "naip-" + j.year, no = (this.image = (this.image || 0) + 1);
    const url = await naipTiles(j.year, this.colors).catch(() => null), k = this.main.map;
    if (!url || no !== this.image || !this.active) return;
    const beforeId = k.getLayer("after") ? "after" : "countries";
    if (!k.getLayer(id)) {
      k.addSource(id, { ...raster(url, 18, "Imagery: USDA NAIP"), minzoom: NAIP_FROM_ZOOM });
      k.addLayer({ id, type: "raster", source: id, paint: { "raster-fade-duration": 150 } }, beforeId);
      this.layers.add(id);
    } else { k.setLayoutProperty(id, "visibility", "visible"); k.moveLayer(id, beforeId); }
    // The old year stays underneath until the new one has loaded, so nothing flickers.
    k.once("idle", () => { if (no === this.image) for (const e of this.layers) if (e !== id && k.getLayer(e)) k.setLayoutProperty(e, "visibility", "none"); });
  }

  clear() {
    this.image = (this.image || 0) + 1;
    const k = this.main.map;
    for (const id of this.layers) { if (k.getLayer(id)) k.removeLayer(id); if (k.getSource(id)) k.removeSource(id); }
    this.layers.clear();
  }
}

