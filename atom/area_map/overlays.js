// Overlays that lie on top of any background with adjustable opacity: radar (Sentinel-1) and heat (Landsat 8/9).
// Same service as for NAIP (Planetary Computer, no account), only the visible area is loaded.
const OVERLAYS = {
  radar: { name: "Radar (Sentinel-1)", since: 2015, zoom: 8, collection: "sentinel-1-rtc", source: "Radar: Copernicus Sentinel-1",
    tiles: "collection=sentinel-1-rtc&assets=vv&rescale=0,0.45&colormap_name=gray&nodata=-32768",
    text: "Bright: buildings, metal, ships. Dark: water and smooth surfaces. Also sees through clouds." },
  heat: { name: "Heat (Landsat)", since: 2013, zoom: 8, collection: "landsat-c2-l2", source: "Heat: USGS Landsat",
    filter: { op: "and", args: [{ op: "<", args: [{ property: "eo:cloud_cover" }, 10] }, { op: "in", args: [{ property: "platform" }, ["landsat-8", "landsat-9"]] }] },
    tiles: "collection=landsat-c2-l2&assets=lwir11&rescale=39200,52400&colormap_name=inferno&nodata=0",
    text: "Surface on a summer morning, 10 °C (dark) to 55 °C (bright). Mainly shows sun on roofs and asphalt, only rarely waste heat." },
};

class Overlay {
  constructor(main, box) {
    Object.assign(this, { main, kind: "", year: new Date().getFullYear(), idents: new Map(), no: 0 });
    const field = (text, e) => { const l = el("label", "k-field", text); l.append(e); box.append(l); return l; };
    this.choice = el("select"); this.choice.append(new Option("none", ""), ...Object.entries(OVERLAYS).map(([k, z]) => new Option(z.name, k)));
    this.choice.onchange = () => { this.kind = this.choice.value; this.show(); };
    field("Overlay", this.choice);
    const makeSlider = values => Object.assign(el("input"), { type: "range", ...values });
    this.yearSlider = makeSlider({ min: 2013, max: this.year, step: 1, value: this.year }); this.yearSlider.setAttribute("aria-label", "Overlay year");
    this.yearSlider.oninput = () => { this.year = +this.yearSlider.value; this.yearLabel.firstChild.data = "Year: " + this.year; };
    this.yearSlider.onchange = () => this.show();
    this.yearLabel = field("Year: " + this.year, this.yearSlider);
    this.opacitySlider = makeSlider({ min: 10, max: 100, value: 75 }); this.opacitySlider.setAttribute("aria-label", "Overlay opacity");
    this.opacitySlider.oninput = () => { if (main.map.getLayer("overlayPanel")) main.map.setPaintProperty("overlayPanel", "raster-opacity", this.opacitySlider.value / 100); };
    this.opacityLabel = field("Opacity", this.opacitySlider);
    this.hint = el("div", "k-overlay-text"); box.append(this.hint);
    this.parts = [this.yearLabel, this.opacityLabel, this.hint]; this.parts.forEach(t => t.hidden = true);
  }

  // Summer of the respective hemisphere, the season hardly matters for radar
  timespan() {
    const south = this.main.map.getCenter().lat < -15, j = this.year;
    return south ? `${j - 1}-11-01T00:00:00Z/${j}-03-31T23:59:59Z` : `${j}-05-01T00:00:00Z/${j}-09-30T23:59:59Z`;
  }

  async address() {
    const z = OVERLAYS[this.kind], range = this.timespan(), s = this.kind + range;
    let e = this.idents.get(s);
    if (!e || Date.now() - e.since > 12 * 3600e3) {
      e = { since: Date.now(), promise: naipRequest("data/v1/mosaic/register", { collections: [z.collection], datetime: range, "filter-lang": "cql2-json", ...(z.filter ? { filter: z.filter } : {}) }).then(d => d.searchid) };
      this.idents.set(s, e); e.promise.catch(() => this.idents.delete(s));
    }
    return `${NAIP_API}data/v1/mosaic/${await e.promise}/tiles/WebMercatorQuad/{z}/{x}/{y}@2x.png?${z.tiles}`;
  }

  moved() { // Another summer applies when the hemisphere changes, and the hint disappears when zooming in
    if (this.kind && this.shown !== this.kind + this.timespan()) this.show();
    if (this.kind) this.updateText();
  }

  updateText() { const z = OVERLAYS[this.kind]; this.hint.textContent = this.failed ? "The image service is not responding right now." : this.main.map.getZoom() < z.zoom ? "Zoom in closer to see this layer." : z.text; }

  async show() {
    const k = this.main.map, no = ++this.no, z = OVERLAYS[this.kind];
    this.parts.forEach(t => t.hidden = !z);
    const destroy = () => { if (k.getLayer("overlayPanel")) k.removeLayer("overlayPanel"); if (k.getSource("overlayPanel")) k.removeSource("overlayPanel"); };
    if (!z) { destroy(); this.shown = ""; return; }
    this.yearSlider.min = z.since; this.year = Math.max(this.year, z.since); this.yearSlider.value = this.year; this.yearLabel.firstChild.data = "Year: " + this.year;
    this.shown = this.kind + this.timespan();
    let url = null;
    try { url = await this.address(); this.failed = false; } catch (f) { console.error(f); this.failed = true; }
    if (no !== this.no) return;
    destroy(); this.updateText();
    if (!url) return;
    k.addSource("overlayPanel", { ...raster(url, 15, z.source), minzoom: z.zoom });
    k.addLayer({ id: "overlayPanel", type: "raster", source: "overlayPanel", paint: { "raster-opacity": this.opacitySlider.value / 100 } }, "countries");
  }
}

