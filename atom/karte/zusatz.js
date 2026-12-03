// Zusatzebenen, die sich mit einstellbarer Deckkraft über jeden Hintergrund legen: Radar (Sentinel-1) und Wärme (Landsat 8/9).
// Gleicher Dienst wie bei NAIP (Planetary Computer, ohne Konto), geladen wird nur der sichtbare Ausschnitt.
const ZUSATZ = {
  radar: { name: "Radar (Sentinel-1)", ab: 2015, zoom: 8, sammlung: "sentinel-1-rtc", quelle: "Radar: Copernicus Sentinel-1",
    kacheln: "collection=sentinel-1-rtc&assets=vv&rescale=0,0.45&colormap_name=gray&nodata=-32768",
    text: "Hell: Gebäude, Metall, Schiffe. Dunkel: Wasser und glatte Flächen. Sieht auch durch Wolken." },
  waerme: { name: "Wärme (Landsat)", ab: 2013, zoom: 8, sammlung: "landsat-c2-l2", quelle: "Wärme: USGS Landsat",
    filter: { op: "and", args: [{ op: "<", args: [{ property: "eo:cloud_cover" }, 10] }, { op: "in", args: [{ property: "platform" }, ["landsat-8", "landsat-9"]] }] },
    kacheln: "collection=landsat-c2-l2&assets=lwir11&rescale=39200,52400&colormap_name=inferno&nodata=0",
    text: "Oberfläche am Vormittag im Sommer, 10 °C (dunkel) bis 55 °C (hell). Zeigt vor allem Sonne auf Dächern und Asphalt, nur selten Abwärme." },
};

class Zusatz {
  constructor(haupt, kasten) {
    Object.assign(this, { haupt, art: "", jahr: new Date().getFullYear(), kennungen: new Map(), nr: 0 });
    const feld = (text, e) => { const l = el("label", "k-feld", text); l.append(e); kasten.append(l); return l; };
    this.wahl = el("select"); this.wahl.append(new Option("keine", ""), ...Object.entries(ZUSATZ).map(([k, z]) => new Option(z.name, k)));
    this.wahl.onchange = () => { this.art = this.wahl.value; this.zeigen(); };
    feld("Zusatzebene", this.wahl);
    const regler = werte => Object.assign(el("input"), { type: "range", ...werte });
    this.zeit = regler({ min: 2013, max: this.jahr, step: 1, value: this.jahr }); this.zeit.setAttribute("aria-label", "Jahr der Zusatzebene");
    this.zeit.oninput = () => { this.jahr = +this.zeit.value; this.zeitText.firstChild.data = "Jahr: " + this.jahr; };
    this.zeit.onchange = () => this.zeigen();
    this.zeitText = feld("Jahr: " + this.jahr, this.zeit);
    this.deckung = regler({ min: 10, max: 100, value: 75 }); this.deckung.setAttribute("aria-label", "Deckkraft der Zusatzebene");
    this.deckung.oninput = () => { if (haupt.karte.getLayer("zusatz")) haupt.karte.setPaintProperty("zusatz", "raster-opacity", this.deckung.value / 100); };
    this.deckText = feld("Deckkraft", this.deckung);
    this.hinweis = el("div", "k-zusatz-text"); kasten.append(this.hinweis);
    this.teile = [this.zeitText, this.deckText, this.hinweis]; this.teile.forEach(t => t.hidden = true);
  }

  // Sommer der jeweiligen Erdhälfte, im Radar spielt die Jahreszeit kaum eine Rolle
  zeitraum() {
    const sued = this.haupt.karte.getCenter().lat < -15, j = this.jahr;
    return sued ? `${j - 1}-11-01T00:00:00Z/${j}-03-31T23:59:59Z` : `${j}-05-01T00:00:00Z/${j}-09-30T23:59:59Z`;
  }

  async adresse() {
    const z = ZUSATZ[this.art], zeit = this.zeitraum(), s = this.art + zeit;
    let e = this.kennungen.get(s);
    if (!e || Date.now() - e.ab > 12 * 3600e3) {
      e = { ab: Date.now(), versprechen: naipAnfrage("data/v1/mosaic/register", { collections: [z.sammlung], datetime: zeit, "filter-lang": "cql2-json", ...(z.filter ? { filter: z.filter } : {}) }).then(d => d.searchid) };
      this.kennungen.set(s, e); e.versprechen.catch(() => this.kennungen.delete(s));
    }
    return `${NAIP_API}data/v1/mosaic/${await e.versprechen}/tiles/WebMercatorQuad/{z}/{x}/{y}@2x.png?${z.kacheln}`;
  }

  bewegt() { // Beim Wechsel der Erdhälfte gilt ein anderer Sommer, beim Heranzoomen verschwindet der Hinweis
    if (this.art && this.gezeigt !== this.art + this.zeitraum()) this.zeigen();
    if (this.art) this.texten();
  }

  texten() { const z = ZUSATZ[this.art]; this.hinweis.textContent = this.fehler ? "Der Bilddienst antwortet gerade nicht." : this.haupt.karte.getZoom() < z.zoom ? "Näher heranzoomen, um die Ebene zu sehen." : z.text; }

  async zeigen() {
    const k = this.haupt.karte, nr = ++this.nr, z = ZUSATZ[this.art];
    this.teile.forEach(t => t.hidden = !z);
    const weg = () => { if (k.getLayer("zusatz")) k.removeLayer("zusatz"); if (k.getSource("zusatz")) k.removeSource("zusatz"); };
    if (!z) { weg(); this.gezeigt = ""; return; }
    this.zeit.min = z.ab; this.jahr = Math.max(this.jahr, z.ab); this.zeit.value = this.jahr; this.zeitText.firstChild.data = "Jahr: " + this.jahr;
    this.gezeigt = this.art + this.zeitraum();
    let url = null;
    try { url = await this.adresse(); this.fehler = false; } catch (f) { console.error(f); this.fehler = true; }
    if (nr !== this.nr) return;
    weg(); this.texten();
    if (!url) return;
    k.addSource("zusatz", { ...raster(url, 15, z.quelle), minzoom: z.zoom });
    k.addLayer({ id: "zusatz", type: "raster", source: "zusatz", paint: { "raster-opacity": this.deckung.value / 100 } }, "laender");
  }
}

