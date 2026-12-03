// Die interaktive Karte. Python schickt `data` (Ebenen, Kamera, Overlay), die Karte meldet Klicks als "auswahl" zurück.
const STATISCH = "/app/static/";
const BILDER = "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";
const NAMEN = "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}";
const ABDECKUNG = { nachtlicht: "Nachtlicht", no2: "Luftschadstoff NO₂", meer: "Meerestemperatur, Abweichung", tagesbild: "Tagesbild (mit Wolken)" };
// Beschriftungen der eng beieinander liegenden Meerengen in verschiedene Richtungen schieben
const ANKER = { chokepoint1: "right", chokepoint3: "bottom", chokepoint4: "right", chokepoint6: "left" };
const LEER = { type: "FeatureCollection", features: [] };

const prozent = v => typeof v === "number" ? (v > 0 ? "+" : "") + v.toFixed(0).replace("-", "−") + " %" : "keine Daten";
const deutsch = d => d.split("-").reverse().join(".");
const el = (tag, klasse, text) => { const e = document.createElement(tag); if (klasse) e.className = klasse; if (text != null) e.textContent = text; return e; };

function farbe(v) {
  if (typeof v !== "number") return "#73838f";
  return v <= -25 ? "#e0524f" : v <= -5 ? "#e79a94" : v < 5 ? "#d5d3cc" : v < 25 ? "#8fb6ea" : "#2f7fe0";
}
const farbAusdruck = feld => ["case", ["==", ["typeof", ["get", feld]], "number"],
  ["interpolate", ["linear"], ["get", feld], -40, "#e0524f", -10, "#e79a94", 0, "#d5d3cc", 10, "#8fb6ea", 40, "#2f7fe0"], "#73838f"];

// MapLibre nur einmal laden. Über fetch, weil Streamlit .js-Dateien nicht als Skript ausliefert.
function bibliothek() {
  window.__maplibre ??= (async () => {
    const [js, css] = await Promise.all(["maplibre-gl.js", "maplibre-gl.css"].map(async f => {
      const r = await fetch(STATISCH + "bibliothek/" + f);
      if (!r.ok) throw new Error(f + " " + r.status);
      return r.text();
    }));
    document.head.append(Object.assign(document.createElement("style"), { textContent: css }));
    await new Promise((ok, fehler) => {
      const s = document.createElement("script");
      s.src = URL.createObjectURL(new Blob([js], { type: "text/javascript" }));
      s.onload = ok; s.onerror = fehler;
      document.head.append(s);
    });
    return window.maplibregl;
  })();
  return window.__maplibre;
}

const raster = (url, max, quelle) => ({ type: "raster", tiles: [url], tileSize: 256, maxzoom: max, attribution: quelle });

class Karte {
  constructor(gl, rahmen, data, melden) {
    Object.assign(this, { gl, rahmen, data, melden, sichtbar: new Set(data.kamera.ebenen), metrik: data.kamera.metrik || "import",
      hintergrund: data.kamera.hintergrund || "satellit", marken: [], teiler: 0.5, vergleicht: false, art: "luftbild" });
    this.bauen();
    this.karte = new gl.Map({
      container: this.flaeche, center: data.kamera.mitte, zoom: data.kamera.zoom, minZoom: 0.8, maxZoom: 18, attributionControl: { compact: true },
      style: { version: 8, sources: { satellit: raster(BILDER, 18, "Luftbild: Esri, Maxar, Earthstar Geographics") }, layers: [
        { id: "grund", type: "background", paint: { "background-color": "#0c1a26" } },
        { id: "satellit", type: "raster", source: "satellit", paint: {
          "raster-brightness-max": ["interpolate", ["linear"], ["zoom"], 3, 0.6, 9, 1], "raster-saturation": ["interpolate", ["linear"], ["zoom"], 3, -0.35, 9, 0] } }] },
    });
    this.karte.addControl(new gl.NavigationControl({ visualizePitch: false }), "top-right");
    this.karte.addControl(new gl.GlobeControl(), "top-right");
    this.karte.addControl(new gl.ScaleControl({ unit: "metric" }), "bottom-right");
    this.karte.once("style.load", () => { this.bereit = true; this.ebenenAnlegen(); this.anwenden(); });
    this.karte.on("move", () => this.gleichziehen());
    this.karte.on("zoom", () => this.weite());
    this.karte.on("moveend", () => { this.naip.bewegt(); this.zusatz.bewegt(); });
    this.karte.on("click", e => this.klick(e));
    this.karte.on("mousemove", e => this.zeigen(e));
    this.karte.on("mouseout", () => this.hinweis?.remove());
    this.beobachter = new ResizeObserver(() => { this.karte.resize(); this.zweite?.resize(); this.teilen(this.teiler); });
    this.beobachter.observe(rahmen);
    this.weite();
  }

  weite() { this.rahmen.classList.toggle("k-weit", this.karte.getZoom() < 4); }

  // --- Bedienfelder ---
  bauen() {
    this.rahmen.replaceChildren();
    this.flaeche = el("div", "k-karte"); this.vorher = el("div", "k-karte k-vorher"); this.griff = el("div", "k-griff");
    Object.assign(this.griff, { tabIndex: 0 });
    for (const [k, v] of Object.entries({ role: "slider", "aria-label": "Grenze zwischen Vorher und Nachher", "aria-valuemin": 0, "aria-valuemax": 100 })) this.griff.setAttribute(k, v);
    this.datumA = el("div", "k-datum"); this.datumB = el("div", "k-datum");
    this.kasten = el("details", "k-kasten k-ebenen"); this.kasten.open = this.rahmen.clientWidth > 820;
    this.legende = el("div", "k-kasten k-legende");
    this.leiste = el("div", "k-kasten k-vergleich");
    this.naip = new Naip(this);
    this.rahmen.append(this.flaeche, this.vorher, this.griff, this.datumA, this.datumB, this.kasten, this.legende, this.leiste, this.naip.feld);

    this.kasten.append(el("summary", "", "Ebenen"));
    this.haken = {};
    for (const [id, name] of [["orte", "Meine Orte"], ["meerengen", "Meerengen"], ["haefen", "Häfen"], ["routen", "Schiffsrouten"], ["laender", "Länder"], ["acker", "Anbauregionen"], ["namen", "Namen und Grenzen"]]) {
      const l = el("label"), h = Object.assign(el("input"), { type: "checkbox" });
      h.onchange = () => { h.checked ? this.sichtbar.add(id) : this.sichtbar.delete(id); this.anwenden(); };
      this.haken[id] = h; l.append(h, name); this.kasten.append(l);
    }
    const feld = (text, werte, setzen) => {
      const l = el("label", "k-feld", text), s = el("select");
      for (const [w, n] of Object.entries(werte)) s.append(new Option(n, w));
      s.onchange = () => { setzen(s.value); this.anwenden(); };
      l.append(s); this.kasten.append(l); return s;
    };
    this.metrikWahl = feld("Länder färben nach", this.data.metriken, w => { this.metrik = w; this.sichtbar.add("laender"); });
    this.grundWahl = feld("Hintergrund", { satellit: "Luftbild", naip: "Luftbild USA mit Zeitschieber (NAIP)", ...Object.fromEntries(Object.keys(this.data.nasa).map(k => [k, ABDECKUNG[k]])) }, w => this.hintergrund = w);

    this.zusatz = new Zusatz(this, this.kasten);

    const l = el("label"); this.schalter = Object.assign(el("input"), { type: "checkbox" });
    l.append(this.schalter, "Vorher/Nachher"); this.leiste.append(l);
    const wahl = el("div", "k-wahl"); this.leiste.append(wahl);
    this.artWahl = el("select"); this.artWahl.setAttribute("aria-label", "Was vergleichen");
    this.reihen = { luftbild: this.data.luftbilder.map(v => ({ tag: v.datum, url: v.url, max: 18 })) };
    for (const [k, n] of Object.entries(this.data.nasa)) if (n.tage.length > 1) this.reihen[k] = n.tage.map(t => ({ ...t, max: n.max }));
    for (const k of Object.keys(this.reihen)) if (this.reihen[k].length > 1) this.artWahl.append(new Option(k === "luftbild" ? "Luftbild" : ABDECKUNG[k], k));
    this.reihen.naip = []; this.artWahl.append(new Option("Luftbild USA (NAIP)", "naip"));
    this.wahlA = el("select"); this.wahlB = el("select");
    this.wahlA.setAttribute("aria-label", "Datum vorher"); this.wahlB.setAttribute("aria-label", "Datum nachher");
    wahl.append(this.artWahl, this.wahlA, "und", this.wahlB);
    this.schalter.disabled = !this.artWahl.options.length;
    this.schalter.onchange = () => { this.vergleicht = this.schalter.checked; this.vergleichZeigen(); if (this.art === "naip") this.naip.suchen(); };
    this.artWahl.onchange = () => { this.art = this.artWahl.value; this.tageFuellen(); this.vergleichZeigen(); if (this.art === "naip") this.naip.suchen(); };
    this.wahlA.onchange = this.wahlB.onchange = () => this.vergleichZeigen();
    this.tageFuellen();

    const ziehen = e => this.teilen((e.clientX - this.rahmen.getBoundingClientRect().left) / this.rahmen.clientWidth);
    this.griff.onpointerdown = e => { this.griff.setPointerCapture(e.pointerId); this.griff.onpointermove = ziehen; };
    this.griff.onpointerup = this.griff.onpointercancel = () => { this.griff.onpointermove = null; };
    this.griff.onkeydown = e => { const d = { ArrowLeft: -0.03, ArrowRight: 0.03 }[e.key]; if (d) { e.preventDefault(); this.teilen(this.teiler + d); } };
  }

  tageFuellen() {
    const r = this.reihen[this.art] || [];
    for (const [s, i] of [[this.wahlA, 0], [this.wahlB, r.length - 1]]) { s.replaceChildren(...r.map((t, n) => new Option(deutsch(t.tag), n))); s.value = i; }
  }

  // NAIP-Jahre hängen vom Ort ab. Gewählte Jahre behalten, solange es sie hier gibt.
  naipGefunden(jahre) {
    const neu = jahre.map(j => ({ tag: j.tag, url: j.url, max: 18 })), alt = this.reihen.naip;
    if (neu.length === alt.length && neu.every((t, i) => t.tag === alt[i].tag && t.url === alt[i].url)) return;
    this.reihen.naip = neu;
    if (this.art !== "naip") return;
    const vorher = [this.wahlA, this.wahlB].map(s => alt[s.value]?.tag.slice(0, 4));
    this.tageFuellen();
    [this.wahlA, this.wahlB].forEach((s, n) => { const i = neu.findIndex(t => t.tag.slice(0, 4) === vorher[n]); if (i >= 0) s.value = i; });
    this.vergleichZeigen();
  }

  teilen(x) {
    this.teiler = Math.min(0.97, Math.max(0.03, x));
    const p = this.teiler * 100;
    this.griff.style.left = p + "%"; this.griff.setAttribute("aria-valuenow", Math.round(p));
    this.vorher.style.clipPath = `inset(0 ${100 - p}% 0 0)`;
    this.datumA.style.right = `calc(${100 - p}% + 26px)`; this.datumB.style.left = `calc(${p}% + 26px)`;
  }

  gleichziehen() {
    if (!this.vergleicht || !this.zweite) return;
    const k = this.karte;
    this.zweite.jumpTo({ center: k.getCenter(), zoom: k.getZoom(), bearing: k.getBearing(), pitch: k.getPitch() });
  }

  kachelEbene(karte, id, t, davor) {
    if (karte.getLayer(id)) karte.removeLayer(id);
    if (karte.getSource(id)) karte.removeSource(id);
    if (!t) return;
    karte.addSource(id, raster(t.url, t.max, t.url.includes("nasa") ? "NASA GIBS" : t.url.includes("collection=naip") ? "Luftbild: USDA NAIP" : "Esri Wayback"));
    karte.addLayer({ id, type: "raster", source: id }, davor && karte.getLayer(davor) ? davor : undefined);
  }

  vergleichZeigen() {
    if (!this.bereit) return;
    this.rahmen.classList.toggle("k-vergleicht", this.vergleicht);
    const r = this.reihen[this.art] || [], a = r[this.wahlA.value], b = r[this.wahlB.value];
    this.kachelEbene(this.karte, "nachher", this.vergleicht ? b : null, "laender");
    this.ebenenBeiVergleich();
    if (!this.vergleicht) return;
    this.datumA.textContent = a ? deutsch(a.tag) : this.art === "naip" ? "NAIP: in die USA heranzoomen" : ""; this.datumB.textContent = b ? deutsch(b.tag) : "";
    if (!this.zweite) {
      this.zweite = new this.gl.Map({ container: this.vorher, interactive: false, attributionControl: false, center: this.karte.getCenter(), zoom: this.karte.getZoom(), maxZoom: 18,
        style: { version: 8, sources: {}, layers: [{ id: "grund", type: "background", paint: { "background-color": "#0c1a26" } }] } });
      this.zweite.once("style.load", () => { this.zweiteBereit = true; this.vergleichZeigen(); });
    }
    this.zweite.resize(); this.teilen(this.teiler); this.gleichziehen();
    if (this.zweiteBereit) this.kachelEbene(this.zweite, "vorher", a);
  }

  // Beim Bildvergleich stören eingefärbte Flächen, deshalb so lange ausblenden
  ebenenBeiVergleich() { if (this.karte.getLayer("bild")) this.karte.setLayoutProperty("bild", "visibility", this.vergleicht ? "none" : "visible"); }

  // --- Ebenen ---
  ebenenAnlegen() {
    const k = this.karte, v = "?v=" + this.data.version;
    for (const n of ["laender", "routen", "haefen", "acker"]) k.addSource(n, { type: "geojson", data: this.data.ebenen.includes(n) ? STATISCH + "geo/" + n + ".geojson" + v : LEER });
    k.addSource("gebiet", { type: "geojson", data: LEER });
    k.addSource("namen", raster(NAMEN, 18, "Namen: Esri"));
    k.addSource("auswahl", { type: "geojson", data: LEER });
    k.addLayer({ id: "laender", type: "fill", source: "laender", maxzoom: 7, paint: { "fill-opacity": ["interpolate", ["linear"], ["zoom"], 4, 0.55, 7, 0], "fill-color": farbAusdruck(this.metrik) } });
    k.addLayer({ id: "laender-rand", type: "line", source: "laender", maxzoom: 7, paint: { "line-color": "#0c1a26", "line-width": 0.8, "line-opacity": 0.7 } });
    k.addLayer({ id: "gebiet", type: "line", source: "gebiet", paint: { "line-color": "#ffffff", "line-width": 2 } });
    k.addLayer({ id: "routen", type: "line", source: "routen", maxzoom: 9, paint: { "line-color": "#a9d4ee", "line-width": ["interpolate", ["linear"], ["zoom"], 1, 0.5, 6, 1.5], "line-opacity": 0.45 } });
    k.addLayer({ id: "namen", type: "raster", source: "namen" });
    k.addLayer({ id: "haefen", type: "circle", source: "haefen", paint: {
      "circle-color": farbAusdruck("aenderung"), "circle-stroke-color": "#0c1a26", "circle-stroke-width": 1,
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, ["interpolate", ["linear"], ["sqrt", ["get", "jetzt"]], 8, 2, 50, 8], 8, ["interpolate", ["linear"], ["sqrt", ["get", "jetzt"]], 8, 6, 50, 22]] } });
    k.addLayer({ id: "acker", type: "circle", source: "acker", paint: {
      "circle-color": ["case", ["==", ["typeof", ["get", "farbe"]], "number"], ["interpolate", ["linear"], ["get", "farbe"], -40, "#c2703a", -10, "#dfb58c", 0, "#d5d3cc", 10, "#9cc98f", 40, "#2f8f45"], "#73838f"],
      "circle-stroke-color": "#0c1a26", "circle-stroke-width": 1.5, "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, 9, 6, 20] } });
    k.addLayer({ id: "auswahl", type: "circle", source: "auswahl", paint: { "circle-radius": 13, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": "#fff", "circle-stroke-width": 2 } });
  }

  marke(lon, lat, klasse, klick, anker) {
    const m = el(klick ? "button" : "div", "k-marke " + klasse);
    if (klick) m.onclick = e => { e.stopPropagation(); klick(); };
    this.marken.push(new this.gl.Marker({ element: m, anchor: anker || (klasse === "k-beleg" ? "bottom-left" : "center") }).setLngLat([lon, lat]).addTo(this.karte));
    return m;
  }

  markenZeichnen() {
    this.marken.forEach(m => m.remove()); this.marken = [];
    const a = this.data.auswahl || {};
    if (this.sichtbar.has("meerengen")) for (const p of this.data.meerengen) {
      const m = this.marke(p.lon, p.lat, a.art === "meerenge" && a.id === p.id ? "k-aktiv" : "", () => this.melden({ art: "meerenge", id: p.id }), ANKER[p.id]);
      const punkt = el("i"); punkt.style.background = farbe(p.aenderung);
      m.append(punkt, el("span", "", p.name), el("b", "", prozent(p.aenderung)));
    }
    if (this.sichtbar.has("orte")) for (const p of this.data.orte) {
      const m = this.marke(p.lon, p.lat, "k-ort" + (a.art === "ort" && a.id === p.name ? " k-aktiv" : ""), () => this.melden({ art: "ort", id: p.name }));
      m.title = p.name; m.setAttribute("aria-label", p.name); m.append(el("i"), el("span", "", p.name));
    }
    for (const b of this.data.belege) { const m = this.marke(b.lon, b.lat, "k-beleg"); m.append(el("span", "", b.titel), el("b", "", b.wert)); }
  }

  legendeZeichnen() {
    this.legende.replaceChildren();
    const l = this.legende, s = this.sichtbar, zeile = t => l.append(el("div", "", t));
    if (this.data.overlay?.farben) for (const [f, n] of this.data.overlay.farben) { const z = el("div"), q = el("span", "k-farbe"); q.style.background = f; z.append(q, n); l.append(z); }
    else if (s.has("laender") || s.has("haefen") || s.has("meerengen")) {
      if (s.has("laender")) zeile("Länder: " + this.data.metriken[this.metrik] + " zum Vorjahr");
      if (s.has("haefen")) zeile("Häfen: Schiffe zum Vorjahr");
      if (s.has("meerengen")) zeile("Meerengen: Schiffe gegen 2023");
      l.append(el("div", "k-skala")); const e = el("div", "k-enden"); e.append(el("span", "", "−40 %"), el("span", "", "0"), el("span", "", "+40 %")); l.append(e);
    }
    if (s.has("acker") && !this.data.overlay?.farben) {
      zeile("Anbauregionen: Pflanzenzustand gegen die letzten 20 Jahre");
      l.append(el("div", "k-skala k-acker")); const e = el("div", "k-enden"); e.append(el("span", "", "schwach"), el("span", "", "mittel"), el("span", "", "gut")); l.append(e);
    }
    const n = this.data.nasa[this.hintergrund];
    if (n) zeile(ABDECKUNG[this.hintergrund] + ", " + deutsch(n.tage.at(-1).tag) +
      ({ no2: ". Dunkelrot: viel Abgas. Lücken sind Wolken", meer: ". Rot und gelb: wärmer als üblich", nachtlicht: ". Heller: mehr Licht" }[this.hintergrund] || ""));
  }

  anwenden() {
    for (const [id, h] of Object.entries(this.haken)) h.checked = this.sichtbar.has(id);
    this.metrikWahl.value = this.metrik; this.grundWahl.value = this.hintergrund;
    if (!this.bereit) return;
    const k = this.karte, sicht = (id, an) => k.setLayoutProperty(id, "visibility", an ? "visible" : "none");
    for (const id of ["routen", "haefen", "namen", "laender", "acker"]) sicht(id, this.sichtbar.has(id));
    sicht("laender-rand", this.sichtbar.has("laender"));
    k.setPaintProperty("laender", "fill-color", farbAusdruck(this.metrik));
    if (this.hintergrund !== this.gezeigterGrund) {
      const n = this.data.nasa[this.hintergrund];
      this.kachelEbene(k, "nasa", n ? { ...n.tage.at(-1), max: n.max } : null, k.getLayer("nachher") ? "nachher" : "laender");
      this.gezeigterGrund = this.hintergrund;
    }
    this.naip.an(this.hintergrund === "naip");
    k.getSource("gebiet").setData(this.data.gebiet || LEER);
    const p = this.data.punkt;
    k.getSource("auswahl").setData(p ? { type: "Feature", properties: {}, geometry: { type: "Point", coordinates: p } } : LEER);
    this.overlay(); this.markenZeichnen(); this.legendeZeichnen();
  }

  overlay() {
    const o = this.data.overlay, k = this.karte, schluessel = o ? o.url : "";
    if (schluessel === this.gezeigtesOverlay) return;
    if (k.getLayer("bild")) k.removeLayer("bild");
    if (k.getSource("bild")) k.removeSource("bild");
    if (o) {
      k.addSource("bild", { type: "image", url: STATISCH + o.url, coordinates: o.ecken });
      k.addLayer({ id: "bild", type: "raster", source: "bild", paint: { "raster-resampling": "nearest", "raster-fade-duration": 0, "raster-opacity": o.farben ? 0.8 : 1 } }, "namen");
    }
    this.gezeigtesOverlay = schluessel;
    this.ebenenBeiVergleich();
  }

  neu(data, melden) {
    const alt = this.data; this.data = data; this.melden = melden;
    if (data.version !== alt.version && this.bereit) for (const n of ["laender", "routen", "haefen", "acker"]) if (data.ebenen.includes(n)) this.karte.getSource(n).setData(STATISCH + "geo/" + n + ".geojson?v=" + data.version);
    if (data.kamera.nr !== alt.kamera.nr) {
      const c = data.kamera;
      if (c.ebenen) this.sichtbar = new Set(c.ebenen);
      if (c.metrik) this.metrik = c.metrik;
      if (c.hintergrund) this.hintergrund = c.hintergrund;
      if (c.mitte) this.karte.flyTo({ center: c.mitte, zoom: c.zoom, duration: matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 1800 });
    }
    this.anwenden();
  }

  // --- Maus ---
  treffer(e) {
    const ebenen = ["acker", "haefen", "laender"].filter(l => this.bereit && this.sichtbar.has(l)), r = 6;
    return ebenen.length ? this.karte.queryRenderedFeatures([[e.point.x - r, e.point.y - r], [e.point.x + r, e.point.y + r]], { layers: ebenen }) : [];
  }
  klick(e) {
    const f = this.treffer(e), hafen = f.find(x => x.layer.id === "haefen"), ort = e.lngLat.wrap();
    const acker = f.find(x => x.layer.id === "acker");
    if (acker) return this.melden({ art: "acker", id: acker.properties.id });
    if (hafen) return this.melden({ art: "hafen", id: hafen.properties.id });
    const land = this.karte.getZoom() < 5 && this.karte.queryRenderedFeatures(e.point, { layers: ["laender"] })[0];
    if (land) return this.melden({ art: "land", id: land.properties.id });
    this.melden({ art: "punkt", lon: +ort.lng.toFixed(5), lat: +ort.lat.toFixed(5) });
  }
  zeigen(e) {
    const f = this.treffer(e)[0];
    this.karte.getCanvas().style.cursor = f ? "pointer" : "crosshair";
    this.hinweis?.remove();
    if (!f || (f.layer.id === "laender" && this.karte.getZoom() >= 5)) return;
    if (f.layer.id === "acker") { const r = f.properties.vhi_rang; this.hinweis = new this.gl.Popup({ closeButton: false, closeOnClick: false, offset: 10 }).setLngLat(e.lngLat).setText(`${f.properties.name}: Rang ${r ?? "?"} von 100${f.properties.saison ? "" : ", außerhalb der Saison"}`).addTo(this.karte); return; }
    const wert = f.properties[f.layer.id === "haefen" ? "aenderung" : this.metrik];
    this.hinweis = new this.gl.Popup({ closeButton: false, closeOnClick: false, offset: 10 }).setLngLat(e.lngLat).setText(`${f.properties.name}: ${prozent(wert)}`).addTo(this.karte);
  }

  weg() { this.beobachter.disconnect(); this.karte.remove(); this.zweite?.remove(); }
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const rahmen = parentElement.querySelector(".k-rahmen"), melden = wert => setTriggerValue("auswahl", wert);
  rahmen.__offen = true;
  if (rahmen.__karte) rahmen.__karte.neu(data, melden);
  else {
    rahmen.__neueste = { data, melden };
    rahmen.__laedt ??= bibliothek().then(gl => {
      if (rahmen.isConnected) rahmen.__karte = new Karte(gl, rahmen, rahmen.__neueste.data, rahmen.__neueste.melden);
    }).catch(f => { console.error(f); rahmen.replaceChildren(el("div", "k-fehler", "Die Karte konnte nicht geladen werden. Seite neu laden. Details stehen in der Browser-Konsole.")); });
  }
  return () => { // Streamlit ruft das auch bei bloßen Aktualisierungen auf. Erst abräumen, wenn die Karte wirklich weg ist.
    rahmen.__offen = false;
    setTimeout(() => { if (!rahmen.__offen && !rahmen.isConnected) { rahmen.__karte?.weg(); rahmen.__karte = null; } }, 500);
  };
}
