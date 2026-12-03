// NAIP-Luftbilder der USA (USDA, gemeinfrei, 0,3 bis 1 m, ab 2010) mit Zeitschieber.
// Quelle ist der Planetary Computer von Microsoft, ohne Konto. Geladen wird nur, was gerade auf der Karte zu sehen ist.
// Jeder Bundesstaat wird alle 2 bis 3 Jahre beflogen, deshalb fragt die Karte für ihre Mitte nach, welche Jahre es gibt.
const NAIP_API = "https://planetarycomputer.microsoft.com/api/";
const NAIP_AB_ZOOM = 11;
const NAIP_FARBEN = { echt: "1,2,3", infrarot: "4,1,2" };
const naipVerzeichnis = new Map();  // Jahr -> { ab, versprechen }. Der Dienst vergisst die Kennung nach einem Tag.

async function naipAnfrage(pfad, inhalt) {
  const r = await fetch(NAIP_API + pfad, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(inhalt) });
  if (!r.ok) throw new Error("NAIP " + r.status);
  return r.json();
}

// Kachel-Adresse für ein ganzes Jahr
function naipKacheln(jahr, farben = "echt") {
  let e = naipVerzeichnis.get(jahr);
  if (!e || Date.now() - e.ab > 12 * 3600e3) {
    e = { ab: Date.now(), versprechen: naipAnfrage("data/v1/mosaic/register", { collections: ["naip"], datetime: `${jahr}-01-01T00:00:00Z/${jahr}-12-31T23:59:59Z`, "filter-lang": "cql2-json" }).then(d => d.searchid) };
    naipVerzeichnis.set(jahr, e);
    e.versprechen.catch(() => naipVerzeichnis.delete(jahr));
  }
  return e.versprechen.then(id => `${NAIP_API}data/v1/mosaic/${id}/tiles/WebMercatorQuad/{z}/{x}/{y}@2x.jpg?collection=naip&assets=image&asset_bidx=image%7C${NAIP_FARBEN[farben]}`);
}

// Welche Jahre gibt es an diesem Punkt? Älteste zuerst: [{ jahr, tag, meter }]
async function naipJahre(lon, lat) {
  const d = await naipAnfrage("stac/v1/search", { collections: ["naip"], intersects: { type: "Point", coordinates: [lon, lat] }, limit: 100,
    fields: { include: ["properties.datetime", "properties.gsd"], exclude: ["assets", "links"] } });
  const je = new Map();
  for (const f of d.features) {
    const tag = f.properties.datetime.slice(0, 10), jahr = +tag.slice(0, 4);
    if (!je.has(jahr) || je.get(jahr).tag < tag) je.set(jahr, { jahr, tag, meter: f.properties.gsd });
  }
  return [...je.values()].sort((a, b) => a.jahr - b.jahr);
}

// Bedienfeld und Kartenebenen. `karte` ist die Karte aus karte.js.
class Naip {
  constructor(haupt) {
    Object.assign(this, { haupt, jahre: [], wunsch: null, farben: "echt", ebenen: new Set(), anfrage: 0, aktiv: false });
    this.feld = el("div", "k-kasten k-naip");
    this.kopf = el("div", "k-naip-kopf"); this.titel = el("b"); this.info = el("span"); this.kopf.append(this.titel, this.info);
    this.schieber = Object.assign(el("input"), { type: "range", min: 0, step: 1 }); this.schieber.setAttribute("aria-label", "Aufnahmejahr");
    this.schieber.oninput = () => { this.wunsch = this.jahre[this.schieber.value].jahr; this.zeigen(); };
    this.striche = el("div", "k-naip-jahre");
    const l = el("label"), h = Object.assign(el("input"), { type: "checkbox" });
    h.onchange = () => { this.farben = h.checked ? "infrarot" : "echt"; this.leeren(); this.zeigen(); };
    l.append(h, "Infrarot (Pflanzen rot, Gebäude und Asphalt grau)");
    this.teile = [this.schieber, this.striche, l];
    this.feld.append(this.kopf, ...this.teile);
  }

  an(aktiv) {
    const neu = aktiv && !this.aktiv;
    this.aktiv = aktiv;
    this.feld.classList.toggle("k-an", aktiv);
    if (!aktiv) this.leeren();
    if (neu) this.suchen();
  }

  melden(text) { this.titel.textContent = text; this.info.textContent = ""; for (const t of this.teile) t.hidden = true; }

  // Nach jeder Kartenbewegung: Jahre für die neue Mitte holen
  bewegt() { clearTimeout(this.warten); this.warten = setTimeout(() => this.suchen(), 300); }

  async suchen() {
    const k = this.haupt.karte, vergleich = this.haupt.vergleicht && this.haupt.art === "naip";
    if (!this.aktiv && !vergleich) return;
    if (k.getZoom() < NAIP_AB_ZOOM) { this.anfrage++; this.jahre = []; this.leeren(); this.melden("NAIP: näher an einen Ort in den USA heranzoomen"); return; }
    const m = k.getCenter().wrap(), nr = ++this.anfrage;
    if (!this.jahre.length) this.melden("NAIP: suche Aufnahmen");
    let jahre;
    try {
      jahre = await naipJahre(m.lng, m.lat);
      for (const j of jahre) j.url = await naipKacheln(j.jahr);
    } catch (f) {
      console.error(f);
      if (nr === this.anfrage) { this.jahre = []; this.leeren(); this.melden("NAIP: Der Bilddienst antwortet gerade nicht"); }
      return;
    }
    if (nr !== this.anfrage) return;  // Karte wurde inzwischen weiterbewegt
    this.jahre = jahre;
    this.haupt.naipGefunden(jahre);
    if (!this.aktiv) return;
    if (!jahre.length) { this.leeren(); this.melden("NAIP: hier keine Aufnahmen (nur USA ohne Alaska)"); return; }
    for (const t of this.teile) t.hidden = false;
    this.schieber.max = jahre.length - 1; this.schieber.disabled = jahre.length < 2;
    this.striche.replaceChildren(...jahre.map(j => el("span", "", "’" + String(j.jahr).slice(2))));
    this.zeigen();
  }

  // Das gewünschte Jahr oder, wenn es hier fehlt, das nächstgelegene
  async zeigen() {
    if (!this.aktiv || !this.jahre.length) return;
    const ziel = this.wunsch ?? Infinity, abstand = j => Math.abs(j.jahr - Math.min(ziel, 9999));
    const i = this.jahre.reduce((b, j, n) => abstand(j) < abstand(this.jahre[b]) ? n : b, 0), j = this.jahre[i];
    this.schieber.value = i; this.schieber.setAttribute("aria-valuetext", j.jahr);
    this.titel.textContent = "NAIP " + j.jahr;
    this.info.textContent = `${deutsch(j.tag)}, ${String(j.meter).replace(".", ",")} m pro Pixel`;
    [...this.striche.children].forEach((s, n) => s.classList.toggle("k-aktiv", n === i));
    const id = "naip-" + j.jahr, nr = (this.bild = (this.bild || 0) + 1);
    const url = await naipKacheln(j.jahr, this.farben).catch(() => null), k = this.haupt.karte;
    if (!url || nr !== this.bild || !this.aktiv) return;
    const davor = k.getLayer("nachher") ? "nachher" : "laender";
    if (!k.getLayer(id)) {
      k.addSource(id, { ...raster(url, 18, "Luftbild: USDA NAIP"), minzoom: NAIP_AB_ZOOM });
      k.addLayer({ id, type: "raster", source: id, paint: { "raster-fade-duration": 150 } }, davor);
      this.ebenen.add(id);
    } else { k.setLayoutProperty(id, "visibility", "visible"); k.moveLayer(id, davor); }
    // Das alte Jahr bleibt darunter liegen, bis das neue geladen ist. So flackert nichts.
    k.once("idle", () => { if (nr === this.bild) for (const e of this.ebenen) if (e !== id && k.getLayer(e)) k.setLayoutProperty(e, "visibility", "none"); });
  }

  leeren() {
    this.bild = (this.bild || 0) + 1;
    const k = this.haupt.karte;
    for (const id of this.ebenen) { if (k.getLayer(id)) k.removeLayer(id); if (k.getSource(id)) k.removeSource(id); }
    this.ebenen.clear();
  }
}

