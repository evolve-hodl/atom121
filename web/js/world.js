// The world in numbers. Three levels with the same build: world, country, region. Places come last, as evidence.
//   #/world/<theme>      #/c/<country>/<theme>      #/r/<region>/<theme>
import { el, api, fmt, fill, segments, enter, later, bones, colorOf, tied, icon, svg, MORE, LESS, STILL } from "./util.js";
import { chart } from "./charts.js";
import { teaser } from "./discover.js";

const W = { data: null, theme: "built", mode: "pace", no: 0, scroll: 0 };
export const world = W;
const round = v => { const a = Math.abs(v); if (a < 100) return fmt(v, a < 10 ? 1 : 0); const s = 10 ** (String(Math.floor(a)).length - 2); return fmt(Math.round(v / s) * s); };
const pct = (v, sign = true) => fmt(v, Math.abs(v) >= 9.95 ? 0 : 1, sign) + "%";
const link = (kind, id) => `#/${kind}/${id}/${W.theme}`;

// ---------------------------------------------------------------- colours of the map
// Colour is change: how much a year, or how far from what is usual here. Grey is not a small change, it means "cannot tell".
const LIMIT = { built: { rate: 8, dev: 8 }, light: { rate: 15, dev: 15 }, forest: { rate: 2, dev: 100 }, crops: { rate: 5, dev: 10 } };
const PALE = [238, 241, 243], rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), UP = rgb(MORE), DOWN = rgb(LESS);
const shade = x => { const t = Math.min(1, Math.abs(x)) ** .75, c = x < 0 ? DOWN : UP; return `rgb(${PALE.map((p, i) => Math.round(p + (c[i] - p) * t)).join(",")})`; };
const NONE = "#cfd6da";
function colour(a, theme, mode) {
  const m = a[theme];
  if (!m?.ok) return "#e4e9ec";
  if (mode === "dev") return m.dsig ? shade(m.dev / LIMIT[theme].dev) : NONE;
  return m.sig ? shade(m.pct / LIMIT[theme].rate) : NONE;
}
const MODES = { light: [["pace", "Change a year"]], built: [["pace", "Growth a year"], ["dev", "Against own trend"]], forest: [["pace", "Loss a year"], ["dev", "Against usual"]], crops: [["pace", "Growth a year"], ["dev", "Against own trend"]] };
function legend() {
  const l = LIMIT[W.theme][W.mode === "dev" ? "dev" : "rate"], dev = W.mode === "dev", forest = W.theme === "forest", one = forest && !dev;
  const title = dev ? (forest ? "Forest loss against 2015 to 2022" : "Faster or slower than 2018 to 2021") : forest ? "Share of the forest lost a year" : `${W.data.names[W.theme][1]}, change a year`, unit = dev && !forest ? " pts" : "%";
  return el("div.world-key", el("b", title), el("div.ramp", el("span", one ? "0%" : `−${l}${unit}`), el("i", { style: `background:linear-gradient(90deg,${(one ? [0, .25, .5, 1] : [-1, -.5, -.2, 0, .2, .5, 1]).map(shade).join(",")})` }), el("span", `${one ? "" : "+"}${l}${unit}`)), el("div.none", el("i"), "No clear change"));
}

// ---------------------------------------------------------------- shared parts
function row(r) {
  return el("a.finding", { href: `#/${r.id}/${W.theme}`, "data-id": r.id, onpointerenter: e => { if (e.pointerType === "mouse") W.map.areaHot(r.id); }, onpointerleave: () => W.map.areaHot(null), onfocus: e => { if (e.target.matches(":focus-visible")) W.map.areaHot(r.id); }, onblur: () => W.map.areaHot(null) },
    el("div.text", el("span.name", r.name), el("strong", tied(r.headline)), r.note ? el("span.note", r.note) : null),
    el("div.figure", el("b", { style: `color:${r.direction === "none" ? "inherit" : colorOf(r.direction)}` }, r.value), el("span", r.unit_note)));
}
function group(g) { return el("section.group", el("h2", g.title), g.why ? el("p.hint", g.why) : null, el("div.findings", g.rows.map(row))); }

// The full list, for everybody who looks for one name
function everything(list, title) {
  if (!list.length) return null;
  const most = Math.max(...list.map(r => Math.abs(num(r.value)))), body = el("div.ranks.compact");
  const show = () => { if (!body.childNodes.length) body.append(...list.map((r, i) => el("a", { href: `#/${r.id}/${W.theme}` }, el("span", `${i + 1}. ${r.name}`), el("b", { style: r.direction === "none" ? "font-weight:400;color:var(--soft)" : `color:${colorOf(r.direction)}` }, r.value)))); };
  return el("details.all", { ontoggle: e => { if (e.target.open) show(); } }, el("summary", title), body);
}
const num = t => parseFloat(t.replace("−", "-").replace(/[^\d.-]/g, "")) || 0;

const LINE = { built: "Built-up land", light: "Light at night", forest: "Forest lost in the year", crops: "Farmland" };
function series(theme, values, years, direction) {
  const first = years[0], pts = values.map((v, i) => [first + i, v]), forest = theme === "forest";
  if (forest) return bars(pts, direction);
  if (theme === "light") {
    const base = pts.find(p => p[0] === 2018)[1]; if (!(base > 0)) return null;
    return chart({ title: LINE.light, unit: "2018 = 100", decimals: 0, break_after: 2016, series: [{ name: LINE.light, role: "main", points: pts.map(([y, v]) => [y, 100 * v / base]) }],
      note: "VIIRS satellites, about 1 km. Nearly every country gets brighter at once in 2017, which comes from the sensor. Growth is therefore measured from 2018." }, direction);
  }
  const [k, unit, decimals] = scale(Math.max(...values)); pts.forEach(p => { p[1] /= k; });
  return chart({ title: LINE[theme], unit, decimals, break_after: 2021, series: [{ name: LINE[theme], role: "main", points: pts }],
    note: "Sentinel-2, one map a year. The gap marks a new version of the map: growth is only measured on either side of it, never across." }, direction);
}
const scale = top => top >= 1e6 ? [1e6, "million km²", 2] : top >= 1e5 ? [1e3, "thousand km²", 0] : [1, "km²", top < 100 ? 1 : 0];
// Yearly amounts are bars, because every year starts from zero
function bars(pts, direction) {
  const Wd = 420, H = 178, L = 44, B = 22, T = 10, top = Math.max(...pts.map(p => p[1])) || 1, usual = pts.filter(p => p[0] >= 2015 && p[0] <= 2022).reduce((s, p) => s + p[1] / 8, 0), w = (Wd - L) / pts.length, Y = v => T + (1 - v / (top * 1.06)) * (H - T - B);
  const s = svg("svg", { viewBox: `0 0 ${Wd} ${H}`, role: "img", "aria-label": `Forest lost each year, from ${round(pts[0][1])} km² in ${pts[0][0]} to ${round(pts.at(-1)[1])} km² in ${pts.at(-1)[0]}` });
  const step = [1, 2, 2.5, 5, 10].map(f => f * 10 ** Math.floor(Math.log10(top / 3))).find(x => top / x <= 4.5) || top;
  for (let v = 0; v <= top * 1.05; v += step) s.append(svg("line", { x1: L, x2: Wd, y1: Y(v), y2: Y(v), stroke: v ? "#e3e8eb" : "#a9b6be" }), svg("text", { x: L - 7, y: Y(v) + 4, "text-anchor": "end" }, v >= 1e4 ? `${fmt(v / 1000)}k` : fmt(v, step < 1 ? 1 : 0)));
  pts.forEach(([y, v], i) => { const b = svg("rect", { x: L + i * w + 1, width: w - 2, y: Y(v), height: Math.max(.5, Y(0) - Y(v)), rx: 1.5, fill: y >= 2023 ? (direction === "none" ? "#51636e" : colorOf(direction)) : y < 2015 ? "#cbd4d9" : "#93a2ab" }); b.append(svg("title", {}, document.createTextNode(`${y}: ${round(v)} km²`))); s.append(b); if (y % 5 === 0) s.append(svg("text", { x: L + (i + .5) * w, y: H - 5, "text-anchor": "middle" }, String(y))); });
  s.append(svg("line", { x1: L + 14 * w, x2: L + 22 * w, y1: Y(usual), y2: Y(usual), stroke: "#10222e", "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
  return el("figure.chart", el("figcaption", el("b", LINE.forest), el("span", " in km²")), el("div.key", el("span", el("i.solid", { style: `background:${direction === "none" ? "#51636e" : colorOf(direction)}` }), "2023 to 2025"), el("span", el("i.dash"), "Usual level, 2015 to 2022"), el("span", el("i.solid", { style: "background:#cbd4d9" }), "Before 2015, counted less completely")),
    el("div.plot", s), el("p.source", "Landsat, 30 m. Trees taller than 5 m, before regrowth."),
    el("details.values", el("summary", "Show the numbers"), el("div.scroll", el("table", el("tbody", [...pts].reverse().map(([y, v]) => el("tr", el("td", String(y)), el("td.n", `${round(v)} km²`))))))));
}

// Where the newly built-up land came from
function origin(from) {
  const names = { crops: "Farmland", forest: "Trees", grass: "Grass and shrubs", other: "Bare ground and other" }, sum = Object.values(from).reduce((a, b) => a + (b || 0), 0);
  if (!sum) return null;
  return el("section", el("h2", "What was there before"), el("p.hint", "Land that became built-up between 2018 to 2020 and 2023 to 2025."), el("div.bars.plain-bars", Object.entries(from).sort((a, b) => b[1] - a[1]).map(([k, v]) => el("div", el("span", names[k]), el("div.track.left", el("i", { style: `width:${100 * v / sum}%` })), el("b", `${fmt(100 * v / sum)}%`)))));
}
function longView(h, theme, years) {
  const v = h?.[theme === "forest" ? "forest" : theme];
  if (!v || !(v[0] > 0)) return null;
  const [k, unit, decimals] = scale(Math.max(...v)), change = 100 * (v[4] / v[0] - 1), what = { built: "Built-up land", forest: "Land with trees", crops: "Farmland" }[theme];
  return el("section", el("h2", "The longer view"), el("p", `From 2000 to 2020, ${what.toLowerCase()} changed by `, el("b", pct(change)), ` (${round(v[0])} to ${round(v[4])} km²).`),
    chart({ title: what, unit, decimals, note: "GLAD, University of Maryland, from Landsat at 30 m, every five years. A different source that counts built-up land and farmland more widely, so its level does not match the numbers above.", series: [{ name: what, role: "main", points: years.map((y, i) => [y, v[i] / k]) }] }, "none"));
}
function sure(m, theme) {
  if (!m.ok) return "The area is too small for a reliable number.";
  const range = `${theme === "forest" ? "" : "95% range: "}`;
  if (theme === "forest") return `Average of 2023 to 2025. In 2015 to 2022 it was ${round(m.usual)} km² a year.`;
  if (theme === "light") return `95% range: ${pct(m.pct - 2.31 * m.pct_se)} to ${pct(m.pct + 2.31 * m.pct_se)} a year, average of 2018 to 2025.`;
  const s = 2.31 * m.rate_se;
  return `${range}${round(m.rate - s)} to ${round(m.rate + s)} km² a year, average of 2018 to 2025.`;
}
const picture = (m, theme) => theme === "forest" ? (m.dsig ? (m.dev > 0 ? "up" : "down") : "none") : m.sig ? (m.rate > 0 ? "up" : "down") : "none";

function big(m, theme, all) {
  if (!m.ok) return null;
  const d = picture(m, theme);
  if (theme === "light") return el("div.big", el("div", el("b", { style: `color:${d === "none" ? "inherit" : colorOf(d)}` }, pct(m.pct)), el("span", "a year")), el("div", el("b", pct(m.now)), el("span", "a year since 2022")), all ? null : el("div", el("b", m.level < .1 ? "under 0.1%" : `${fmt(m.level / W.data.world.light.level * 100, 1)}%`), el("span", "of the world's light")));
  return el("div.big", el("div", el("b", { style: `color:${d === "none" ? "inherit" : colorOf(d)}` }, `${theme === "forest" ? "" : m.rate > 0 ? "+" : ""}${round(m.rate)} km²`), el("span", theme === "forest" ? "forest lost a year" : "a year")), el("div", el("b", pct(m.pct, theme !== "forest")), el("span", theme === "forest" ? "of the forest a year" : "a year")),
    el("div", el("b", theme === "forest" ? pct(m.dev) : m.dsig || theme === "forest" ? pct(m.now) : pct(m.now)), el("span", theme === "forest" ? "against usual" : "a year since 2022")));
}

function topic(themes, names) { return el("div.topic", segments("Theme", themes.map(t => [t, ...names[t]]), W.theme, t => { W.theme = t; history.replaceState(null, "", location.hash.replace(/^#\/?(world)?$/, "#/world").replace(/^(#\/(?:world|c\/[^/]+|r\/[^/]+)).*$/, `$1/${t}`)); W.redraw(true); })); }
const foot = (t, limits, source) => [el("section", el("h2", "What this cannot show"), el("ul.plain", limits.map(x => el("li", x)))), el("p.foot", `Source: ${source}. `, el("a", { href: "#/reliability" }, "How reliable are these numbers?"), " Measurements and hypotheses only, no investment advice.")];

// ---------------------------------------------------------------- map
function paint(active, names) {
  if (!MODES[W.theme].some(m => m[0] === W.mode)) W.mode = "pace";
  const list = k => W.data[k === "c" ? "countries" : "regions"].map(a => [a.id, colour(a, W.theme, W.mode)]);
  W.map.areas(list("c"), list("r"), active, legend(), segments("Map shows", MODES[W.theme], W.mode, m => { W.mode = m; paint(active, names); }));
  names();
}
function hint(kind, id) {
  const a = W.data[kind === "c" ? "countries" : "regions"].find(x => String(x.id) === String(id)); if (!a) return null;
  const m = a[W.theme], t = !m.ok ? "Too small to measure" : W.mode === "dev" ? (m.dsig ? (W.theme === "forest" ? `${pct(m.dev)} forest loss against usual` : `${pct(m.now)} a year now, ${pct(m.before)} before`) : "No clear difference to before") : W.theme === "forest" ? `${round(m.rate)} km² lost a year, ${pct(m.pct, false)} of the forest` : m.sig && W.theme === "light" ? `${pct(m.pct)} a year` : m.sig ? `${pct(m.pct)} a year, ${m.rate > 0 ? "+" : ""}${round(m.rate)} km²` : "No clear change";
  return el("div", el("b", a.name), el("div", t));
}
// Names on the map with the number the colour stands for, the largest areas first. The map hides what would overlap.
function labels(list, kind) {
  const dev = W.mode === "dev", t = W.theme, value = m => !dev ? pct(m.pct, t !== "forest") : t === "forest" ? pct(m.dev) : `${fmt(m.dev, 1, true)} pts`;
  return list.filter(a => a[t].ok && (dev ? a[t].dsig : a[t].sig)).sort((a, b) => Math.abs(b[t].rate) - Math.abs(a[t].rate)).slice(0, 24)
    .map(a => ({ id: `${kind}/${a.id}`, name: a.name, lat: a.at[0], lon: a.at[1], value: value(a[t]), direction: (dev ? a[t].dev : a[t].rate) > 0 ? "up" : "down", score: 0 }));
}
const dots = spots => (spots || []).map(([lat, lon, v, name]) => ({ id: `at/${lat},${lon}/${encodeURIComponent(name)}`, name, headline: W.theme === "forest" ? `${round(v)} km² of forest lost a year here` : `About ${round(v)} km² newly built-up a year here`, lat, lon, value: "", direction: "up", score: 6 + Math.min(40, 10 * Math.sqrt(v)) }));

// ---------------------------------------------------------------- pages
export function setup(map, panel) { W.map = map; W.panel = panel; map.areaHint = hint; }
export async function ready() { W.data ??= await api("world").catch(() => null); return !!W.data?.themes; }

function put(node, soft) { const y = W.panel.scrollTop; fill(W.panel, node); W.panel.scrollTop = soft ? Math.min(y, 0) : 0; enter(node); }

export function openWorld(theme) {
  const d = W.data; if (d.themes.includes(theme)) W.theme = theme;
  W.redraw = soft => {
    const t = d.texts[W.theme], m = d.world[W.theme], direction = picture(m, W.theme);
    document.title = "atom121";
    const top = topic(d.themes, d.names);
    put(el("div.view.world", el("div.intro", el("h1", tied(t.title)), el("p", t.lead)), top, big(m, W.theme, true), el("p.sub.range", sure(m, W.theme)), series(W.theme, d.world.series[W.theme], d.years[W.theme], direction),
      t.groups.map(group), everything(t.ranking, `All ${t.ranking.length} countries that can be measured`), teaser({}, "Single places that stand out", "#/discover"), W.theme === "built" ? origin(d.world.from) : null, longView(d.world.history, W.theme, d.years.history),
      W.theme === "light" ? null : el("section", el("h2", W.theme === "forest" ? "Single places with the most loss" : "Single places with the most building"), W.theme === "crops" ? el("p.hint", "Farmland changes are too uncertain for single places.") : [el("p.hint", "Squares of about 11 km, found by the measurement itself. Open one to see the images."), places(d.spots[W.theme]?.slice(0, 8))]),
      foot(W.theme, t.limits, t.source)), soft);
    paint(null, () => W.map.show(labels(d.countries, "c"), null, { dots: false }));
  };
  clear(); W.redraw(false); if (W.visited) W.map.world(); W.visited = true;
}
function places(list) { return list?.length ? el("ol.places", list.map(([lat, lon, v, name]) => el("li", el("a", { href: `#/at/${lat},${lon}/${encodeURIComponent(name)}` }, name), el("span", `${round(v)} km² a year`)))) : null; }
function clear() { W.map.mark(); W.map.overlay(null); W.map.imagery(null); W.map.highlight(null); }

export async function openArea(kind, id, theme) {
  if (W.data.themes.includes(theme)) W.theme = theme;
  const no = ++W.no, stop = later(() => { if (no === W.no) fill(W.panel, el("div.view", bones("finding"))); });
  let a; try { a = await api(`world/${kind}/${encodeURIComponent(id)}`); } finally { stop(); }
  if (no !== W.no) return;
  W.redraw = soft => {
    const t = a.texts[W.theme], m = a[W.theme], direction = picture(m, W.theme), region = kind === "r", spots = a.detail.spots?.[W.theme];
    document.title = `${a.name}, atom121`;
    const back = region ? ["c/" + a.country.id, a.country.name] : ["world", "World"];
    put(el("div.view.world", el("div.head", el("a.back", { href: `#/${back[0]}/${W.theme}` }, icon("chevron"), back[1]), el("b", { "aria-hidden": "true" }, a.name)),
      el("header.subject", el("p.name", a.name), el("p.sub", region ? `Region in ${a.country.name}` : a.continent, `, ${round(a.land)} km² of land`), el("h1", tied(t.sentence)), t.rank ? el("p.lead", W.theme === "forest" ? "" : null, `Number ${t.rank} of ${t.of} ${region ? "regions in " + a.country.name : "countries"} by ${W.theme === "light" ? "growth" : W.theme === "forest" ? "area lost" : "area added"}.`) : null),
      topic(a.themes, a.names), big(m, W.theme), el("p.sub.range", sure(m, W.theme)), m.ok ? series(W.theme, a.detail.series[W.theme], a.years[W.theme], direction) : null,
      a.readings.length ? el("section.meaning", el("h2", "What it could mean"), el("p.hint", "Hypotheses from fixed rules. The explanations are not proven."), a.readings.map(reading)) : null,
      t.groups.map(group), everything(t.ranking, `All ${t.ranking.length} regions that can be measured`), teaser(region ? { region: a.id } : { country: a.id }, "Unusual finds here", region ? null : `#/discover/all/${a.id}`),
      spots?.length ? el("section", el("h2", "Where exactly"), el("p.hint", `Squares of about 11 km with the most ${W.theme === "forest" ? "forest loss" : "building"}. Open one to compare the images.`), places(spots)) : null,
      W.theme === "built" ? origin(a.detail.from || {}) : null, longView(a.detail.history, W.theme, a.years.history),
      a.cement && W.theme === "built" ? el("section", el("h2", "Cement as a second opinion"), chart({ title: "Emissions from making cement", unit: "Mt CO₂", decimals: 1, note: "Global Carbon Budget via Our World in Data. An official figure that has nothing to do with satellites.", series: [{ name: "Cement", role: "main", points: a.cement }] }, "none")) : null,
      foot(W.theme, t.limits, t.source)), soft);
    const around = W.data.regions.filter(r => region ? r.id === a.id : r.a3 === a.id);
    paint(`${kind}/${a.id}`, () => W.map.show([...labels(around, "r"), ...dots(spots)], null, { dots: "at" }));
  };
  clear(); W.redraw(false); W.map.box(a.box); W.panel.focus({ preventScroll: true });
}
function reading(r) {
  return el("div.reading", el("h3", r.title), el("p.seen", el("b", "Measured: "), r.seen), el("p", el("b", "Possible explanation: "), r.text), r.against.length ? el("p.against", el("b", "Speaks against it: "), r.against.join(". ") + ".") : null, el("p.record", el("b", "Describes the present. "), r.record));
}
export function leave() { W.map.areas(null); }

// For the search field
export const known = text => !W.data?.themes ? [] : [...W.data.countries.map(a => [a, "c"]), ...W.data.regions.map(a => [a, "r"])].filter(([a]) => a.name.toLowerCase().startsWith(text.toLowerCase())).slice(0, 4).map(([a, k]) => ({ href: `/${k}/${a.id}/${W.theme}`, name: a.name, detail: k === "c" ? "Country" : `Region in ${W.data.countries.find(c => c.id === a.a3)?.name}` }));
