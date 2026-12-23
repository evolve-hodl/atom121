// Every country in one table: the four themes side by side.
import { el, fmt, fill, colorOf } from "./util.js";
import { footer } from "./about.js";

const HEAD = { built: ["Built-up land", "growth a year"], light: ["Light at night", "growth a year"], forest: ["Forest lost", "share a year"], crops: ["Farmland", "growth a year"] };
const T = { by: "land", down: true, text: "", continent: "" };
// For forest the colour says whether the loss differs from the usual level, for the rest whether there is a clear direction
const way = (m, t) => t === "forest" ? (m.dsig ? (m.dev > 0 ? "up" : "down") : "none") : m.sig ? (m.rate > 0 ? "up" : "down") : "none";
const clear = (m, t) => m.ok && (t === "forest" || m.sig);

export function countriesPage(d) {
  const most = Object.fromEntries(d.themes.map(t => { const v = d.countries.filter(c => clear(c[t], t)).map(c => Math.abs(c[t].pct)).sort((a, b) => a - b); return [t, v[Math.floor(.95 * (v.length - 1))] || 1]; }));
  const cell = (c, t) => {
    const m = c[t]; if (!m.ok) return el("td.n.off", "too small"); if (!clear(m, t)) return el("td.n.off", "no clear change");
    return el("td.n", el("b", { style: way(m, t) === "none" ? null : `color:${colorOf(way(m, t))}` }, `${fmt(m.pct, Math.abs(m.pct) >= 10 ? 0 : 1, t !== "forest")}%`), el("i", { style: `width:${Math.min(1, Math.abs(m.pct) / most[t]) * 100}%;background:${way(m, t) === "none" ? "#6c6c6c" : colorOf(way(m, t))}` }));
  };
  const body = el("tbody"), count = el("span.count", { role: "status" }), heads = {};
  const value = (c, t) => t === "name" ? c.name : t === "land" ? c.land : clear(c[t], t) ? c[t].pct : null;
  const show = () => {
    const list = d.countries.filter(c => c.name.toLowerCase().includes(T.text.toLowerCase()) && (!T.continent || c.continent === T.continent));
    list.sort((a, b) => { const x = value(a, T.by), y = value(b, T.by); return x == null ? (y == null ? a.name.localeCompare(b.name) : 1) : y == null ? -1 : (T.by === "name" ? x.localeCompare(y) : x - y) * (T.down ? -1 : 1); });
    fill(body, list.length ? list.map(c => el("tr", el("th", { scope: "row" }, el("a", { href: "#/c/" + c.id }, c.name), el("span", c.continent)), el("td.n.land", `${fmt(c.land >= 1000 ? Math.round(c.land / 100) * 100 : Math.round(c.land))} km²`), d.themes.map(t => cell(c, t)))) : el("tr", el("td", { colspan: 6 }, "No country matches. Try a shorter name or another continent.")));
    count.textContent = `${list.length} of ${d.countries.length} countries`;
    for (const [k, h] of Object.entries(heads)) h.setAttribute("aria-sort", k === T.by ? (T.down ? "descending" : "ascending") : "none");
  };
  const head = (k, a, b, cls = "") => heads[k] = el("th" + cls, { scope: "col" }, el("button", { type: "button", onclick: () => { T.down = k === T.by ? !T.down : k !== "name"; T.by = k; show(); } }, a, b ? el("span", b) : null));
  const text = el("input", { id: "country-filter", type: "search", placeholder: "Country name", value: T.text, "aria-label": "Filter by name", oninput: e => { T.text = e.target.value.trim(); show(); } });
  const where = el("select", { id: "country-continent", "aria-label": "Continent", onchange: e => { T.continent = e.target.value; show(); } }, el("option", { value: "" }, "All continents"), [...new Set(d.countries.map(c => c.continent))].sort().map(c => el("option", { value: c }, c))); where.value = T.continent;
  const page = el("div.sheet-page.countries", el("h1", "Countries"), el("p.lead", "How fast each country changes, in four themes. Coloured numbers differ clearly from the usual scatter. Forest loss is coloured where it differs from the level of 2015 to 2022. Choose a column to sort by it."),
    el("div.tools", text, where, count), el("table.nations", el("thead", el("tr", head("name", "Country"), head("land", "Land area", "", ".n.land"), d.themes.map(t => head(t, ...HEAD[t], ".n")))), body), footer());
  show();
  return page;
}
