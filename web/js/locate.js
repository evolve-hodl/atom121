// Site search: every settled square of 0.1 degree (about 11 km) compared by what matters to whoever is looking.
//   #/sites/<purpose>/<area>      area: empty, a continent, a country or the number of a region
//   #/site/<lat>,<lon>            one square and why it scores the way it does
import { el, fmt, fill, segments, enter, later, bones, icon, tied, upper, scroll, INK } from "./util.js";
import { world } from "./world.js";
import * as score from "./locate_score.js";
import { CLOSE } from "./map.js";

const P = { D: null, load: null, map: null, panel: null, profile: "live", area: "", tab: "places", own: {}, now: null, no: 0, y: 0 };
const PURPOSES = [["live", "Living"], ["business", "Business"], ["invest", "Investment"]];
const KEEP = "atom121-sites";

export function setup(map, panel) { P.map = map; P.panel = panel; }

async function load() {
  const get = async name => { const r = await fetch(`/static/locate/${name}`); if (!r.ok) throw new Error("The numbers of the site search are missing. They belong in static/locate/."); return r; };
  const [info, file] = await Promise.all([get("criteria.json").then(r => r.json()), get("squares.bin.gz").then(r => r.arrayBuffer())]), head = new Uint8Array(file, 0, 2);
  const buffer = head[0] === 0x1f && head[1] === 0x8b ? await new Response(new Blob([file]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer() : file;
  const D = score.open(info, buffer);
  D.at = new Int32Array(1800 * 3600).fill(-1); for (let i = 0; i < D.n; i++) D.at[D.row[i] * 3600 + D.col[i]] = i;
  D.regions = new Map(world.data.regions.map(r => [r.id, r])); D.countries = info.country_ids.map(id => world.data.countries.find(c => c.id === id));
  try { P.own = JSON.parse(localStorage.getItem(KEEP)) || {}; } catch { /* nothing usable was kept */ }
  if (typeof P.own.last === "string" && info.profiles[P.own.last]) P.profile = P.own.last;
  return D;
}
async function ready() { P.load ??= load().catch(e => { P.load = null; throw e; }); return P.D = await P.load; }

// ---------------------------------------------------------------- what is searched for
const weights = () => ({ ...P.D.info.profiles[P.profile].weights, ...P.own[P.profile]?.weights });
const limits = () => P.own[P.profile]?.limits || {};
function change(kind, id, v) {
  const o = P.own[P.profile] ??= {}; (o[kind] ??= {})[id] = v; keep();
}
const keep = () => { P.own.last = P.profile; try { localStorage.setItem(KEEP, JSON.stringify(P.own)); } catch { /* private window: the choice lasts until the page is closed */ } };
const purpose = () => P.D.info.profiles[P.profile].of || P.profile;
const label = () => P.D.info.profiles[P.profile].name;

const place = () => /^\d+$/.test(P.area) ? P.D.regions.get(+P.area) : world.data.countries.find(c => c.id === P.area);
function inside() {
  if (!P.area) return null;
  const { region, country, countries } = P.D;
  if (/^\d+$/.test(P.area)) { const r = +P.area; return i => region[i] === r; }
  const ok = countries.map(c => !!c && (c.id === P.area || c.continent === P.area));
  return i => ok[country[i]];
}
const areaName = () => !P.area ? "the world" : place()?.name || P.area;

// Everything that depends on the choice, computed once per change
function compute() {
  const D = P.D, w = weights(), s = score.score(D, w, limits(), inside()), ranked = score.order(s);
  // In a small area places may lie closer together, otherwise only two or three would be left
  const apart = ranked.length > 20000 ? 60 : ranked.length > 3000 ? 40 : ranked.length > 600 ? 25 : 12;
  const pool = score.best(D, s, 60, apart, ranked), first = pool.slice(0, 10);
  // What is usual here: a strength is worth naming if most other places do not have it
  const usual = {}, step = Math.max(1, Math.floor(ranked.length / 2000));
  for (const id of Object.keys(w)) { let sum = 0, n = 0; for (let k = 0; k < ranked.length; k += step) { const p = D.by[id].points[D.by[id].codes[ranked[k]]]; if (p === p) { sum += p; n++; } } usual[id] = n ? sum / n : 50; }
  P.now = { s, ranked, apart, pool, first, usual, single: ranked.every(i => D.country[i] === D.country[ranked[0]]), steady: score.steadiness(D, first, pool, w) };
}

// ---------------------------------------------------------------- words
const DIRECTIONS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"];
function spot(i) {
  const D = P.D, [town, la, lo] = D.info.towns[D.town[i]], a = score.lat(D, i), o = score.lon(D, i), y = (a - la) * 111.2, x = ((o - lo + 540) % 360 - 180) * 111.2 * Math.cos(la * Math.PI / 180), km = Math.hypot(x, y);
  return { town, name: km < 8 ? town : `${fmt(km)} km ${DIRECTIONS[Math.round(Math.atan2(x, y) / (Math.PI / 4) + 8) % 8]} of ${town}`, where: [D.regions.get(D.region[i])?.name, D.countries[D.country[i]]?.name].filter((n, k, l) => n && l.indexOf(n) === k).join(", ") };
}
const address = i => `site/${score.lat(P.D, i).toFixed(2)},${score.lon(P.D, i).toFixed(2)}`;
function said(c, v) {
  if (v == null) return "not known";
  if (c.labels) return c.labels[v];
  const a = Math.abs(v), t = a > 0 && a < .05 && c.sense === "max" ? "under 0.1" : c.id === "people" || c.id === "income" ? fmt(+v.toPrecision(2)) : fmt(v, a && a < 10 && c.unit !== "min" ? 1 : 0, c.sense === "min" && c.group === "growth");
  return c.id === "income" ? `$${t.replace("+", "")} a year` : c.unit.startsWith("%") ? `${t}${c.unit}` : `${c.id === "people" ? t.replace("+", "") : t} ${c.unit}`;
}
const rows = i => { const w = weights(); return P.D.criteria.map(c => { const v = score.value(P.D, c.id, i); return { c, v, p: score.points(c, v), w: w[c.id] || 0 }; }); };
const strong = r => r.filter(x => x.w && x.p >= 75).sort((a, b) => b.w * (b.p - P.now.usual[b.c.id]) - a.w * (a.p - P.now.usual[a.c.id]));
const weak = r => r.filter(x => x.w && x.p != null && x.p < 50).sort((a, b) => b.w * (100 - b.p) - a.w * (100 - a.p));
const list = (r, key, n = 2) => r.slice(0, n).map(x => x.c[key]).join(", ");

// ---------------------------------------------------------------- map
// Brighter means a better fit. Colour stays reserved for change.
function paint() {
  const { s, ranked, first } = P.now, D = P.D, grey = new Uint8Array(D.n);
  if (!ranked.length) { P.map.fit(null); P.map.show([], null); return; }
  const top = s[ranked[0]], low = Math.min(s[ranked[Math.floor(ranked.length * .9)]], top - 1);
  for (let i = 0; i < D.n; i++) if (s[i] >= 0) grey[i] = 62 + 193 * Math.max(0, (s[i] - low) / (top - low)) ** 2.2;
  P.map.fit({ at: D.at, grey }, el("div.world-key", el("b", `Fit for ${label().toLowerCase()}`), el("div.ramp", el("span", fmt(low)), el("i", { style: `background:linear-gradient(90deg,${[0, .25, .5, .75, 1].map(x => { const g = Math.round(62 + 193 * x ** 2.2); return `rgb(${g},${g},${g})`; }).join(",")})` }), el("span", fmt(top))), el("div.none", "Not coloured: hardly settled, outside the area or ruled out by a limit")));
  P.map.square = { hint, open };
  return first.map((i, n) => ({ id: address(i), name: `${n + 1} ${spot(i).town}`, lat: score.lat(D, i), lon: score.lon(D, i), value: fmt(s[i]), headline: `Place ${n + 1}, ${fmt(s[i])} of 100 points`, direction: "up", color: INK, score: 8 }));
}
const under = (la, lo) => { const i = P.D.at[Math.min(1799, Math.max(0, Math.floor((90 - la) * 10 + 1e-6))) * 3600 + ((Math.floor((lo + 180) * 10 + 1e-6) % 3600) + 3600) % 3600]; return i >= 0 ? i : null; };
function hint(la, lo) {
  const i = under(la, lo); if (i == null || P.map.map.getZoom() >= CLOSE) return null;
  const v = P.now.s[i]; return el("div", el("b", spot(i).name), el("div", v < 0 ? "Outside the area or ruled out by a limit" : `${fmt(v)} of 100 points`));
}
function open(la, lo) { const i = under(la, lo); if (i == null || P.map.map.getZoom() >= CLOSE) return false; location.hash = "#/" + address(i); return true; }

// ---------------------------------------------------------------- the list
function row(i, n) {
  // Within one country its prices and laws are the same for every place, so they say nothing about the order
  const r = rows(i).filter(x => !(P.now.single && x.c.group === "country")), least = r.filter(x => x.w && x.p != null).sort((a, b) => a.p - b.p)[0];
  const t = spot(i), id = address(i), hot = on => P.map.highlight(on ? id : null);
  return el("a.finding.site", { href: "#/" + id, "data-id": id, onpointerenter: e => { if (e.pointerType === "mouse") hot(true); }, onpointerleave: () => hot(false), onfocus: e => { if (e.target.matches(":focus-visible")) hot(true); }, onblur: () => hot(false) },
    el("div.text", el("span.name", `${n + 1}. ${t.where}`), el("strong", tied(upper(t.name))), el("span.note", strong(r).length ? `For it: ${list(strong(r), "short")}. ` : null, weak(r).length ? `Against it: ${list(weak(r), "against")}.` : least ? `Weakest point: ${least.c.name.toLowerCase()}, ${fmt(least.p)} of 100.` : null)),
    el("div.figure", el("b", fmt(P.now.s[i])), el("span", "of 100")));
}
function close() {
  const { s, first, steady } = P.now; if (first.length < 10) return null;
  const firm = first.filter(i => steady.get(i) >= .9).length, gap = s[first[0]] - s[first[9]];
  return el("p.hint.steady", el("b", firm >= 8 ? "A steady order. " : firm >= 4 ? "Partly a close call. " : "A close call. "), `${firm} of these 10 stay among the first 10 in at least 9 of 10 cases when every weight is shifted by up to a third. Place 1 and place 10 are ${fmt(gap, 1)} points apart.`);
}
const nothing = () => el("p.empty", el("b", "No place meets all your limits"), "Loosen a limit under “Criteria” or choose a larger area. Where a value is unknown, a limit counts as not met.");
function places() {
  const { pool, ranked } = P.now; if (!ranked.length) return nothing();
  const body = el("div.findings", pool.slice(0, 10).map(row)), rest = pool.slice(10, 40);
  return [close(), body, rest.length ? el("button.secondary.more", { type: "button", onclick: e => { body.append(...rest.map((i, n) => row(i, n + 10))); e.target.remove(); } }, `Show ${rest.length} more`) : null,
    el("p.hint", `${fmt(ranked.length)} squares of 0.1 degree compared, each up to 11 km wide. Places shown are at least ${P.now.apart} km apart, so that one city does not fill the list.`)];
}
function regionList() {
  const { s, ranked } = P.now; if (!ranked.length) return nothing();
  const all = score.regions(P.D, s, ranked).filter(r => P.D.regions.has(r.region)), line = (r, n) => { const a = P.D.regions.get(r.region), t = spot(r.top); return el("a.finding.site", { href: `#/sites/${P.profile}/${r.region}` }, el("div.text", el("span.name", `${n + 1}. ${world.data.countries.find(c => c.id === a.a3)?.name || ""}`), el("strong", a.name), el("span.note", `Best place: ${t.name}, ${fmt(s[r.top])} points`)), el("div.figure", el("b", fmt(r.score)), el("span", "of 100"))); };
  if (!all.length) return el("p.empty", el("b", "No region is large enough"), "A region needs ten settled squares that meet your limits.");
  return [el("p.hint.steady", "A region counts as much as its ten best squares on average. Choose one to search only there."), el("div.findings", all.slice(0, 25).map(line))];
}

const WORDS = ["Not counted", "A little", "Somewhat", "Important", "Very important", "Decisive"];
function criteria() {
  const D = P.D, w = weights(), l = limits(), changed = !!P.own[P.profile];
  const one = c => {
    const word = el("span", WORDS[w[c.id] || 0]), range = el("input", { type: "range", min: 0, max: 5, step: 1, value: w[c.id] || 0, "aria-label": `Importance of: ${c.name}`, "aria-valuetext": WORDS[w[c.id] || 0] }), box = el("div.criterion", { "data-off": !(w[c.id] > 0) && l[c.id] == null });
    range.oninput = () => { word.textContent = WORDS[range.value]; range.setAttribute("aria-valuetext", WORDS[range.value]); change("weights", c.id, +range.value); box.toggleAttribute("data-off", range.value === "0" && l[c.id] == null); soon(); };
    const limit = el("select", { "aria-label": `Limit for: ${c.name}`, onchange: e => { change("limits", c.id, e.target.value === "" ? null : +e.target.value); update(); } }, el("option", { value: "" }, "No limit"), c.limits.map(v => el("option", { value: v }, c.labels ? `At most ${c.labels[v]}` : `${c.sense === "min" ? "At least" : "At most"} ${said(c, v).replace("+", "")}`)));
    limit.value = l[c.id] ?? "";
    box.append(el("div.title", el("b", c.name), word), range, el("p", c.what + ". ", el("span", "Source: " + c.source)), limit);
    return box;
  };
  return [el("p.hint.steady", "How much does each point count? The map and the lists follow at once. A limit rules places out, no matter how good the rest is."),
    changed ? el("button.link", { type: "button", onclick: () => { delete P.own[P.profile]; keep(); update(); } }, `Back to the suggestion for ${label().toLowerCase()}`) : null,
    D.info.groups.map(([g, name]) => el("section.criteria", el("h2", name), g === "country" ? el("p.hint", "Known for whole countries only. Within one country these three change nothing in the order.") : null, D.criteria.filter(c => c.group === g).map(one)))];
}

const foot = () => [el("section", el("h2", "What this cannot show"), el("ul.plain", [
  "There is no best place as such, only the best one for the weights you set.",
  "Rents, land prices, taxes, electricity, schools, doctors and competitors are not included. There are no free and comparable figures for the whole world.",
  "A square covers 0.1 degree: 11 km from north to south and about 7 km from west to east in Germany. It says something about a town, not about a street or a plot.",
  "Travel times are estimates from road maps up to 2018, without traffic, border checks or timetables. In mountains they are too short.",
  "Flood land ignores dykes and dams, and the quake estimate rests on the quakes since 1950. Neither replaces an official hazard map.",
].map(t => el("li", t)))), el("p.foot", P.profile === "invest" ? "New building and brighter nights show what happened so far. In our own test they did not predict the economy better than past growth did. " : "", "A comparison of places, no investment advice and no promise of returns.")];

function body() { return P.tab === "places" ? places() : P.tab === "regions" ? regionList() : criteria(); }
function showBody(soft) { if (!P.body?.isConnected) return; fill(P.body, body(), foot()); if (!soft) enter(P.body); }
let waiting;
const soon = () => { clearTimeout(waiting); waiting = setTimeout(() => { compute(); draw(); }, 90); };
function draw() { const dots = paint(); if (dots) P.map.show(dots, null); }
function update() { compute(); draw(); showBody(true); }

const go = (profile, area) => { location.hash = `#/sites/${profile}/${encodeURIComponent(area)}`; };
function header() {
  const D = P.D, business = Object.entries(D.info.profiles).filter(([, p]) => p.of === "business"), there = new Set(D.countries.filter(Boolean).map(c => c.id)), known = world.data.countries.filter(c => there.has(c.id)).sort((a, b) => a.name.localeCompare(b.name));
  const what = segments("Purpose", PURPOSES, purpose(), v => go(v === "business" ? P.lastBusiness || business[0][0] : v, P.area));
  const kind = purpose() === "business" ? el("select", { "aria-label": "Kind of business", onchange: e => go(e.target.value, P.area) }, business.map(([k, p]) => el("option", { value: k }, p.name))) : null; if (kind) kind.value = P.profile;
  const region = /^\d+$/.test(P.area) ? place() : null, where = el("select", { "aria-label": "Search area", onchange: e => go(P.profile, e.target.value) }, el("option", { value: "" }, "Whole world"), region ? el("option", { value: P.area }, region.name) : null,
    el("optgroup", { label: "Continents" }, [...new Set(known.map(c => c.continent))].sort().map(c => el("option", { value: c }, c))), el("optgroup", { label: "Countries" }, known.map(c => el("option", { value: c.id }, c.name)))); where.value = P.area;
  return [el("div.intro", el("h1", "Find the right place"), el("p", "Every settled place on Earth, compared by what matters to you.")), el("div.purpose", what, el("div.choices", kind, where)),
    el("div.topic", segments("Show", [["places", "Best places"], ["regions", "Best regions"], ["criteria", "Criteria"]], P.tab, t => { P.tab = t; showBody(); scroll.y = Math.min(scroll.y, P.panel.querySelector(".topic").offsetTop); }))];
}

const clear = () => { P.map.mark(); P.map.overlay(null); P.map.imagery(null); P.map.highlight(null); };
export async function openSearch(profile, area) {
  const no = ++P.no, stop = later(() => { if (no === P.no) fill(P.panel, el("div.view", bones("list"))); });
  try { await ready(); } finally { stop(); }
  if (no !== P.no) return;
  const before = P.shown, from = P.from;
  if (P.D.info.profiles[profile]) { P.profile = profile; if (P.D.info.profiles[profile].of) P.lastBusiness = profile; keep(); }
  P.area = area && (P.D.regions.has(+area) || world.data.countries.some(c => c.id === area || c.continent === area)) ? area : "";
  if (/^\d+$/.test(P.area) && P.tab === "regions") P.tab = "places";
  document.title = "Site search, atom121"; P.shown = `${P.profile}/${P.area}`; P.from = "sites";
  const back = P.now && from === "site" && before === P.shown;
  if (!back) compute();
  P.body = el("div.answers"); fill(P.panel, el("div.view.sites", header(), P.body)); fill(P.body, body(), foot()); enter(P.panel.firstChild);
  scroll.y = back ? P.y : 0; clear(); draw();
  const a = place();
  if (a?.box) P.map.box(a.box, { closest: 8 }); else if (P.area) P.map.box(around(), { closest: 5 }); else P.map.world();
}
// A continent has no frame of its own. A few islands far out would stretch it, so the outer hundredths are left out.
function around() {
  const D = P.D, all = [...P.now.ranked], q = (v, x) => v[Math.floor(x * (v.length - 1))], la = all.map(i => score.lat(D, i)).sort((a, b) => a - b), lo = all.map(i => score.lon(D, i)).sort((a, b) => a - b);
  return la.length ? [q(lo, .01), q(la, .01), q(lo, .99), q(la, .99)] : [-170, -55, 180, 75];
}

// ---------------------------------------------------------------- one square
function table(r) {
  return el("div.verdicts", r.map(({ c, v, p, w }) => el("div", el("div", el("b", c.name), el("span", `${upper(said(c, v))}${c.group === "country" ? ", whole country" : ""}`)), el("div.track.left", p == null ? null : el("i", { style: `width:${Math.max(1, p)}%;background:${p >= 50 ? "#d6d6d6" : "#7d7d7d"}` })), el("b", p == null ? "–" : fmt(p)), el("span.weight", { title: WORDS[w] }, w ? `× ${w}` : "off"))));
}
export async function openSite(text) {
  const no = ++P.no, stop = later(() => { if (no === P.no) fill(P.panel, el("div.view", bones("finding"))); });
  try { await ready(); } finally { stop(); }
  if (no !== P.no) return;
  if (!P.now) compute();
  const [la, lo] = text.split(",").map(Number), i = under(la, lo), D = P.D;
  if (i == null) throw new Error("Hardly anybody lives there, so the site search has no numbers for this place.");
  const t = spot(i), r = rows(i), v = P.now.s[i], list_ = `#/sites/${P.profile}/${encodeURIComponent(P.area)}`, used = r.filter(x => x.w), off = r.filter(x => !x.w), unknown = used.filter(x => x.p == null), broken = Object.entries(limits()).filter(([id, l]) => l != null && !(x => x != null && (D.by[id].c.sense === "min" ? x >= l : x <= l))(score.value(D, id, i))).map(([id]) => D.by[id].c);
  const total = used.reduce((a, x) => x.p == null ? a : [a[0] + x.w * x.p, a[1] + x.w], [0, 0]), own = total[1] ? total[0] / total[1] : 0, better = v >= 0 ? P.now.ranked.findIndex(j => P.now.s[j] <= v) : -1, share = 100 * better / P.now.ranked.length;
  const first = P.now.first.indexOf(i), steady = first >= 0 ? P.now.steady.get(i) : null, words = (l, key) => l.length ? el("ul.plain", l.slice(0, 5).map(x => el("li", el("b", upper(x.c[key])), `: ${said(x.c, x.v)}${x.c.group === "country" ? ", whole country" : ""}`))) : null;
  document.title = `${t.name}, atom121`; P.from = "site"; P.shown ??= `${P.profile}/${P.area}`;
  const head = el("div.head", el("a.back", { href: list_ }, icon("chevron"), "Site search"), el("b", { "aria-hidden": "true" }, t.name));
  fill(P.panel, el("div.view.sites", head,
    el("header.subject", el("p.name", upper(t.name)), el("p.sub", t.where), el("h1", `${fmt(own)} of 100 points for ${label().toLowerCase()}`),
      el("p.lead", v < 0 ? broken.length ? `Ruled out by your limit for: ${broken.map(c => c.name.toLowerCase()).join(", ")}.` : `Lies outside the area you search in (${areaName()}).`
        : first >= 0 ? `Place ${first + 1} in ${areaName()}. ${steady >= .9 ? "It stays among the first ten in nearly every case when the weights are shifted by up to a third." : `When the weights are shifted by up to a third, it stays among the first ten in ${fmt(100 * steady)}% of cases.`}`
          : share < 50 ? `Better than ${fmt(Math.min(99.9, 100 - share), 100 - share > 99 ? 1 : 0)}% of the settled squares in ${areaName()}.` : `More than half of the settled squares in ${areaName()} score higher.`)),
    strong(r).length ? el("section", el("h2", "What speaks for it"), words(strong(r), "short")) : null,
    el("section", el("h2", "What speaks against it"), words(weak(r), "against") || el("p", "No clear weakness among the criteria you chose. That says nothing about rents, taxes or the street itself.")),
    unknown.length ? el("section", el("h2", "What is not known here"), el("p", `${unknown.map(x => x.c.name).join(", ")}. The score leaves this out, it neither helps nor hurts.`)) : null,
    el("section", el("h2", "Look closer"), el("div.links", el("a.primary", { href: `#/at/${la.toFixed(4)},${lo.toFixed(4)}/${encodeURIComponent(upper(t.name))}` }, "Images and measuring"), D.regions.has(D.region[i]) ? el("a.secondary", { href: `#/r/${D.region[i]}` }, "How the region changes") : null)),
    el("section", el("h2", "All points"), el("p.hint", "0 to 100 points each, times how important you find it. The average is the score."), table(used), off.length ? el("details", el("summary", `${off.length} not counted for this purpose`), table(off)) : null),
    foot()));
  new IntersectionObserver(([e]) => head.toggleAttribute("data-on", !e.isIntersecting && e.boundingClientRect.top < e.rootBounds.top + 60), { root: P.panel, rootMargin: "-56px 0px 0px" }).observe(P.panel.querySelector("h1"));
  scroll.y = 0; P.panel.focus({ preventScroll: true }); enter(P.panel.firstChild);
  clear(); const dots = paint(); P.map.show((dots || []).filter(f => f.id !== address(i)), null, { dots: true });
  P.map.mark([score.lat(D, i), score.lon(D, i), 5.53, 5.56 * Math.cos(score.lat(D, i) * Math.PI / 180)]); P.map.fly(score.lon(D, i), score.lat(D, i), 9.4);
}

export function remember() { if (P.from === "sites" && location.hash.startsWith("#/sites")) P.y = scroll.y; }
export function leave() { P.no++; if (P.from) { P.from = null; P.map.fit(null); P.map.square = null; } }
