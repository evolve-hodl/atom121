// Finds from the scan of all land: what is unusual and where, without having to know where to look.
//   #/discover/<kind>/<area>      the picture as a whole, then the list. <kind> or "all", <area> = country code or continent
//   #/d/<id>                      one find
import { el, svg, api, fmt, fill, segments, enter, later, bones, colorOf, tied, icon, upper, layout, scroll } from "./util.js";
import { chart } from "./charts.js";

const D = { view: "pictures", data: null, kind: "all", area: "all", when: "all", sort: "score", shown: 0, scroll: 0, no: 0, pages: {} };
const STEP = 24, YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025];
const sum = v => v.reduce((a, b) => a + b, 0), slug = t => t.toLowerCase().replace(/[^a-z]+/g, "-");
const round = v => { const s = v >= 100 ? 10 ** (String(Math.floor(v)).length - 2) : 1; return fmt(Math.round(v / s) * s, v < 10 ? 1 : 0); };
const area = v => v >= 1e6 ? `${fmt(v / 1e6, 1)} million km²` : `${round(v)} km²`;

export function setup(map, panel, measure) { Object.assign(D, { map, panel, measure }); }
export async function ready() { D.data ??= await api("discoveries"); return !!D.data.finds; }
export const all = () => ready().then(() => D.data);
export const look_at = () => D.view === "map" ? "split" : "gallery";

// ---------------------------------------------------------------- when it happened, one bar for each year
function bars(years, direction, w = 96, h = 34) {
  const top = Math.max(...years) || 1, b = w / years.length;
  return svg("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, class: "yearly", role: "img", "aria-label": `Most in ${YEARS[years.indexOf(top)] ?? "no year"}` },
    ...years.map((v, i) => svg("rect", { x: i * b + 1, width: b - 2, y: h - Math.max(1, v / top * h), height: Math.max(1, v / top * h), rx: 1, fill: colorOf(direction), opacity: v / top > .02 ? null : .3 })));
}

// ---------------------------------------------------------------- filters
const WHEN = { all: ["Any time", () => true], new: ["Started since 2023", y => sum(y.slice(0, 4)) <= .15 * sum(y)], now: ["Still going on", y => y[5] + y[6] >= .25 * sum(y)], over: ["Over since 2023", y => sum(y.slice(4)) <= .1 * sum(y)] };
const SORT = { score: ["Most unusual first", (a, b) => b.score - a.score], size: ["Largest first", (a, b) => b.km2 - a.km2], new: ["Newest first", (a, b) => mean(b.years) - mean(a.years)] };
const mean = y => sum(y.map((v, i) => v * i)) / (sum(y) || 1);
const inKind = f => D.kind === "all" || f.kind === D.kind, inArea = f => D.area === "all" || f.a3 === D.area || slug(f.continent) === D.area, inTime = f => WHEN[D.when][1](f.years);
const chosen = () => D.data.finds.filter(f => inKind(f) && inArea(f) && inTime(f)).sort(SORT[D.sort][1]);
const oneCountry = () => D.area !== "all" && D.area === D.area.toUpperCase();   // country codes are in capitals, continents are not
const areaName = () => D.area === "all" ? "the world" : D.data.finds.find(inArea)?.[oneCountry() ? "country" : "continent"] || "this area";

const pick = (label, options, value, change) => { const s = el("select", { "aria-label": label }, options); s.value = value; s.onchange = () => change(s.value); return s; }, option = ([v, n]) => el("option", { value: v }, n);
function filters() {
  const set = (key, fly) => v => { D[key] = v; address(); list(true); if (fly) look(); };
  const continents = [...new Set(D.data.finds.map(f => f.continent))].sort(), countries = [...new Map(D.data.finds.map(f => [f.a3, f.country]))].sort((a, b) => a[1].localeCompare(b[1]));
  return el("div.topic.filters",
    pick("Kind of change", [["all", "Every kind"], ...Object.entries(D.data.kinds).map(([k, v]) => [k, v.name])].map(option), D.kind, set("kind")),
    pick("Area", [option(["all", "Whole world"]), el("optgroup", { label: "Continents" }, continents.map(c => option([slug(c), c]))), el("optgroup", { label: "Countries" }, countries.map(option))], D.area, set("area", true)),
    pick("When", Object.entries(WHEN).map(([k, v]) => option([k, v[0]])), D.when, set("when")));
}
const address = () => history.replaceState(null, "", `#/discover${D.kind !== "all" || D.area !== "all" ? `/${D.kind}` : ""}${D.area !== "all" ? `/${D.area}` : ""}`);
function look() {
  if (D.area === "all") return D.map.world();
  const f = D.data.finds.filter(inArea); if (!f.length) return;
  // A few far islands should not shrink the picture, so the outermost finds do not count
  const q = (k, p) => { const v = f.map(x => x[k]).sort((a, b) => a - b); return v[Math.round(p * (v.length - 1))]; }, w = q("lon", .02), e = q("lon", .98), s = q("lat", .02), n = q("lat", .98);
  D.map.box([w - .6, s - .6, e + .6, n + .6]);
}

// ---------------------------------------------------------------- the picture as a whole
function kinds() {
  const all = D.data.finds.filter(f => inArea(f) && inTime(f)), per = Object.entries(D.data.kinds).map(([k, v]) => { const f = all.filter(x => x.kind === k); return { k, ...v, count: f.length, km2: sum(f.map(x => x.km2)), years: YEARS.map((_, i) => sum(f.map(x => x.years[i]))) }; }).filter(x => x.count).sort((a, b) => b.km2 - a.km2);
  if (!per.length) return null;
  const choose = k => { D.kind = D.kind === k ? "all" : k; address(); list(true); };
  return el("section", el("h2", `What happened in ${areaName()}`), el("p.hint", "All finds of 2019 to 2025 together, by kind. Choose one to see only these.", per.some(x => x.k === "solar") ? " The register of solar parks ends in mid-2024, most later ones are missing." : ""),
    el("div.kinds", el("div.kind.titles", { "aria-hidden": "true" }, el("span", "Kind"), el("span", "2019 to 2025"), el("span.n", "Finds"), el("span.n", "Area")),
      per.map(x => el("button.kind", { type: "button", "aria-pressed": String(D.kind === x.k), onclick: () => choose(x.k) }, el("span", x.name), bars(x.years, x.direction, 84, 22), el("span.n", fmt(x.count)), el("b.n", `${round(x.km2)} km²`)))));
}

// Many finds of one kind in one country are a development, a single one can be chance
function clusters() {
  const found = D.data.patterns.filter(p => inKind(p) && (D.area === "all" || p.a3 === D.area || D.data.finds.find(f => f.a3 === p.a3 && inArea(f))));
  if (!found.length || oneCountry()) return null;
  const row = p => el("a.finding", { href: `#/discover/${p.kind}/${p.a3}` }, el("div.text", el("span.name", p.country), el("strong", p.name), el("span.note", p.headline)), el("div.figure", el("b", { style: `color:${colorOf(p.direction)}` }, `${fmt(100 * p.share)}%`), el("span", "of all finds"), bars(p.years, p.direction, 76, 22)));
  return el("section", el("h2", "Where it piles up"), el("p.hint", "Countries with many finds of the same kind."), el("div.findings", found.slice(0, 4).map(row)),
    found.length > 4 ? el("details.quiet-list", el("summary", `${found.length - 4} more`), el("div.findings", found.slice(4).map(row))) : null);
}

// ---------------------------------------------------------------- list
// In the gallery a find is a pair of pictures: the pointer moves the divider between them
function card(f) {
  const slide = e => { if (e.pointerType !== "mouse") return; const r = e.currentTarget.getBoundingClientRect(); e.currentTarget.style.setProperty("--x", Math.min(100, Math.max(0, 100 * (e.clientX - r.left) / r.width)) + "%"); };
  const src = y => `/static/discover/pictures/${f.id.slice(2)}-${y}.avif`;
  return el("a.card", { href: "#/" + f.id, "data-id": f.id },
    f.picture ? el("div.wipe", { onpointermove: slide, onpointerleave: e => e.currentTarget.style.removeProperty("--x") }, el("img", { src: src(2025), alt: "", loading: "lazy" }), el("img.was", { src: src(2018), alt: "", loading: "lazy" }), el("i.rule"), el("span.when.a", taken(f.picture[0])), el("span.when.b", taken(f.picture[1])))
      : el("div.wipe.none-yet", bars(f.years, f.direction, 280, 110), el("span.when.a", "2019"), el("span.when.b", "2025")),
    el("div.text", el("div", el("span.name", f.name), el("strong", tied(f.headline))), el("b", { style: `color:${colorOf(f.direction)}` }, f.value)), el("span.note", f.note));
}
const taken = (date, long) => long ? new Date(date).toLocaleDateString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" }) : date.slice(0, 4);
const pictures = (f, long) => [2018, 2025].map((y, i) => el("figure.shot", el("img", { src: `/static/discover/pictures/${f.id.slice(2)}-${y}.avif`, alt: long ? `Satellite image, ${taken(f.picture[i], true)}` : "", loading: "lazy", width: 330, height: 220 }), el("figcaption", taken(f.picture[i], long))));
const hot = id => ({ onpointerenter: e => { if (e.pointerType === "mouse") D.map.highlight(id); }, onpointerleave: () => D.map.highlight(null), onfocus: e => { if (e.target.matches(":focus-visible")) D.map.highlight(id); }, onblur: () => D.map.highlight(null) });
export function row(f) {
  return el("a.finding.find", { href: "#/" + f.id, "data-id": f.id, ...hot(f.id) },
    el("div.text", el("span.name", f.name), el("strong", tied(f.headline)), el("span.note", f.note)),
    el("div.figure", el("b", { style: `color:${colorOf(f.direction)}` }, f.value), el("span", f.unit_note), f.picture ? null : bars(f.years, f.direction, 76, 24)),
    f.picture ? el("div.proof", pictures(f), el("div.course", bars(f.years, f.direction, 100, 62), el("div", el("span", "2019"), el("span", "2025")))) : null);
}

function list(again) {
  const found = chosen(), box = el(D.view === "map" ? "div.findings" : "div.cards"), more = el("button.secondary.more", { type: "button", onclick: () => { add(); } });
  const add = n => { const next = found.slice(D.shown, D.shown + (n || STEP)); D.shown += next.length; box.append(...next.map(D.view === "map" ? row : card)); more.hidden = D.shown >= found.length; more.textContent = `Show ${Math.min(STEP, found.length - D.shown)} more of ${fmt(found.length - D.shown)}`; };
  const want = again ? STEP : Math.max(STEP, D.shown); D.shown = 0;
  if (again) scroll.y = 0;
  fill(D.body, el("div.aside", D.kind === "all" ? kinds() : [one(), D.view === "map" ? null : kinds()], clusters()),
    el("section.list", el("header", el("h2", found.length ? `${fmt(found.length)} ${found.length === 1 ? "find" : "finds"}` : "Nothing found"), found.length > 1 ? pick("Order", Object.entries(SORT).map(([k, v]) => option([k, v[0]])), D.sort, v => { D.sort = v; const y = scroll.y; list(true); scroll.y = y; }) : null),
      found.length ? null : el("p.empty", el("b", "No find matches these filters"), "Choose another time, area or kind."), box, more));
  add(want);
  const top = found.slice(0, 1500);
  // On the map the size stands for the place in the list, so that the first ones stand out
  D.map.show(top.map((f, i) => ({ ...f, name: f.known ? f.name : `${f.label}, ${f.country}`, score: i < 30 ? 70 - i : i < 200 ? 12 : 0 })));
  if (again) enter(D.body);
}
function one() {
  const k = D.data.kinds[D.kind], f = D.data.finds.filter(x => inKind(x) && inArea(x) && inTime(x)); if (!f.length) return null;
  const years = YEARS.map((_, i) => sum(f.map(x => x.years[i]))), total = sum(f.map(x => x.km2));
  return el("section", el("h2", `${k.name} in ${areaName()}`), el("p.hint", k.about), el("div.big", el("div", el("b", { style: `color:${colorOf(k.direction)}` }, `${round(total)} km²`), el("span", "since 2018")), el("div", el("b", fmt(f.length)), el("span", "finds")), el("div", el("b", `${fmt(100 * sum(years.slice(4)) / (sum(years) || 1))}%`), el("span", "of it since 2023"))),
    el("div.course.wide-course", bars(years, k.direction, 400, 74), el("div", YEARS.map(y => el("span", String(y))))), el("button.link", { type: "button", onclick: () => { D.kind = "all"; address(); list(true); } }, "Show every kind"));
}

export async function openList(kind, where) {
  const no = ++D.no, stop = later(() => { if (no === D.no) fill(D.panel, el("div.view", bones("list"))); });
  let ok; try { ok = await ready(); } finally { stop(); }
  if (no !== D.no) return;
  document.title = "Discover, atom121";
  clear();
  if (!ok) { fill(D.panel, el("div.view", el("h1", "Discover"), el("p.problem", { style: "margin-top:16px" }, "The results of the worldwide scan are missing. They belong in static/discover/."))); return; }
  const back = D.body && D.visited && !kind && !where;   // coming back from a find: as it was left
  if (kind || where || !back) { D.kind = kind in D.data.kinds ? kind : "all"; D.area = where && D.data.finds.some(f => f.a3 === where || slug(f.continent) === where) ? where : "all"; if (!back) { D.scroll = 0; D.shown = 0; } }
  const s = D.data.scan;
  D.body = el("div");
  const page = el("div.view.discover", el("div.intro", el("h1", "Where something unusual is happening"), el("p", `atom121 has compared all land on Earth year by year and kept only changes that lasted and that a second, independent dataset confirms. You do not need to know where to look: ${fmt(D.data.finds.length)} finds are left.`)), el("div.tools", segments("View", [["pictures", "Pictures"], ["map", "Map"]], D.view, v => { D.view = v; layout(look_at(), true); D.scroll = 0; list(true); look(); }), filters()), D.body,
    s.check ? el("p.foot", s.check, " ") : null, el("p.foot", "Unusual means: far more than in comparable places, larger than others of its kind, or suddenly faster. ", el("a", { href: "#/reliability" }, "How often are the finds right?"), " Measurements and hypotheses only, no investment advice."));
  fill(D.panel, page); list(false); scroll.y = back ? D.scroll : 0; enter(page);
  if (back) D.panel.querySelector(`[data-id="${CSS.escape(D.last || "")}"]`)?.focus({ preventScroll: true });
  look(); D.visited = true;
}
function clear() { D.map.mark(); D.map.overlay(null); D.map.imagery(null); D.map.highlight(null); }
export const keep = () => { if (D.panel.querySelector(".discover")) D.scroll = scroll.y; };

// ---------------------------------------------------------------- one find
const block = (title, ...content) => content.flat().some(Boolean) ? el("section", el("h2", title), ...content) : null;

export async function openFind(id) {
  const no = ++D.no, stop = later(() => { if (no === D.no) { fill(D.panel, el("div.view", bones("finding"))); scroll.y = 0; } });
  let f; try { f = await api("discoveries/" + encodeURIComponent(id)); } finally { stop(); }
  if (no !== D.no) return;
  D.last = f.id; document.title = `${f.name}, atom121`;
  const slot = el("div"), before = Object.entries(f.from).filter(([, v]) => v >= .03).sort((a, b) => b[1] - a[1]), h = f.history;
  const page = el("div.view", el("div.head", el("a.back", { href: "#/discover" }, icon("chevron"), "All finds"), el("b", { "aria-hidden": "true" }, f.name)),
    el("header.subject", el("p.name", f.name), el("p.sub", f.name === f.place ? null : f.place + ", ", f.region_id != null ? el("a", { href: `#/r/${f.region_id}` }, f.region) : f.region, f.region && f.region !== f.country ? ", " : null, f.region !== f.country || f.region_id == null ? el("a", { href: `#/c/${f.a3}` }, f.country) : null), el("h1", tied(f.headline)), el("p.lead", tied(f.lead))),
    f.known ? el("section.known", el("h2", "What it is"), el("p", f.known.text, " ", el("a", { href: f.known.url, target: "_blank", rel: "noopener" }, f.known.source))) : null,
    f.picture ? el("div.proof.large", pictures(f, true)) : null,
    f.listed.length ? block("Registered at this place", el("p.hint", "Plants and mines that a public register lists here. Being on the list does not prove that they caused the change."), el("ul.registered", f.listed.map(x => el("li", x.url ? el("a", { href: x.url, target: "_blank", rel: "noopener" }, x.name) : x.name, el("span", x.note))))) : null,
    chart(f.chart, f.direction),
    block("Why it stands out", el("ul.checks", f.reasons.map(r => el("li", tied(r))))),
    el("section", el("h2", "How sure is it?"), el("div.sure", el("div.steps", { role: "img", "aria-label": `${f.certainty.level} certainty` }, [1, 2, 3].map(i => el("i", { "data-on": i <= f.certainty.value }))), el("b", f.certainty.level)), el("p", f.certainty.text), el("p.record", f.certainty.kind)),
    f.readings.length ? el("section.meaning", el("h2", "What it could be"), el("p.hint", "Hypotheses from fixed rules. The explanations are not proven."), f.readings.map(reading)) : null,
    before.length ? block("What was there before", el("div.bars.plain-bars", before.map(([k, v]) => el("div", el("span", upper(f.from_names[k])), el("div.track.left", el("i", { style: `width:${100 * v}%` })), el("b", `${fmt(100 * v)}%`))))) : null,
    h ? block("The longer view", chart({ title: "Built-up land on this patch", unit: "km²", decimals: Math.max(...h) < 10 ? 1 : 0, note: "GLAD, University of Maryland, from Landsat at 30 m, every five years. A different source that counts built-up land more widely.", series: [{ name: "Built-up land", role: "main", points: h.map((v, i) => [2000 + 5 * i, v]) }] }, "none")) : null,
    f.near.length ? block("Finds nearby", el("div.findings.small", f.near.map(x => row({ ...x, picture: false })))) : null,
    slot,
    block("What this cannot show", el("ul.plain", f.limits.map(t => el("li", t)))),
    el("p.foot", "Sources: ", f.sources.map((s, i) => [i ? ", " : null, s.url ? el("a", { href: s.url, target: "_blank", rel: "noopener" }, s.name) : s.name]), ". ", el("a", { href: "#/reliability" }, "How often are the finds right?")));
  fill(D.panel, page); scroll.y = 0; D.panel.focus({ preventScroll: true }); enter(page); joined(page);
  clear();
  D.map.show([f, ...f.near].map(x => ({ ...x, score: 0 })), f.id); D.map.mark();
  // The same two moments as in the pictures. The divider comes to rest beside the find, so that nothing of it stays covered.
  // To the left of it is room for the date and the legend, but not on phones
  const width = D.map.root.clientWidth, side = width > 500 ? Math.max(.26, 190 / width) : 24 / width;
  D.map.imagery(2018, f.lon, f.lat, "recent", { until: 2025, days: f.picture || [], rest: side }); D.map.box(f.box, { side, closest: 13.5, least: 6.55 });
  if (f.marked) {
    const input = el("input", { type: "checkbox" }), o = { url: `/api/discoveries/${id}.png`, corners: f.marked.corners, title: "Changed", legend: f.marked.legend, opacity: .8 };
    input.onchange = () => D.map.overlay(input.checked ? o : null); input.checked = true; input.onchange();
    D.map.barExtra.replaceChildren(el("label.check.growth", input, "Mark the change"));
  }
  D.measure?.(slot, { lat: f.lat, lon: f.lon, radius_km: Math.min(Math.max(f.half_km, 1), 5), name: f.name }, false);
}
function reading(r) {
  return el("div.reading", el("h3", r.title), el("p.seen", el("b", "Measured: "), tied(r.seen)), el("p", el("b", "Possible explanation: "), r.text), r.against.length ? el("p.against", el("b", "Speaks against it: "), r.against.join(". ") + ".") : null, el("p.record", el("b", "Describes the present. "), r.record));
}
// Once the headline has scrolled away, the name stands next to the way back
function joined(page) {
  const t = page.querySelector("h1"), h = page.querySelector(".head");
  new IntersectionObserver(([e]) => h.toggleAttribute("data-on", !e.isIntersecting && e.boundingClientRect.top < e.rootBounds.top + 60), { root: document.querySelector(".work"), rootMargin: "-56px 0px 0px" }).observe(t);
}

// For the pages of the world, countries and regions: the first finds there. Stays empty where there are none.
export function teaser(where, title, more) {
  const box = el("div");
  api("discoveries?" + new URLSearchParams({ ...where, limit: 3 })).then(d => { if (d.finds.length) box.append(block(title, el("p.hint", "Found by the scan of all land, most unusual first."), el("div.findings", d.finds.map(row)), more && d.total > 3 ? el("p", { style: "margin-top:8px" }, el("a", { href: more }, `All ${fmt(d.total)} finds`)) : null)); }).catch(() => {});
  return box;
}

// For the search field
export const known = text => !D.data?.finds ? [] : D.data.finds.filter(f => f.name.toLowerCase().includes(text.toLowerCase())).slice(0, 3).map(f => ({ href: "/" + f.id, name: f.name, detail: f.headline }));
