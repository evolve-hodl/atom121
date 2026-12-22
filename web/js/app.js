// Pages and the panel next to the map. The address decides what is shown, so back, forward and bookmarks work:
//   #/              all findings          #/f/<id>        one finding
//   #/at/lat,lon/…  any point             #/compare, #/reliability
import { el, api, post, job, fmt, day, stated, colorOf, toast, fill, upper } from "./util.js";
import { chart, sparkline } from "./charts.js";
import { MapView } from "./map.js";
import { comparePage } from "./compare.js";
import { reliabilityPage } from "./reliability.js";

const $ = s => document.querySelector(s), panel = $(".panel"), stage = $(".stage"), page = $(".page"), work = $(".work");
const S = { data: null, info: null, map: null, theme: "all", scroll: 0, no: 0, showQuiet: false };
const go = hash => { location.hash = hash; };

// ---------------------------------------------------------------- list of findings
const inTheme = f => S.theme === "all" ? f.theme !== "own" : f.theme === S.theme;

function row(f) {
  return el("a.finding", { href: "#/f/" + f.id },
    el("div.text", el("span.name", f.name), el("strong", f.headline), el("span.note", f.note)),
    el("div.figure", f.value ? el("b", { style: `color:${f.direction === "none" ? "inherit" : colorOf(f.direction)}` }, f.value) : null, f.unit_note ? el("span", f.unit_note) : null, sparkline(f.spark, f.direction)));
}

function list() {
  const all = S.data.findings.filter(inTheme), changed = all.filter(f => f.direction !== "none" || f.readings.length && f.score >= 20), quiet = all.filter(f => !changed.includes(f)), own = S.theme === "own";
  const counts = t => S.data.findings.filter(f => t === "all" ? f.theme !== "own" : f.theme === t).length;
  fill(panel, 
    el("div.intro", el("h1", own ? "My locations" : "What changed"),
      el("p", own ? "Places you saved. Click anywhere on the map to add another one." : `${changed.length} of ${all.length} observed ${S.theme === "shipping" ? "routes and ports" : S.theme === "crops" ? "regions" : "places"} stand out right now. Largest change first, announced projects move up as their date comes closer.`)),
    el("div.filter", { role: "group", "aria-label": "Topic" }, [["all", "All"], ...Object.entries(S.data.themes)].map(([k, n]) => el("button", { type: "button", "aria-pressed": String(S.theme === k), onclick: () => { S.theme = k; S.scroll = 0; list(); panel.scrollTop = 0; S.map.show(S.data.findings.filter(inTheme)); } }, n, el("span", String(counts(k)))))),
    el("div.findings", changed.map(row)),
    quiet.length ? el("details.quiet-list", { open: own || !changed.length || S.showQuiet, ontoggle: e => { S.showQuiet = e.target.open; } }, el("summary", `${quiet.length} without a clear change`), el("div.findings", quiet.map(row))) : null,
    !all.length ? el("p.empty", S.data.refreshing.length ? "The first findings are being computed. This takes a few minutes." : own ? "No locations saved yet. Click the map or search for a place, then choose “Save this location”." : "No findings here yet.") : null,
    el("p.foot", S.data.refreshing.length ? "New data are loading in the background." : "Data are refreshed when the app starts.", " Measurements and hypotheses only, no investment advice."));
}

// ---------------------------------------------------------------- one finding
const section = (title, ...content) => content.flat().some(Boolean) ? el("section", el("h2", title), ...content) : null;

function plan(f) {
  const p = f.schedule, own = f.milestones || [];
  if (!p || !own.length) return null;
  const words = { passed: `The date passed ${p.distance}. No completion is on record here.`, soon: `Due ${p.distance}.`, later: `Due ${p.distance}.`, done: "Reported as done.", delayed: "The company reported a delay." }[p.state];
  return section("What the company said", el("p", el("b", upper(stated(p.date))), `: ${p.event}. `, words, " ", el("a", { href: p.url, target: "_blank", rel: "noopener" }, "Company source")),
    own.length > 1 ? el("details", el("summary", `All ${own.length} announcements`), el("ul.plain", own.map(m => el("li", el("b", upper(stated(m.stated))), ` ${m.kind === "announced_target" ? "Target" : m.kind === "reported_done" ? "Done" : "Delay"}: ${m.label}. `, el("a", { href: m.url, target: "_blank", rel: "noopener" }, "Source"))))) : null);
}

// The track record in two or three words, so that nobody has to read the numbers to know how much a reading is worth
const RECORD = { supported: "Better than guessing so far", chance: "No better than guessing in the past", contradicted: "Often wrong in the past", few: "Too few past cases", untested: "Not tested", description: "Describes the present" };

function readingBlock(r) {
  return el("div.reading", el("h3", r.title),
    r.seen ? el("p.seen", el("b", "Measured: "), r.seen) : null,
    el("p", el("b", "Possible explanation: "), r.text),
    r.against?.length ? el("p.against", el("b", "Speaks against it: "), r.against.join(". ") + ".") : null,
    el("p.record", el("b", `${RECORD[r.status] || "Track record"}. `), r.record),
    r.evidence?.length ? el("details", el("summary", "Measurements behind it"), el("ul.plain", r.evidence.map(t => el("li", t)))) : null);
}

function measurementTable(rows) {
  return el("table.rows", el("tbody", rows.map(m => el("tr", el("td", el("b", m.name), el("span", `${m.period}, ${m.source}`)), el("td.n", el("b", m.value), el("span", m.strength))))));
}

async function openFinding(id) {
  const no = ++S.no;
  let f;
  try { f = await api("findings/" + encodeURIComponent(id)); } catch (e) { if (no === S.no) { toast(e.message); go("/"); } return; }
  if (no !== S.no) return;
  const [first, ...others] = f.charts, related = (f.related || []).map(i => S.data.findings.find(x => x.id === i)).filter(Boolean);
  const measure = el("div.measure-slot"), place = f.theme !== "crops" && (f.half_km || f.sub.startsWith("Port"));
  fill(panel, 
    el("a.back", { href: "#/" }, "All findings"),
    el("header.subject", el("p.name", f.name), el("p.sub", f.sub), el("h1", f.headline), el("p.lead", f.summary), f.remark ? el("p.sub", f.remark) : null),
    first ? chart(first, f.direction) : null,
    f.readings.length ? el("section.meaning", el("h2", "What it could mean"), el("p.hint", "Hypotheses from fixed rules. The explanations are not proven."), f.readings.map(readingBlock))
      : f.direction !== "none" && f.theme !== "own" ? el("section.meaning", el("h2", "What it could mean"), el("p", "No rule in this app explains this change. Treat it as a measurement only.")) : null,
    f.checks.length ? section("What to check next", el("ul.checks", f.checks.map(c => el("li", c)))) : null,
    plan(f),
    related.length ? section("Related", el("div.findings.small", related.map(row))) : null,
    f.other_counts?.length ? section("What other sources counted", el("ul.plain", f.other_counts.map(o => el("li", o.text, " ", el("a", { href: o.url, target: "_blank", rel: "noopener" }, o.source))))) : null,
    others.length ? section(f.theme === "shipping" ? "The other routes" : "More measurements over time", others.map(c => chart(c, "none"))) : null,
    f.measurements.length ? section("All numbers", measurementTable(f.measurements)) : null,
    f.limits.length ? section("What this cannot show", el("ul.plain", f.limits.map(t => el("li", t)))) : null,
    place ? measure : null,
    el("p.foot", f.as_of ? `Data up to ${day(f.as_of)}. ` : "", el("a", { href: "#/reliability" }, "How reliable are these measurements?"),
      f.theme === "own" ? el("button.link", { type: "button", onclick: () => remove(f) }, "Remove from my locations") : null));
  panel.scrollTop = 0;
  S.map.show(S.data.findings, f.id); S.map.fly(f.lon, f.lat, f.zoom);
  S.map.mark(f.half_km ? [f.lat, f.lon, f.half_km] : null);
  S.map.overlay(null);
  S.map.imagery(place ? { campuses: +f.as_of.slice(0, 4) - 3, places: 2018, own: 2014 }[f.theme] ?? 2018 : null, f.lon, f.lat, f.theme === "campuses" || f.theme === "places" ? "recent" : "world");
  if (f.growth) growthToggle(f, no);
  if (place) measureForm(measure, { lat: f.lat, lon: f.lon, radius_km: Math.min(f.half_km || 3, 5), name: f.name }, no, false);
}

// Coloured pixels: where exactly it grew
async function growthToggle(f, no) {
  try {
    const g = await api("growth/" + f.id);
    if (no !== S.no) return;
    const input = el("input", { type: "checkbox" }), label = el("label.check.growth", input, "New since 2017");
    input.onchange = () => S.map.overlay(input.checked ? { ...g, title: "Built-up since" } : null);
    S.map.bar.querySelector("button").after(label); input.checked = true; input.onchange();
  } catch (e) { console.warn(e); }
}

async function remove(f) {
  if (!confirm(`Remove “${f.name}” from your locations? The stored measurements stay on this computer.`)) return;
  try { await api("places/" + encodeURIComponent(f.id), { method: "DELETE" }); await load(); S.theme = "own"; go("/"); toast("Location removed"); } catch (e) { toast(e.message); }
}

// ---------------------------------------------------------------- measuring a place
const YEARS = () => Array.from({ length: S.info.last_year - S.info.first_year + 1 }, (_, i) => S.info.last_year - i);
const choice = (name, options, value) => { const s = el("select", { name }, options.map(([v, n]) => el("option", { value: v }, n))); s.value = value; return s; };

function measureForm(slot, place, no, sizes) {
  const since = choice("since", YEARS().slice(1).map(y => [y, y]), 2018), until = choice("until", YEARS().slice(0, -1).map(y => [y, y]), S.info.last_year);
  const size = sizes ? choice("size", [1, 2, 3, 5].map(r => [r, `${2 * r} × ${2 * r} km`]), 2) : null, out = el("div.result", { "aria-live": "polite" });
  const button = el("button.primary", { type: "submit" }, "Measure change here");
  if (size) size.onchange = () => S.map.mark([place.lat, place.lon, +size.value], [place.lon, place.lat]);
  const form = el("form.measure", { onsubmit: async e => {
    e.preventDefault();
    if (+since.value >= +until.value) { fill(out, el("p.problem", "The first year must be before the second.")); return; }
    button.disabled = true; place.radius_km = size ? +size.value : place.radius_km;
    fill(out, el("p.busy", "Loading up to six satellite images and comparing them. This takes one to two minutes for a new place. You can keep using the map."));
    try {
      const r = await job("measure", { lat: place.lat, lon: place.lon, radius_km: place.radius_km, since: +since.value, until: +until.value }, () => no === S.no);
      if (r && no === S.no) result(out, r, +since.value, +until.value);
    } catch (x) { if (no === S.no) fill(out, el("p.problem", x.message)); }
    button.disabled = false;
  } }, el("div.fields", el("label", "From", since), el("label", "To", until), size ? el("label", "Area", size) : null), button);
  slot.replaceChildren(el("section", el("h2", "Compare two years yourself"), el("p.hint", "Measures what was built, cleared or flooded between two years and colours it on the map."), form, out));
  if (place.lat > 17 && place.lat < 50 && place.lon > -161 && place.lon < -65 && S.info.naip_buildings) buildingForm(slot, place, no);
}

function result(out, r, since, until) {
  const c = r.changed, built = c.newly_built, names = Object.keys(r.images);
  // Two independent models look at this. When they differ a lot, the single number would claim too much.
  const net = Math.max(0, ...Object.entries(r.areas).filter(([n]) => n === "Built-up").map(([, a]) => a.after - a.before)), unsure = built >= .05 && built > 2 * net + .05;
  const sentence = unsure ? `Uncertain: between ${fmt(net, 1)} and ${fmt(built, 1)} km² newly built from ${since} to ${until}` : built >= .05 ? `${fmt(built, built < 10 ? 2 : 0)} km² newly built between ${since} and ${until}` : `Hardly anything newly built between ${since} and ${until}`;
  const show = k => { S.map.stopSwipe(); S.map.overlay({ url: "/static/" + r.images[k], corners: r.corners, legend: r.colors[k], title: k, opacity: r.colors[k] ? .85 : 1 }); };
  const biggest = Math.max(...Object.values(r.areas).map(a => Math.abs(a.after - a.before)), .01);
  fill(out, el("h3", sentence), unsure ? el("p", "The marked patches add up to far more than the growth of built-up land. Many of them are probably changed or cleared ground, not new buildings.") : null, el("p", `Images from ${r.since.map(day).join(", ")} against ${r.until.map(day).join(", ")}. ${fmt(r.visible)}% of the area was cloud-free.`),
    el("div.filter", { role: "group", "aria-label": "Shown on the map" }, names.map(k => el("button", { type: "button", "aria-pressed": String(k === "Change"), onclick: e => { show(k); for (const b of e.currentTarget.parentNode.children) b.setAttribute("aria-pressed", String(b === e.currentTarget)); } }, k))),
    el("div.bars", Object.entries(r.areas).map(([n, a]) => { const d = a.after - a.before, w = Math.abs(d) / biggest * 50; return el("div", el("span", n), el("div.track", el("i", { style: `width:${w}%;${d < 0 ? "right:50%" : "left:50%"};background:${colorOf(d < 0 ? "down" : "up")}` })), el("b", `${fmt(d, 2, true)} km²`)); })),
    el("p.record", el("b", "Reliability: "), r.accuracy, " Check the coloured areas against the aerial images."));
  show("Change");
}

async function buildingForm(slot, place, no) {
  let years = [];
  try { years = await api(`naip?lat=${place.lat}&lon=${place.lon}`); } catch { return; }
  if (years.length < 2 || no !== S.no) return;
  const since = choice("since", years.slice(0, -1).map(y => [y, y]), years[0]), until = choice("until", years.slice(1).map(y => [y, y]), years.at(-1)), out = el("div.result", { "aria-live": "polite" }), button = el("button.secondary", { type: "submit" }, "Find new buildings");
  slot.append(el("section", el("h2", "Find single buildings (USA)"), el("p.hint", "Looks at 2 × 2 km of aerial images at 1 m per pixel and marks every roof that is new."),
    el("form.measure", { onsubmit: async e => {
      e.preventDefault();
      if (+since.value >= +until.value) { fill(out, el("p.problem", "The first year must be before the second.")); return; }
      button.disabled = true; fill(out, el("p.busy", "Loading two aerial images and detecting buildings. This takes one to two minutes."));
      try {
        const r = await job("buildings", { lat: place.lat, lon: place.lon, since: +since.value, until: +until.value }, () => no === S.no);
        if (r && no === S.no) {
          fill(out, el("h3", `${fmt(r.new_m2)} m² of new roofs in ${r.patches} patches`), el("p", `Aerial images from ${r.since} and ${r.until}, ${fmt(r.covered)}% of the area in both.`), el("p.record", el("b", "Reliability: "), r.accuracy));
          S.map.stopSwipe(); S.map.overlay({ url: "/static/" + r.images["New buildings"], corners: r.corners, legend: r.colors["New buildings"], title: "Buildings" }); S.map.fly(place.lon, place.lat, 14.6);
        }
      } catch (x) { if (no === S.no) fill(out, el("p.problem", x.message)); }
      button.disabled = false;
    } }, el("div.fields", el("label", "From", since), el("label", "To", until)), button), out));
}

function openPoint(lat, lon, name) {
  const no = ++S.no, slot = el("div"), km = f => 6371 * Math.hypot((f.lon - lon) * Math.cos(lat * Math.PI / 180), f.lat - lat) * Math.PI / 180;
  const near = S.data.findings.filter(f => km(f) < 150 && !f.sub.startsWith("Climate")).sort((a, b) => km(a) - km(b)).slice(0, 3);
  const nameInput = el("input", { name: "name", value: name, required: true, maxlength: 80 }), type = choice("category", Object.entries(S.info.categories), Object.keys(S.info.categories)[1]);
  fill(panel, el("a.back", { href: "#/" }, "All findings"),
    el("header.subject", el("p.sub", `${fmt(Math.abs(lat), 4)}° ${lat < 0 ? "S" : "N"}, ${fmt(Math.abs(lon), 4)}° ${lon < 0 ? "W" : "E"}`), el("h1", name || "Selected place"), el("p.lead", "Swipe between the aerial images on the map, or let the app measure what changed.")),
    slot,
    el("section", el("h2", "Keep an eye on it"), el("form.measure", { onsubmit: async e => {
      e.preventDefault();
      try { const r = await post("places", { lat, lon, name: nameInput.value, category: type.value, radius_km: +(slot.querySelector("[name=size]")?.value || 2) }); await load(); go("/f/" + r.id); toast("Location saved"); } catch (x) { toast(x.message); }
    } }, el("div.fields", el("label", "Name", nameInput), el("label", "Type", type)), el("button.secondary", { type: "submit" }, "Save this location"))),
    near.length ? section("Findings nearby", el("div.findings.small", near.map(row))) : null);
  panel.scrollTop = 0;
  measureForm(slot, { lat, lon, radius_km: 2, name }, no, true);
  S.map.show(S.data.findings, null); S.map.mark([lat, lon, 2], [lon, lat]); S.map.overlay(null);
  S.map.imagery(2017, lon, lat);
  S.map.fly(lon, lat, Math.max(S.map.map.getZoom(), 13));
}

// ---------------------------------------------------------------- search
function search() {
  const input = $("#search"), hits = $(".hits"), form = $(".search");
  const at = (lat, lon, name) => { hits.hidden = true; input.blur(); go(`/at/${lat.toFixed(5)},${lon.toFixed(5)}/${encodeURIComponent(name)}`); };
  const item = (title, detail, act) => el("li", el("button", { type: "button", onclick: act }, el("b", title), el("span", detail)));
  const known = text => S.data.findings.filter(f => (f.name + " " + f.sub).toLowerCase().includes(text.toLowerCase())).slice(0, 5).map(f => item(f.name, f.headline, () => { hits.hidden = true; input.value = ""; go("/f/" + f.id); }));
  if (innerWidth < 760) input.placeholder = "Search";
  input.oninput = () => { const t = input.value.trim(), k = t.length > 1 ? known(t) : []; hits.replaceChildren(...k, ...(t.length > 1 ? [item(`Search the world for “${t}”`, "Press Enter", () => form.requestSubmit())] : [])); hits.hidden = t.length < 2; };
  form.onsubmit = async e => {
    e.preventDefault();
    const t = input.value.trim(), c = t.match(/^(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)$/);
    if (c && Math.abs(c[1]) <= 80 && Math.abs(c[2]) <= 180) return at(+c[1], +c[2], "");
    if (t.length < 2) return;
    hits.hidden = false; hits.replaceChildren(el("li.info", "Searching"));
    try { const r = await api("search?q=" + encodeURIComponent(t)); if (r.length === 1 && !known(t).length) return at(r[0].lat, r[0].lon, r[0].name); hits.replaceChildren(...known(t), ...r.map(h => item(h.name, h.detail, () => at(h.lat, h.lon, h.name)))); if (!hits.children.length) hits.replaceChildren(el("li.info", `Nothing found for “${t}”. Try a more specific name or coordinates.`)); }
    catch (x) { hits.replaceChildren(el("li.info", x.message)); }
  };
  document.addEventListener("pointerdown", e => { if (!form.contains(e.target)) hits.hidden = true; });
  form.addEventListener("keydown", e => {
    if (e.key === "Escape") hits.hidden = true;
    const all = [input, ...hits.querySelectorAll("button")], i = all.indexOf(document.activeElement), d = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (d && !hits.hidden) { e.preventDefault(); all[(i + d + all.length) % all.length].focus(); }
  });
}

// ---------------------------------------------------------------- routing
async function route() {
  const [, kind = "", a = "", b = ""] = location.hash.slice(1).split("/"), full = ["compare", "reliability"].includes(kind);
  work.hidden = full; page.hidden = !full;
  for (const l of document.querySelectorAll("nav a")) l.toggleAttribute("aria-current", l.dataset.page === (full ? kind : "map"));
  if (full) { const no = ++S.no; page.replaceChildren(el("p.busy", "Loading")); page.scrollTop = 0; try { const c = await (kind === "compare" ? comparePage() : reliabilityPage()); if (no === S.no) page.replaceChildren(c); } catch (e) { if (no === S.no) page.replaceChildren(el("p.problem", e.message)); } return; }
  if (kind === "f") return openFinding(decodeURIComponent(a));
  const [lat, lon] = a.split(",").map(Number);
  if (kind === "at" && Math.abs(lat) <= 80 && Math.abs(lon) <= 180) { let name = ""; try { name = decodeURIComponent(b); } catch { /* damaged link */ } return openPoint(lat, lon, name); }
  ++S.no; list(); panel.scrollTop = S.scroll;
  S.map.show(S.data.findings.filter(inTheme)); S.map.mark(); S.map.overlay(null); S.map.imagery(null); if (S.visited) S.map.world(); 
}

async function load() { S.data = await api("findings"); }

async function start() {
  try { [S.info] = await Promise.all([api("map"), load()]); } catch (e) { fill(panel, el("p.problem", e.message)); return; }
  S.map = new MapView(stage, S.info, { select: id => go("/f/" + id), point: (lat, lon, name) => go(`/at/${lat},${lon}/${encodeURIComponent(name)}`) });
  panel.addEventListener("scroll", () => { if (!location.hash.slice(2)) S.scroll = panel.scrollTop; });
  search();
  addEventListener("hashchange", () => { S.visited = true; route(); });
  await route();
  // While the server refreshes data in the background, pick up what is new without disturbing an open finding
  const poll = async () => {
    if (!S.data.refreshing.length) return;
    const before = JSON.stringify(S.data.findings);
    try { await load(); } catch { return setTimeout(poll, 15000); }
    if (!location.hash.slice(2) && JSON.stringify(S.data.findings) !== before) { const y = panel.scrollTop; list(); panel.scrollTop = y; S.map.show(S.data.findings.filter(inTheme)); }
    setTimeout(poll, 8000);
  };
  setTimeout(poll, 4000);
}
start();
