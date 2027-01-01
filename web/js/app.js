// Pages and the panel next to the map. The address decides what is shown, so back, forward and bookmarks work:
//   #/              start page            #/world, #/c/<country>, #/r/<region>
//   #/discover      finds of the scan     #/d/<id>        one find
//   #/places        observed places       #/f/<id>        one finding
//   #/sites/…       site search           #/site/lat,lon   one square of it
//   #/at/lat,lon/…  any point             #/countries, #/compare, #/reliability, #/about
import { el, api, post, job, fmt, day, stated, colorOf, toast, beckon, fill, upper, tied, icon, enter, shake, segments, bones, later, busy, ask, clearField, calm, layout, scroll } from "./util.js";
import { chart, sparkline, yearly } from "./charts.js";
import { MapView } from "./map.js";
import { comparePage } from "./compare.js";
import { reliabilityPage } from "./reliability.js";
import * as world from "./world.js";
import * as discover from "./discover.js";
import * as locate from "./locate.js";
import { homePage } from "./home.js";
import { countriesPage } from "./countries.js";
import { aboutPage } from "./about.js";

const $ = s => document.querySelector(s), panel = $(".panel"), stage = $(".stage"), page = $(".page"), work = $(".work");
const S = { data: null, info: null, map: null, theme: "all", scroll: 0, no: 0, showQuiet: false };
const go = hash => { location.hash = hash; };

// ---------------------------------------------------------------- list of findings
const inTheme = f => S.theme === "all" ? f.theme !== "own" : f.theme === S.theme;

function row(f) {
  return el("a.finding", { href: "#/f/" + f.id, "data-id": f.id, onpointerenter: e => { if (e.pointerType === "mouse") S.map.highlight(f.id); }, onpointerleave: () => S.map.highlight(null), onfocus: e => { if (e.target.matches(":focus-visible")) S.map.highlight(f.id); }, onblur: () => S.map.highlight(null) },
    el("div.text", el("span.name", f.name), el("strong", tied(f.headline)), el("span.note", f.note)),
    el("div.figure", f.value ? el("b", { style: `color:${f.direction === "none" ? "inherit" : colorOf(f.direction)}` }, f.value) : null, f.unit_note ? el("span", f.unit_note) : null, sparkline(f.spark, f.direction)));
}

// Short names, so that the choice fits on one line. The full name is the tooltip.
const SHORT = { campuses: "Campuses", places: "Cities", shipping: "Shipping", crops: "Crops", own: "Saved" };
const view = (...content) => { const v = el("div.view", content); fill(panel, v); return v; };

function list() {
  const all = S.data.findings.filter(inTheme), changed = all.filter(f => f.direction !== "none" || f.readings.length && f.score >= 20), quiet = all.filter(f => !changed.includes(f)), own = S.theme === "own";
  // The topic bar stays in place while the rest changes, so its marker can slide
  if (!S.list?.isConnected) {
    const topic = segments("Topic", [["all", "All"], ...Object.entries(S.data.themes).map(([k, n]) => [k, SHORT[k] || n, n])], S.theme, t => { S.theme = t; S.scroll = 0; list(); scroll.y = 0; enter(S.list); S.map.show(S.data.findings.filter(inTheme)); });
    S.intro = el("div.intro"); S.list = el("div");
    view(S.intro, el("div.topic", topic), S.list);
  }
  fill(S.intro, el("h1", own ? "My locations" : "What changed"),
      el("p", own ? "Places you saved. Click anywhere on the map to add another one." : `${changed.length} of ${all.length} observed ${S.theme === "shipping" ? "routes and ports" : S.theme === "crops" ? "regions" : "places"} stand out right now. Largest change first, announced projects move up as their date comes closer.`));
  fill(S.list,
    el("div.findings", changed.map(row)),
    quiet.length ? el("details.quiet-list", { open: own || !changed.length || S.showQuiet, ontoggle: e => { S.showQuiet = e.target.open; } }, el("summary", `${quiet.length} without a clear change`), el("div.findings", quiet.map(row))) : null,
    !all.length ? el("p.empty", S.data.refreshing.length ? [el("b", "The first findings are being computed"), "This takes a few minutes. They appear here by themselves."] : own ? [el("b", "No locations saved yet"), "Click the map or search for a place, then choose “Save this location”."] : "No findings here yet.") : null,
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

// The way back, which stays at the top. Once the headline has scrolled away, the name stands next to it.
function header(name) {
  const h = el("div.head", el("a.back", { href: "#/places" }, icon("chevron"), "All places"), el("b", { "aria-hidden": "true" }, name));
  setTimeout(() => { const t = panel.querySelector("h1"); if (t && h.isConnected) new IntersectionObserver(([e]) => h.toggleAttribute("data-on", !e.isIntersecting && e.boundingClientRect.top < e.rootBounds.top + 60), { root: document.querySelector(document.body.dataset.view === "story" ? ".work" : ".panel"), rootMargin: "-56px 0px 0px" }).observe(t); });
  return h;
}

async function openFinding(id) {
  const no = ++S.no, stop = later(() => { if (no === S.no) { view(bones("finding")); scroll.y = 0; } });
  let f;
  try { f = await api("findings/" + encodeURIComponent(id)); stop(); } catch (e) { stop(); if (no === S.no) { toast(e.message); go("/places"); } return; }
  if (no !== S.no) return;
  const [first, ...others] = f.charts, related = (f.related || []).map(i => S.data.findings.find(x => x.id === i)).filter(Boolean);
  const measure = el("div.measure-slot"), place = f.theme !== "crops" && (f.half_km || f.sub.startsWith("Port"));
  document.title = `${f.name}, atom121`;
  const shown = view(
    header(f.name),
    el("header.subject", el("p.name", f.name), el("p.sub", f.sub), el("h1", tied(f.headline)), el("p.lead", f.summary), f.remark ? el("p.sub", f.remark) : null),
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
  scroll.y = 0; panel.focus({ preventScroll: true }); enter(shown);
  S.map.show(S.data.findings, f.id); S.map.fly(f.lon, f.lat, f.half_km ? Math.min(f.zoom, S.map.whole(f.lat, f.half_km)) : f.zoom);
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
    S.map.barExtra.replaceChildren(label);
    if (!S.map.map.getLayer("result")) { input.checked = true; input.onchange(); }  // a result of its own may lie there already
  } catch (e) { console.warn(e); }
}

async function remove(f) {
  if (!await ask(`Remove “${f.name}”?`, "It disappears from your locations. The stored measurements stay on this computer.", "Remove")) return;
  try { await api("places/" + encodeURIComponent(f.id), { method: "DELETE" }); await load(); S.theme = "own"; go("/places"); toast("Location removed", true); } catch (e) { toast(e.message); }
}

// ---------------------------------------------------------------- measuring a place
// Slow work goes on when its page is left. Whoever comes back to the place finds it again, and a message says when it is done.
const tasks = new Map();
const WORK = {  // title, what is loaded, what to expect, after how many minutes that is no longer true, what the message says
  measure: ["Comparing satellite images", "Up to twelve images, light at night and a yearly summary of all images are loaded.", "A new place takes a few minutes, a large area longer.", 5, "comparison ready."],
  all_buildings: ["Mapping all buildings", "Google's map or up to 24 satellite images are loaded.", "This usually takes one to two minutes.", 3, "map of all buildings ready."],
  buildings: ["Looking for new roofs", "Two aerial images are loaded and compared.", "This takes one to two minutes.", 3, "search for new roofs done."],
};

// Returns begun, what was already asked for here, and start(data). show(result, data) is called on the page that is open when the work is done.
function slowly(kind, place, no, out, button, show) {
  const key = `${kind} ${place.lat} ${place.lon}`, [title, loads, usual, long, ready] = WORK[kind], begun = tasks.get(key);
  const follow = async t => {
    const box = busy(t.since), stay = " You can leave this page. The result waits here, and a message tells you when it is done.";
    t.told = () => t.now.state === "waiting" ? box.say("Waiting for another measurement", "", "Only one runs at a time. This one starts by itself once the other is done." + stay)
      : box.say(title, t.now.step || loads, (Date.now() - t.running > long * 60e3 ? "Still running. It takes as long as the image service needs to deliver the images." : usual) + stay);
    t.told(); button.disabled = true; fill(out, box);
    let r, problem;
    try { r = await t.end; } catch (e) { problem = e.message; }
    if (no !== S.no) return;
    tasks.delete(key); t.close?.(); button.disabled = false;
    if (problem) fill(out, el("p.problem", problem)); else { show(r, t.data); enter(out); }
  };
  const start = data => {
    const t = { data, since: Date.now(), running: Date.now(), now: { state: "running" } }, href = location.hash, name = place.name || `${fmt(place.lat, 2)}, ${fmt(place.lon, 2)}`;
    tasks.set(key, t);
    t.end = job(kind, { lat: place.lat, lon: place.lon, ...data }, j => { if (j.state !== t.now.state) t.running = Date.now(); t.now = j; t.told(); });
    follow(t);
    // The open page comes first. If the task is still here afterwards, nobody has seen the result. The message stays until the place is opened.
    const tell = (text, ok) => { beckon("Done: " + name); setTimeout(() => { if (tasks.get(key) === t) t.close = toast([`${name}: ${text} `, el("a", { href }, "Open the place")], ok, true); }); };
    t.end.then(() => tell(ready, true), e => tell(e.message, false));
  };
  if (begun) follow(begun);
  return { begun: begun?.data, start };
}

// A result takes the place of the images to compare, and of what was marked on them
function lay(o) { const mark = S.map.barExtra.querySelector("input"); if (mark) mark.checked = false; S.map.stopSwipe(); S.map.overlay(o); }

// Where the map lies above the text, the way back up to the coloured result
const upwards = () => document.body.dataset.view === "story" ? el("button.secondary.up", { type: "button", onclick: () => work.scrollTo({ top: 0, behavior: calm() ? "auto" : "smooth" }) }, "Show it on the map") : null;
const YEARS = () => Array.from({ length: S.info.last_year - S.info.first_year + 1 }, (_, i) => S.info.last_year - i);
const choice = (name, options, value) => { const s = el("select", { name }, options.map(([v, n]) => el("option", { value: v }, n))); s.value = value; return s; };

function measureForm(slot, place, no, sizes) {
  const since = choice("since", YEARS().slice(1).map(y => [y, y]), 2018), until = choice("until", YEARS().slice(0, -1).map(y => [y, y]), S.info.last_year);
  const size = sizes ? choice("size", [1, 2, 3, 5].map(r => [r, `${2 * r} × ${2 * r} km`]), 2) : null, out = el("div.result", { "aria-live": "polite" });
  const button = el("button.primary", { type: "submit" }, "Measure change here"), task = slowly("measure", place, no, out, button, (r, d) => result(out, r, d.since, d.until)), old = task.begun;
  // Single buildings are an extra: it only works with Sentinel-2 and on smaller areas, and takes longer
  const about = S.info.single_buildings, single = el("input", { type: "checkbox", name: "single" }), extra = el("label.check", single, "Also look for single new buildings (takes longer)");
  const fits = () => { extra.hidden = !about || +since.value < about.first_year || (size ? +size.value : place.radius_km) > about.largest_km; };
  if (old) { since.value = old.since; until.value = old.until; single.checked = !!old.single; }
  // The whole square has to be visible, a large one does not fit on the map from nearby
  const fit = zoom => { S.map.mark([place.lat, place.lon, +size.value], [place.lon, place.lat]); S.map.fly(place.lon, place.lat, Math.min(zoom, S.map.whole(place.lat, +size.value))); };
  if (size) { size.onchange = () => { fits(); fit(S.map.map.getZoom()); }; if (old) { size.value = old.radius_km; fit(13); } }
  since.onchange = fits; fits();
  const form = el("form.measure", { onsubmit: e => {
    e.preventDefault();
    if (+since.value >= +until.value) { fill(out, el("p.problem", "The first year must be before the second.")); shake(since); return; }
    task.start({ radius_km: size ? +size.value : place.radius_km, since: +since.value, until: +until.value, single: single.checked && !extra.hidden });
  } }, el("div.fields", el("label", "From", since), el("label", "To", until), size ? el("label", "Area", size) : null), extra, button);
  slot.replaceChildren(el("section", el("h2", "Compare two years yourself"), el("p.hint", "Measures what was built, cleared or flooded between two years and colours it on the map."), form, out));
  if (place.lat > 17 && place.lat < 50 && place.lon > -161 && place.lon < -65 && S.info.naip_buildings) buildingForm(slot, place, no);
  allBuildingsForm(slot, place, no);
}

// What finished maps (atom/known.py) and trees of our own (atom/kinds.py) know about the place: which of the new land is a solar park, and where forest was lost
const LOST = "#dc6c9a", size = v => `${fmt(v, v < 10 ? 2 : 0)} km²`;
const when = y => !y.length ? "at an unknown time" : y.length < 2 ? `around ${y[0]}` : y[1] - y[0] > 1 ? `between ${y[0]} and ${y[1]}` : `in ${y[0]} or ${y[1]}`;
const power = mw => mw ? `, ${fmt(mw, mw < 10 ? 1 : 0)} MW` : "";
function solarText(s) {  // what is new, and what else the registers know
  const { parks, listed } = s, n = parks.length, all = parks.reduce((a, p) => a + p.km2, 0), them = n > 1 ? "them" : "it", some = (list, text) => list.slice(0, 4).map(text).join("; ") + (list.length > 4 ? `; and ${list.length - 4} more` : "");
  const start = (building, year) => building ? `still being built in ${s.reports}` : `running since ${year}`, built = p => p.by === "model" ? "recognised in the images, not in the registers" : p.building || p.by === "report" ? start(p.building, p.years[0]) : `built ${when(p.years)}`, reported = parks.filter(p => p.by === "report").length, alone = parks.filter(p => p.by === "model").length;
  return [[n === 1 ? `${size(all)} of it is a solar park${parks[0].name ? ": " + parks[0].name : ""}${power(parks[0].mw)}, ${built(parks[0])}.`
    : n ? `${size(all)} of it are ${n} solar parks: ${some(parks, p => `${p.name || "one without a known name"}${power(p.mw)}, ${size(p.km2)}, ${built(p)}`)}.` : null,
    reported ? `${n === 1 ? "It has" : reported === n ? "They have" : reported === 1 ? "One of them has" : `${reported} of them have`} no outline yet, so the area is what the models marked near the place named in a report.${alone ? ` The ${alone > 1 ? "parks" : "one"} without a name may be part of ${reported > 1 ? "them" : "it"}.` : ""}` : null,
    s.maybe >= .005 ? `${n ? "Another " : ""}${size(s.maybe)} look like a solar park, but no register knows it. Only about half of such areas are one.` : null,
    n && s.beside >= Math.max(.01, .1 * all) ? `Another ${size(s.beside)} of new land touch ${them} and may belong to ${them}.` : null],
  [listed.length ? `Reports name ${listed.length > 1 ? `${listed.length} ${n ? "more " : ""}solar parks` : `${n ? "another" : "a"} solar park`} here that could not be measured: ${some(listed, p => `${p.name}${power(p.mw)}, ${start(p.building, p.year)}`)}.` : null,
    s.standing ? `${s.standing === 1 ? "Another solar park here is" : `${s.standing} other solar parks here are`} older or of unknown age and not counted.` : null]].map(x => x.filter(Boolean).join(" "));
}
function forestText(f, until, led) {  // led: the headline has the area already
  const last = f.from + f.by_year.length - 1, only = f.first == null, own = f.own == null ? null : f.hidden > 90 ? `${only ? "Clouds" : "After that, clouds"} hid the forest in the images.`
    : (f.own >= .005 ? only ? `The images show ${size(f.own)} of lost forest.` : `After that, another ${size(f.own)} are gone in the images.` : `${only ? "The images show no" : "After that, the images show no more"} lost forest.`) + (f.hidden >= 10 ? ` Clouds hid ${fmt(f.hidden)}% of it.` : "");
  if (only) return [`The forest map covers ${f.from} to ${last}, so it says nothing about this period.`, own].filter(Boolean).join(" ");
  const years = f.first === f.last ? `in ${f.first}` : `from ${f.first} to ${f.last}`, part = `${f.share < 1 ? "less than 1" : fmt(f.share)}% of what stood here in 2000`, main = f.causes.filter(([, share]) => share >= 25).slice(0, 2).map(([name, share]) => `${name} (${fmt(share)}%)`);
  return [led && !(f.own >= .005) ? `That is ${part}, lost ${years}.` : f.km2 < .005 ? `No forest was lost ${years}.` : `${size(f.km2)} of forest were lost ${years}, ${part}.`,
    f.km2 >= .005 && main.length ? `Main cause${main.length > 1 ? "s" : ""}: ${main.join(" and ")}.` : null, until > last ? `The forest map ends in ${last}.` : null, own].filter(Boolean).join(" ");
}
const forestChart = f => f.by_year.reduce((a, v) => a + v, 0) < .01 ? null : yearly({ title: "Forest lost in the year", unit: "km²", pts: f.by_year.map((v, i) => [f.from + i, v]), from: f.first, to: f.last, color: LOST,
  inside: f.first === f.last ? String(f.first) : `${f.first} to ${f.last}`, outside: "Other years", note: "Landsat, 30 m. Trees taller than 5 m, before regrowth. The causes come from a map with squares of 1 km. Years before 2015 are counted less completely." });

function result(out, r, since, until) {
  const c = r.changed, built = c.newly_built + (c.new_solar ?? 0), names = Object.keys(r.images), solar = r.known?.solar, forest = r.known?.forest, lostForest = c.forest_lost ?? 0;
  // Two independent models look at this. When they differ a lot, the single number would claim too much.
  const net = Math.max(0, ...Object.entries(r.areas).filter(([n]) => n === "Built-up").map(([, a]) => a.after - a.before)), all = r.combined, unsure = !all && built >= .05 && built > 2 * net + .05;
  const sentence = unsure ? `Uncertain: between ${fmt(net, 1)} and ${fmt(built, 1)} km² newly built from ${since} to ${until}` : built >= .05 ? `${fmt(built, built < 10 ? 2 : 0)} km² newly ${all ? "developed" : "built"} between ${since} and ${until}` : `Hardly anything newly ${all ? "developed" : "built"} between ${since} and ${until}`;
  const trees = !unsure && lostForest >= .05 && lostForest > built;  // the headline names what changed most
  const [parks, more] = solar ? solarText(solar) : [], woods = forest ? forestText(forest, until, trees) : r.known?.unread.includes("forest") ? "The forest map could not be loaded this time." : "";
  const show = k => { lay({ url: "/static/" + r.images[k], corners: r.corners, legend: r.colors[k], title: k, opacity: r.colors[k] ? .85 : 1 }); };
  const biggest = Math.max(...Object.values(r.areas).map(a => Math.abs(a.after - a.before)), .01), second = r.second_opinion, open = second?.not_confirmed_km2 ?? 0;
  const lost = all && { change: "The yearly summary", night: "Light at night", "change,night": "The yearly summary and light at night" }[all.unread];
  fill(out, el("h3", trees ? `${size(lostForest)} of forest lost between ${since} and ${until}` : sentence), ...(trees ? [woods, `${sentence}. ${parks ?? ""}`, more] : [parks, more, woods]).filter(Boolean).map(x => el("p", x)), open >= .05 ? el("p", `Another ${fmt(open, open < 10 ? 2 : 0)} km² look new in the images, but hardly changed in a second source that sums up all optical and radar images of ${second.since} and of ${second.until}.`, second.complete ? null : ` It ends in ${second.until}, so what was built later cannot be confirmed yet.`) : null, unsure ? el("p", "The marked patches add up to far more than the growth of built-up land. Many of them are probably changed or cleared ground, not new buildings.") : null, all ? el("p", `Newly developed land means buildings, roads, building sites and solar parks. It was judged ${all.network ? "by two models " : ""}from ${all.before.length === 1 ? "one image pair" : `${all.before.length} image pairs`} of the same season${all.night ? `, light at night${all.night[1] < until ? ` (until ${all.night[1]})` : ""}` : ""}${all.change ? " and a yearly summary of all optical and radar images" : ""}.`, all.change === until ? null : all.change ? ` The summary of ${until} is not out yet, so the one of ${all.change} was used. What was built since then is found less often.` : all.unread?.includes("change") ? null : " There is no yearly summary for this place and period, so expect more false patches.", lost ? ` ${lost} could not be loaded this time, so expect more false patches. Measure again for a better result.` : null) : null, el("p", `${all ? "Everything else: images" : "Images"} from ${r.since.map(day).join(", ")} against ${r.until.map(day).join(", ")}. ${fmt(r.visible)}% of the area was cloud-free.`),
    segments("Shown on the map", names.map(k => [k, k]), "Change", show), upwards(),
    el("div.bars", Object.entries(r.areas).map(([n, a]) => { const d = a.after - a.before, w = Math.abs(d) / biggest * 50; return el("div", el("span", n), el("div.track", el("i", { style: `width:${w}%;${d < 0 ? "right:50%" : "left:50%"};background:${colorOf(d < 0 ? "down" : "up")}` })), el("b", `${fmt(d, 2, true)} km²`)); })),
    forest ? forestChart(forest) : null,
    el("p.record", el("b", "Reliability: "), r.accuracy, " Check the coloured areas against the aerial images."));
  show("Change");
}

// Every building of a year at 2.5 m: Google's yearly map where it exists, a network of our own elsewhere (atom/all_buildings.py)
async function allBuildingsForm(slot, place, no) {
  let about;
  try { about = await api(`all_buildings?lat=${place.lat}&lon=${place.lon}`); } catch { return; }
  if (!about.years.length || no !== S.no) return;
  const google = about.source === "google", newest = about.years.slice().reverse(), until = choice("until", newest.map(y => [y, y]), newest[0]), size = choice("size", [1, 2, 3].map(r => [r, `${2 * r} × ${2 * r} km`]), 1);
  const since = google ? choice("since", [["", "None"], ...about.years.slice(0, -about.gap).map(y => [y, y])], "") : null, out = el("div.result", { "aria-live": "polite" }), button = el("button.secondary", { type: "submit" }, "Show all buildings");
  const area = v => v < 1000 ? `${fmt(v, v < 10 ? 1 : 0)} hectares` : `${fmt(v / 100, 2)} km²`;
  const task = slowly("all_buildings", place, no, out, button, r => {
    fill(out, el("h3", r.since ? `${area(r.new_hectares)} of new buildings between ${r.since} and ${r.until}` : `${area(r.hectares)} covered by buildings in ${r.until}`),
      el("p", r.since ? `In ${r.until}, buildings covered ${area(r.hectares)} in all. ` : null, r.source === "google" ? "From Google's yearly map of buildings (Open Buildings 2.5D Temporal, CC BY 4.0), which was made from satellite images."
        : `Recognised by a network of this app in the average of ${r.images} clear satellite images from ${day(r.days[0])} to ${day(r.days[1])}. Google's map does not cover this place.`, r.seen < 99 ? ` The map covers ${fmt(r.seen)}% of the area.` : null),
      el("p.record", el("b", "Reliability: "), r.accuracy, " Houses that stand close together run into one another."), upwards());
    lay({ url: "/static/" + r.image, corners: r.corners, legend: r.colors, title: "All buildings" }); S.map.fly(place.lon, place.lat, Math.min(14.6, S.map.whole(place.lat, +size.value)));
  });
  if (task.begun) { until.value = task.begun.until; size.value = task.begun.radius_km; if (since) since.value = task.begun.since ?? ""; }
  slot.append(el("section", el("h2", "See all buildings"), el("p.hint", google ? "Every building of a year, from Google's map for 2016 to 2023. Choose an earlier year as well to see what is new." : "Every building of a year, recognised in satellite images. It shows what stands there, not what is new."),
    el("form.measure", { onsubmit: e => {
      e.preventDefault();
      if (since?.value && +until.value - +since.value < about.gap) { fill(out, el("p.problem", `The two years must be at least ${about.gap} years apart.`)); shake(since); return; }
      task.start({ radius_km: +size.value, until: +until.value, since: since?.value ? +since.value : null });
    } }, el("div.fields", since ? el("label", "New since", since) : null, el("label", "Year", until), el("label", "Area", size)), button), out));
}

async function buildingForm(slot, place, no) {
  let years = [];
  try { years = await api(`naip?lat=${place.lat}&lon=${place.lon}`); } catch { return; }
  if (years.length < 2 || no !== S.no) return;
  const since = choice("since", years.slice(0, -1).map(y => [y, y]), years[0]), until = choice("until", years.slice(1).map(y => [y, y]), years.at(-1)), out = el("div.result", { "aria-live": "polite" }), button = el("button.secondary", { type: "submit" }, "Find new buildings");
  const task = slowly("buildings", place, no, out, button, r => {
    fill(out, el("h3", `${fmt(r.new_m2)} m² of new roofs in ${r.patches} patches`), el("p", `Aerial images from ${r.since} and ${r.until}, ${fmt(r.covered)}% of the area in both.`), el("p.record", el("b", "Reliability: "), r.accuracy), upwards());
    lay({ url: "/static/" + r.images["New buildings"], corners: r.corners, legend: r.colors["New buildings"], title: "Buildings" }); S.map.fly(place.lon, place.lat, 14.6);
  });
  if (task.begun) { since.value = task.begun.since; until.value = task.begun.until; }
  slot.append(el("section", el("h2", "Find single buildings (USA)"), el("p.hint", "Looks at 2 × 2 km of aerial images at 1 m per pixel and marks every roof that is new."),
    el("form.measure", { onsubmit: e => {
      e.preventDefault();
      if (+since.value >= +until.value) { fill(out, el("p.problem", "The first year must be before the second.")); shake(since); return; }
      task.start({ since: +since.value, until: +until.value });
    } }, el("div.fields", el("label", "From", since), el("label", "To", until)), button), out));
}

function openPoint(lat, lon, name) {
  const no = ++S.no, slot = el("div"), km = f => 6371 * Math.hypot((f.lon - lon) * Math.cos(lat * Math.PI / 180), f.lat - lat) * Math.PI / 180;
  const near = S.data.findings.filter(f => km(f) < 150 && !f.sub.startsWith("Climate")).sort((a, b) => km(a) - km(b)).slice(0, 3);
  document.title = `${name || "Selected place"}, atom121`;
  const nameInput = el("input", { name: "name", value: name, maxlength: 80, "aria-describedby": "save-problem" }), save = el("button.secondary", { type: "submit" }, "Save this location"), problem = el("div.result", { id: "save-problem", "aria-live": "polite" }), type = choice("category", Object.entries(S.info.categories), Object.keys(S.info.categories)[1]);
  nameInput.oninput = () => { nameInput.removeAttribute("aria-invalid"); problem.replaceChildren(); };
  const shown = view(header(name || "Selected place"),
    el("header.subject", el("p.sub", `${fmt(Math.abs(lat), 4)}° ${lat < 0 ? "S" : "N"}, ${fmt(Math.abs(lon), 4)}° ${lon < 0 ? "W" : "E"}`), el("h1", name || "Selected place"), el("p.lead", "Swipe between the aerial images on the map, or let the app measure what changed.")),
    slot,
    el("section", el("h2", "Keep an eye on it"), el("form.measure", { onsubmit: async e => {
      e.preventDefault();
      if (!nameInput.value.trim()) { nameInput.setAttribute("aria-invalid", "true"); fill(problem, el("p.problem", "Enter a name, so that you find this place again.")); shake(nameInput); nameInput.focus(); return; }
      save.disabled = true; save.textContent = "Saving";
      try { const r = await post("places", { lat, lon, name: nameInput.value.trim(), category: type.value, radius_km: +(slot.querySelector("[name=size]")?.value || 2) }); await load(); go("/f/" + r.id); toast("Location saved", true); } catch (x) { save.disabled = false; save.textContent = "Save this location"; fill(problem, el("p.problem", x.message)); }
    }, novalidate: true }, el("div.fields", el("label", "Name", nameInput), el("label", "Type", type)), save, problem)),
    near.length ? section("Findings nearby", el("div.findings.small", near.map(row))) : null);
  scroll.y = 0; panel.focus({ preventScroll: true }); enter(shown);
  S.map.show(S.data.findings, null); S.map.mark([lat, lon, 2], [lon, lat]); S.map.overlay(null);
  S.map.imagery(2017, lon, lat);
  S.map.fly(lon, lat, Math.max(S.map.map.getZoom(), 13));
  measureForm(slot, { lat, lon, radius_km: 2, name }, no, true);
}

// ---------------------------------------------------------------- search
function search() {
  const input = $("#search"), hits = $(".hits"), form = $(".search");
  // What was searched for has done its job once a page opens
  const empty = () => { input.value = ""; form.dataset.list = "own"; hits.hidden = true; hits.replaceChildren(); };
  addEventListener("hashchange", empty);
  const at = (lat, lon, name) => { empty(); input.blur(); go(`/at/${lat.toFixed(5)},${lon.toFixed(5)}/${encodeURIComponent(name)}`); };
  const item = (title, detail, act) => el("li", el("button", { type: "button", onclick: act }, el("b", title), el("span", detail)));
  const areas = text => [...world.known(text), ...discover.known(text)].map(a => item(a.name, a.detail, () => { empty(); go(a.href); }));
  const known = text => S.data.findings.filter(f => (f.name + " " + f.sub).toLowerCase().includes(text.toLowerCase())).slice(0, 5).map(f => item(f.name, f.headline, () => { empty(); go("/f/" + f.id); }));
  if (innerWidth < 760) input.placeholder = "Search";
  input.oninput = () => { form.dataset.list = "own"; const t = input.value.trim(), k = t.length > 1 ? [...areas(t), ...known(t)] : []; hits.replaceChildren(...k, ...(t.length > 1 ? [item(`Search the world for “${t}”`, "Press Enter", () => form.requestSubmit())] : [])); hits.hidden = t.length < 2; };
  form.onsubmit = async e => {
    e.preventDefault();
    const t = input.value.trim(), c = t.match(/^(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)$/);
    if (c && Math.abs(c[1]) <= 80 && Math.abs(c[2]) <= 180) return at(+c[1], +c[2], "");
    if (t.length < 2) return;
    form.dataset.list = "world"; hits.hidden = false; hits.replaceChildren(el("li.info", el("span.wait", "Searching")));
    const late = () => input.value.trim() !== t;  // typed on or moved on to another page in the meantime
    try { const r = await api("search?q=" + encodeURIComponent(t)); if (late()) return; if (r.length === 1 && !known(t).length) return at(r[0].lat, r[0].lon, r[0].name); hits.replaceChildren(...known(t), ...r.map(h => item(h.name, h.detail, () => at(h.lat, h.lon, h.name)))); if (!hits.children.length) hits.replaceChildren(el("li.info", `Nothing found for “${t}”. Try a more specific name or coordinates.`)); }
    catch (x) { if (!late()) hits.replaceChildren(el("li.info", x.message)); }
  };
  $(".search .clear").onclick = () => clearField(input);
  // Countries, regions and finds are only loaded by the pages that show them. Whoever searches needs them on every page.
  let complete = false;
  const load = async () => { if (complete) return; const r = await Promise.allSettled([world.ready(), discover.all()]); complete = r.every(x => x.value); if (document.activeElement === input && form.dataset.list !== "world") input.oninput(); };
  input.onfocus = () => { load(); if (hits.children.length && input.value.trim().length > 1) hits.hidden = false; };
  document.addEventListener("keydown", e => { if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && !e.target.closest?.("input, select, textarea, dialog")) { e.preventDefault(); input.focus(); input.select(); } });
  document.addEventListener("pointerdown", e => { if (!form.contains(e.target)) hits.hidden = true; });
  form.addEventListener("keydown", e => {
    if (e.key === "Escape") { if (hits.hidden) input.blur(); else { e.preventDefault(); hits.hidden = true; input.focus(); } }
    const all = [input, ...hits.querySelectorAll("button")], i = all.indexOf(document.activeElement), d = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (d && !hits.hidden) { e.preventDefault(); all[(i + d + all.length) % all.length].focus(); }
  });
}

// ---------------------------------------------------------------- routing
const PAGES = {
  "": ["atom121", () => homePage(world.ready().then(ok => ok && world.world.data), discover.all())],
  countries: ["Countries", async () => { if (!await world.ready()) throw new Error("The numbers of the world are missing. They belong in static/world/."); return countriesPage(world.world.data); }],
  compare: ["Compare", comparePage], reliability: ["Reliability", reliabilityPage], about: ["How it works", aboutPage],
};
async function openPage(kind, no) {
  const name = PAGES[kind][0], stop = later(() => { if (no === S.no) page.replaceChildren(el("div.sheet-page", bones("page"))); });
  document.title = kind ? name + ", atom121" : "atom121"; page.replaceChildren(); page.scrollTop = 0;
  let content;
  try { content = await PAGES[kind][1](); }
  catch (e) { content = el("div.sheet-page", el("h1", name), el("p.problem", e.message, " ", el("button.link", { type: "button", onclick: route }, "Try again"))); }
  stop();
  if (no === S.no) { page.replaceChildren(content); enter(content); }
}

// The current page in the header. On a phone the row of pages is wider than the screen and moves along.
function mark(name) {
  const nav = $("nav"), here = nav.querySelector(`[data-page="${name}"]`);
  nav.querySelector("[aria-current]")?.removeAttribute("aria-current"); here?.setAttribute("aria-current", "page");
  nav.scrollTo({ left: here ? here.offsetLeft - (nav.clientWidth - here.offsetWidth) / 2 : 0, behavior: calm() || !S.visited ? "auto" : "smooth" });
}

const arrangement = kind => kind === "" ? "home" : kind in PAGES ? "page" : ["d", "f"].includes(kind) ? "story" : kind === "discover" ? discover.look_at() : "split";
async function route() {
  const [, kind = "", a = "", b = ""] = location.hash.slice(1).split("/"), full = kind in PAGES;
  layout(arrangement(kind));
  page.hidden = !full; mark(full ? kind || "home" : ["places", "f", "at"].includes(kind) ? "places" : ["discover", "d"].includes(kind) ? "discover" : ["sites", "site"].includes(kind) ? "sites" : "world");
  if (!S.map) return full ? openPage(kind, ++S.no) : null;
  S.map.map.cooperativeGestures[document.body.dataset.view === "story" ? "enable" : "disable"]();  // there the wheel scrolls the page
  S.map.highlight(null); if (innerWidth < 760) S.map.toggleMenu(false);
  const sites = S.world && ["sites", "site"].includes(kind);
  if (S.world && (sites || ["f", "at", "discover", "d"].includes(kind))) world.leave();
  if (!sites) locate.leave();
  if (full) { const no = ++S.no; return openPage(kind, no); }
  if (kind === "f" && a) { S.last = decodeURIComponent(a); return openFinding(S.last); }
  if (kind === "discover" || kind === "d") {
    const no = ++S.no;
    try { return await (kind === "d" && a ? discover.openFind(decodeURIComponent(a)) : discover.openList(kind === "d" ? "" : a, b)); } catch (e) { if (no === S.no) { toast(e.message); go(kind === "d" ? "/discover" : "/world"); } return; }
  }
  if (sites) {
    const no = ++S.no;
    try { return await (kind === "site" ? locate.openSite(a) : locate.openSearch(a, decodeURIComponent(b))); } catch (e) { if (no === S.no) { toast(e.message); go(kind === "site" ? "/sites" : "/world"); } return; }
  }
  const [lat, lon] = a.split(",").map(Number);
  if (kind === "at" && Math.abs(lat) <= 80 && Math.abs(lon) <= 180) { let name = ""; try { name = decodeURIComponent(b); } catch { /* damaged link */ } return openPoint(lat, lon, name); }
  if (S.world && kind !== "places") {
    const no = ++S.no;
    if (kind !== "c" && kind !== "r") return world.openWorld(kind === "world" ? a : "");
    try { return await world.openArea(kind, a, b); } catch (e) { if (no === S.no) { toast(e.message); go("/world"); } return; }
  }
  world.leave();
  document.title = "Places, atom121";
  const fresh = !S.list?.isConnected; ++S.no; list(); scroll.y = S.scroll;
  if (fresh && S.visited) { enter(panel.firstChild); panel.querySelector(`[data-id="${CSS.escape(S.last || "")}"]`)?.focus({ preventScroll: true }); }
  S.map.show(S.data.findings.filter(inTheme)); S.map.mark(); S.map.overlay(null); S.map.imagery(null); if (S.visited) S.map.world(); 
}

async function load() { S.data = await api("findings"); }

const kindNow = () => location.hash.slice(1).split("/")[1] || "";
async function start() {
  layout(arrangement(kindNow()));
  if (!panel.children.length) view(bones(document.body.dataset.view === "story" ? "finding" : "list"));
  if (kindNow() in PAGES) route();
  try { [S.info] = await Promise.all([api("map"), load()]); S.world = await world.ready(); }
  catch (e) { view(el("h1", "No connection"), el("p.problem", { style: "margin-top:16px" }, e.message, " ", el("button.link", { type: "button", onclick: () => { panel.replaceChildren(); start(); } }, "Try again"))); return; }
  S.map = new MapView(stage, S.info, { select: id => go(id.includes("/") ? "/" + id : "/f/" + id), point: (lat, lon, name) => go(`/at/${lat},${lon}/${encodeURIComponent(name)}`),
    over: id => { for (const r of panel.querySelectorAll(".finding")) r.toggleAttribute("data-hot", r.dataset.id === id); } });
  world.setup(S.map, panel); locate.setup(S.map, panel); discover.setup(S.map, panel, (slot, place, sizes) => measureForm(slot, place, S.no, sizes));
  for (const box of [panel, work]) box.addEventListener("scroll", () => { if (location.hash === "#/places") S.scroll = scroll.y; discover.keep(); locate.remember(); });
  search();
  if (!(kindNow() in PAGES)) await route();
  // While the server refreshes data in the background, pick up what is new without disturbing an open finding
  const poll = async () => {
    if (!S.data.refreshing.length) return;
    const before = JSON.stringify(S.data.findings);
    try { await load(); } catch { return setTimeout(poll, 15000); }
    if (location.hash === "#/places" && JSON.stringify(S.data.findings) !== before) { const y = scroll.y; list(); scroll.y = y; S.map.show(S.data.findings.filter(inTheme)); }
    setTimeout(poll, 8000);
  };
  setTimeout(poll, 4000);
}
addEventListener("hashchange", () => { S.visited = true; route(); });
start();
