// All observed places side by side.
import { el, svg, api, fmt, day, stated, time, colorOf, segments, enter, calm, MORE, LESS, STILL, INK } from "./util.js";
import { chart, markShape, sparkline } from "./charts.js";

const STATE = { passed: 0, soon: 1, later: 2, delayed: 3, done: 4, none: 5 };
const open = f => "#/f/" + f.id;

// Months of visible building activity in colour, stated and reported dates as symbols on the same axis
function timeline(f, x0, x1, today) {
  const W = 640, H = 34, X = t => (t - x0) / (x1 - x0) * W, s = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": `${f.name}: ${f.headline}. ${f.note}` });
  for (let y = 2022; y <= 2028; y++) s.append(svg("line", { x1: X(Date.UTC(y, 0, 1)), x2: X(Date.UTC(y, 0, 1)), y1: 0, y2: H, stroke: "#262626" }));
  s.append(svg("rect", { x: 0, y: H / 2 - 5, width: X(today), height: 10, fill: "#1c1c1c" }));
  const w = X(x0 + 30.6 * 864e5) + .6;
  for (const [d, ha] of f.activity) if (ha > 1.5 * (f.activity_noise || .5) && ha >= .8) s.append(svg("rect", { x: X(time(d)) - w, y: H / 2 - 5, width: w, height: 10, fill: MORE, "fill-opacity": Math.min(1, .22 + Math.sqrt(ha / 25) * .78) }, svg("title", {}, document.createTextNode(`${day(d.slice(0, 7))}: ${fmt(ha, 1)} ha more than three months earlier`))));
  s.append(svg("line", { x1: X(today), x2: X(today), y1: 0, y2: H, stroke: INK, "stroke-width": 1.4 }));
  const marks = [];  // on top and unstretched, the bars below follow the width of the page
  for (const m of f.milestones) { const t = time(m.date); if (t < x0 || t > x1) continue; const g = svg("svg", { viewBox: "0 0 16 16", class: "mark", style: `left:${(t - x0) / (x1 - x0) * 100}%` }, markShape(m.kind, 8, 8, 5.5)); g.append(svg("title", {}, document.createTextNode(`${stated(m.stated)}: ${m.label}`))); marks.push(g); }
  return el("span.time", s, marks);
}

function campuses(list, network) {
  const x0 = Date.UTC(2022, 0, 1), x1 = Date.UTC(2028, 0, 31), today = Date.now(), body = el("div.lines");
  const sorts = { date: ["Nearest date", (a, b) => STATE[a.schedule.state] - STATE[b.schedule.state] || (a.schedule.days ?? 1e4) - (b.schedule.days ?? 1e4) || b.score - a.score], growth: ["Most building", (a, b) => (b.activity.slice(-10).reduce((s, p) => s + Math.max(0, p[1]), 0)) - (a.activity.slice(-10).reduce((s, p) => s + Math.max(0, p[1]), 0))], name: ["Operator", (a, b) => a.name.localeCompare(b.name)] };
  const fill = k => { body.replaceChildren(...[...list].sort(sorts[k][1]).map(f => el("a.line", { href: open(f) }, el("span.who", el("b", f.name), el("span", f.capacity_mw ? `${fmt(f.capacity_mw)} MW stated` : "Capacity not stated")), timeline(f, x0, x1, today), el("span.now", el("b", { style: f.direction === "none" ? "" : `color:${colorOf(f.direction)}` }, f.value), el("span", f.note))))); };
  const filter = segments("Order", Object.entries(sorts).map(([k, [n]]) => [k, n]), "date", k => { fill(k); enter(body); });
  const axis = el("div.line.axis", el("span"), el("div.years", [2022, 2023, 2024, 2025, 2026, 2027].map(y => el("span", { style: `left:${(Date.UTC(y, 0, 1) - x0) / (x1 - x0) * 100}%` }, String(y)))), el("span"));
  fill("date");
  const near = list.filter(f => ["passed", "soon"].includes(f.schedule.state)), growing = near.filter(f => f.still_growing), still = near.filter(f => f.direction === "none");
  const names = l => l.map(f => f.name).join(", ").replace(/, ([^,]*)$/, " and $1");
  return el("section", el("h2", "Miners and AI campuses: is building activity in line with the stated dates?"),
    el("p.lead", `${near.length} campuses have a stated date that has just passed or falls in the next three months. `, growing.length ? `${names(growing)} ${growing.length > 1 ? "were" : "was"} still growing in the latest radar images. ` : "", still.length ? `${names(still)} ${still.length > 1 ? "show" : "shows"} no visible building work.` : ""),
    el("div.key", el("span", el("i.solid", { style: `background:${MORE}` }), "New structures appearing, stronger means more"), ...[["announced_target", "Stated date"], ["reported_done", "Reported done"], ["reported_delay", "Delay reported"]].map(([k, n]) => el("span", svg("svg", { width: 14, height: 14, viewBox: "0 0 14 14" }, markShape(k, 7, 7)), n)), el("span", el("i.today"), "Today")),
    filter, axis, body,
    el("p.source", "Activity is the growth of the area with strong radar reflection over three months (Sentinel-1). Work inside finished halls is invisible."), network);
}

function places(list) {
  const top = Math.max(...list.map(f => Math.abs(parseFloat(f.value.replace("−", "-").replace(/[^\d.-]/g, "")) || 0)));
  const v = f => f.direction === "none" ? 0 : parseFloat(f.value.replace("−", "-").replace(/[^\d.-]/g, ""));
  const sorted = [...list].sort((a, b) => v(b) - v(a));
  return el("section", el("h2", "Industry and cities: where was most land built on since 2017?"),
    el("p.lead", `${sorted.filter(f => f.direction === "up").length} of ${list.length} places grew clearly. Every square is 10 × 10 km, so the numbers can be compared directly.`),
    el("div.ranks", sorted.map(f => el("a", { href: open(f) }, el("span", f.name), el("div.track.left", el("i", { style: `width:${Math.abs(v(f)) / top * 100}%;background:${colorOf(f.direction)}` })), el("b", f.value), el("span.quiet", f.note)))),
    el("p.source", "Own land cover model on Sentinel-2. “Agree” means that night lights and radar show the same direction."));
}

function diverging(list, value, label, detail, link, unclear = () => false, limit = 100) {
  return el("div.ranks", list.map(f => { const v = value(f), w = Math.min(Math.abs(v), limit) / limit * 50; return el(link ? "a" : "div.item", link ? { href: open(f) } : {}, el("span", label(f)), el("div.track", el("i", { style: `width:${w}%;${v < 0 ? "right:50%" : "left:50%"};background:${unclear(f) ? STILL : v < 0 ? LESS : MORE}` })), el("b", `${fmt(v, 0, true)}%`), el("span.quiet", detail(f))); }));
}

function shipping(d) {
  const pc = f => f.change, straits = d.shipping.filter(f => /^Strait|^Shipping/.test(f.sub)).sort((a, b) => pc(a) - pc(b));
  return el("section", el("h2", "Shipping: where did the number of ship signals change?"), el("p.lead", "Ships with their signal on, per day in the last 28 days, against January to October 2023. Grey bars lie in conflict areas: many ships are silent there, so the real change is unknown."),
    diverging(straits, pc, f => f.name, f => f.note, true, f => f.direction === "unclear"),
    d.countries.length ? [el("h3", "Seaborne imports by country, against a year ago"), diverging(d.countries, c => c.import, c => c.name, c => `${fmt(c.import_t / 1e6, 1)} million tonnes a day` + (d.silent_countries.includes(c.name) ? ", many silent ships" : Math.abs(c.import) > d.unsure ? ", possibly a gap in the signals" : ""), false, c => d.silent_countries.includes(c.name))] : null,
    el("p.source", "IMF PortWatch, from ship signals. Ships that switch it off are not counted."));
}

function crops(list) {
  const rows = list.filter(f => !f.sub.startsWith("Climate")).sort((a, b) => (b.note === "Growing season") - (a.note === "Growing season") || a.measurements.reduce((s, m) => s + (parseFloat(m.value) || 50), 0) - b.measurements.reduce((s, m) => s + (parseFloat(m.value) || 50), 0));
  const cell = m => { const v = parseFloat(m.value); if (isNaN(v)) return el("td.cell", "–"); const s = Math.abs(v - 50) / 50, strong = s > .55; return el("td.cell", el("span", { style: `background:color-mix(in srgb, ${v < 50 ? LESS : MORE} ${Math.round(s ** 1.6 * 100)}%, #1c1c1c);color:${s ** 1.6 > .72 ? "#000" : INK}` }, fmt(v))); };
  return el("section", el("h2", "Crops: where are plants and water unusual for the season?"), el("p.lead", "Rank among the same weeks of the last 20 years. 0 is the lowest, 50 is usual, 100 is the highest. Rows with three low values are the ones to watch."),
    el("div.scroll", el("table.grid", el("thead", el("tr", el("th", "Growing region"), el("th", "Plants"), el("th", "Rain"), el("th", "Soil water"), el("th.wide", "Reading"))), el("tbody", rows.map(f => el("tr", f.note === "Growing season" ? {} : { class: "faded" }, el("td", el("a", { href: open(f) }, f.name)), f.measurements.map(cell), el("td.wide", f.headline)))))),
    el("p.source", "NOAA Vegetation Health and NASA POWER. Faded rows are outside the growing season."));
}

async function network(slot) {
  try {
    const n = await api("network");
    slot.append(el("h3", `Bitcoin network: ${fmt(n.now)} EH/s, ${fmt(n.year, 0, true)}% in a year`), el("p", Math.abs(n.year) < 5 ? "Computing power on the network is about the same as a year ago. That says nothing about single sites." : n.year < 0 ? "There is less computing power on the network than a year ago. Miners switching sites to AI work would have this effect, and so would a lower Bitcoin price or higher power costs." : "Computing power on the network is higher than a year ago. New sites and more efficient machines both have this effect, so it does not show how much capacity was converted to AI."), chart({ title: "Hash rate", unit: "EH/s", decimals: 0, note: `mempool.space, 7-day average. Next difficulty adjustment around ${day(n.next_date)}: ${fmt(n.next, 1, true)}%.`, series: [{ name: "Hash rate", role: "main", points: n.points }] }, "none"));
  } catch (e) { slot.append(el("p.source", e.message)); }
}

export async function comparePage() {
  const d = await api("compare"), slot = el("div.context");
  network(slot);
  const parts = [["campuses", "Campuses", d.campuses.length && campuses(d.campuses, slot)], ["places", "Cities", d.places.length && places(d.places)], ["shipping", "Shipping", d.shipping.length && shipping(d)], ["crops", "Crops", d.crops.length && crops(d.crops)]].filter(p => p[2]);
  // Jumps to a section, and follows along while scrolling
  let until = 0;
  const jump = parts.length > 1 ? segments("Section", parts.map(([k, n]) => [k, n]), parts[0][0], k => { until = Date.now() + 900; parts.find(p => p[0] === k)[2].scrollIntoView({ behavior: calm() ? "auto" : "smooth" }); }) : null;
  const root = el("div.sheet-page", el("h1", "Compare"), el("p.lead", "All observed places on the same scale. Select a row to open it on the map."), jump ? el("div.topic", jump) : null, parts.map(p => p[2]));
  if (jump) setTimeout(() => {
    const page = root.closest(".page"); if (!page) return;
    const follow = () => { if (!root.isConnected) return page.removeEventListener("scroll", follow); if (Date.now() < until) return; const top = page.getBoundingClientRect().top + 160, end = page.scrollTop + page.clientHeight > page.scrollHeight - 4, now = end ? parts.at(-1) : parts.findLast(p => p[2].getBoundingClientRect().top < top) || parts[0]; if (now[0] !== jump.value) { jump.classList.add("moving"); jump.set(now[0]); } };
    page.addEventListener("scroll", follow, { passive: true });
  }, 100);
  return root;
}
