// Start page: what atom121 does, shown with real results.
import { el, svg, api, fmt, enter, colorOf, MORE, LESS } from "./util.js";
import { globe } from "./globe.js";
import { wipe } from "./wipe.js";
import { footer } from "./about.js";

// Finds with images made in full resolution for this page
const SHOWN = ["lava-63.89n22.37w", "site-29.47n47.59e", "water-10.82n35.22e", "farm-30.10n30.21e", "coast-6.05s106.69e", "razed-21.47n39.25e"];
const month = d => new Date(d).toLocaleDateString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" });

function places(finds) {
  const list = SHOWN.map(id => finds.find(f => f.id === "d/" + id)).filter(Boolean), stage = el("div"), text = el("div.about-place"), tabs = el("div.place-tabs", { role: "group", "aria-label": "Place" });
  const show = f => {
    const id = f.id.slice(2), src = y => `/web/home/${id}-${y}.jpg`;
    stage.replaceChildren(wipe(src(2018), src(2025), f.picture.map(month), f.name, 46));
    text.replaceChildren(el("div", el("h3", f.name), el("p", f.headline)), el("b.much", { style: `color:${colorOf(f.direction)}` }, f.value), el("a.secondary", { href: "#/" + f.id }, "Open this find"));
    for (const b of tabs.children) b.setAttribute("aria-pressed", String(b.dataset.id === f.id));
  };
  tabs.append(...list.map(f => el("button", { type: "button", "data-id": f.id, onclick: () => { show(f); enter(stage); } }, f.name.replace(/,.*/, ""))));
  if (!list.length) return null;
  show(list[0]);
  return el("section.before-after", el("header", el("h2", "Two images, seven years apart"), el("p", "Drag the divider. The satellites pass every few days, so any place on land can be compared this way.")), stage, el("div.under", tabs, text));
}

// A small picture of the years: bars where every year starts from zero, otherwise a line. The land cover map changed in 2022, so its line has a gap.
function years(theme, values, first, direction) {
  const W = 340, H = 84, s = svg("svg", { viewBox: `0 0 ${W} ${H}`, "aria-hidden": "true" }), strong = direction === "none" ? "#c4c4c4" : colorOf(direction);
  if (theme === "forest") { const top = Math.max(...values), w = W / values.length; values.forEach((v, i) => s.append(svg("rect", { x: i * w + 1, width: w - 2, y: H - v / top * H, height: v / top * H, fill: first + i >= 2023 ? strong : "#4a4a4a" }))); return s; }
  const lo = Math.min(...values), hi = Math.max(...values), at = values.map((v, i) => [i / (values.length - 1) * (W - 6) + 3, H - 6 - (v - lo) / (hi - lo) * (H - 12)]), gap = theme === "light" ? -1 : 2022 - first;
  s.append(svg("path", { d: at.map((p, i) => (i && i !== gap ? "L" : "M") + p.map(n => n.toFixed(1)).join(" ")).join(""), fill: "none", stroke: strong, "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  return s;
}
const FIGURE = { built: w => `+${fmt(Math.round(w.built.rate / 1000) * 1000)} km²`, light: w => `+${fmt(w.light.pct, 1)}%`, forest: w => `${fmt(Math.round(w.forest.rate / 1e4) * 1e4)} km²`, crops: w => `${fmt(w.crops.pct, 1, true)}%` };
const WAY = { built: "up", light: "up", forest: "none", crops: "none" };
function themes(d) {
  return el("section.themes", el("header", el("h2", "The whole world in four numbers"), el("p", "Each one opens into countries and regions. Building and forest loss go further down, to squares of 11 km.")),
    d.themes.map(t => { const from = t === "light" ? 2018 : d.years[t][0], v = d.world.series[t].slice(from - d.years[t][0]); return el("a.theme", { href: "#/world/" + t }, el("div.figure", el("b", { style: WAY[t] === "none" ? null : `color:${colorOf(WAY[t])}` }, FIGURE[t](d.world)), el("span", "a year")), el("div", el("h3", d.texts[t].title), el("p", d.texts[t].lead)), el("div.course", years(t, v, from, WAY[t]), el("div", el("span", String(from)), el("span", String(d.years[t][1]))))); }));
}

// Every square is one find that was drawn at random and looked at
function checked(c) {
  const wrong = c.looked - c.real - c.partly, kinds = [["right", c.kind, "real change, right kind"], ["other", c.real - c.kind, "real change, wrong kind"], ["partly", c.partly, "only part of the marked land"], ["wrong", wrong, "wrong or unclear"]];
  return el("section.checked", el("header", el("h2", `${c.real} of ${c.looked} finds were right`), el("p", `${c.looked} finds were drawn at random and the images from before and after compared. An AI model did the looking, not people on the ground, so it can be wrong as well.`)),
    el("div.squares", { role: "img", "aria-label": `${c.real} of ${c.looked} squares are filled` }, kinds.flatMap(([k, n]) => Array.from({ length: n }, () => el("i." + k)))),
    el("div.tally", el("ul", kinds.map(([k, n, t]) => el("li", el("i." + k), el("b", String(n)), " " + t))), el("a", { href: "#/reliability" }, "All tests and their limits")));
}

const ways = n => [["You know a place", "Search a town or paste coordinates. Compare images from any two years and measure what was built.", "Search", null], ["You know a country", "Built-up land, night light, forest and farmland side by side, for every country.", "All countries", "#/countries"], ["You know neither", `${n} finds from a scan of all land, the most unusual ones first.`, "Browse the finds", "#/discover"], ["You are looking for a place", "Every settled place on Earth compared for a home, a business or an investment. You decide what counts.", "Find a place", "#/sites"], ["You follow a topic", "Ports, mining sites, AI campuses, cities and crop regions, observed all the time.", "Observed places", "#/places"]];

export async function homePage(world, finds) {
  const w = await world, d = await finds, tests = await api("reliability").catch(() => ({})), shapes = await fetch("/static/world/countries.geojson").then(r => r.json());
  const go = f => { location.hash = "#/" + f.id; };
  return el("div.home",
    el("section.hero", d.finds ? globe(shapes, d.finds, go) : null,
      el("div.words", el("h1", "See where the Earth has changed"), el("p", "atom121 compares satellite images of all land, year by year, and shows what was built, cleared, flooded or dried out since 2018."),
        el("div.actions", el("a.primary", { href: "#/world" }, "Open the world"), el("a.secondary", { href: "#/discover" }, `Browse ${fmt(d.finds?.length || 0)} finds`))),
      el("p.reading", el("span", el("i", { style: `background:${MORE}` }), "Something new"), el("span", el("i", { style: `background:${LESS}` }), "Something gone"), el("span", "Every spike is a find, its height the area. Click one to open it."))),
    d.finds ? places(d.finds) : null,
    w ? themes(w) : null,
    el("section.ways", el("h2", "Where do you want to start?"), el("div", ways(fmt(d.finds?.length || 0)).map(([t, x, a, href]) => el("div", el("h3", t), el("p", x), href ? el("a", { href }, a) : el("button.link", { type: "button", onclick: () => document.querySelector("#search").focus() }, a))))),
    tests.finds?.looked ? checked(tests.finds) : null,
    footer());
}
