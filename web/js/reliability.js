// What can be trusted, in numbers that were measured and not estimated.
import { el, api, fmt } from "./util.js";

const pc = v => fmt(v * 100) + "%";
const meter = (name, v, text, guess) => el("div.meter", el("span", name), el("div.track.left", el("i", { style: `width:${v * 100}%` }), guess != null ? el("em", { style: `left:${guess * 100}%`, title: "Guessing" }) : null), el("b", pc(v)), el("span.quiet", text));

export async function reliabilityPage() {
  const d = await api("reliability"), s2 = d.land_cover.sentinel2, ls = d.land_cover.landsat, nc = d.new_construction.test, b = d.buildings, p = d.schedule?.primary;
  const RULES = { commercial_outpaces_housing: "Workplaces grew faster than housing: expected to rise faster", population_outpaces_housing: "People grew faster than housing: expected to rise faster", both_grow: "Housing and workplaces both grew: expected to rise faster", shrinks: "Fewer people: expected to rise more slowly" };
  // The same limits as verdict() in atom/interpretation.py
  const every = Object.values(d.rules).flatMap(r => [r.price, r.rent]), beat = every.filter(r => r.cases >= 100 && r.hits - r.uncertainty > .5).length, few = every.filter(r => r.cases < 100).length, failed = every.filter(r => r.cases >= 100 && r.hits + r.uncertainty < .5).length;
  return el("div.sheet-page", el("h1", "Reliability"), el("p.lead", "The app separates what was measured from what it could mean. How reliable a measurement is depends on what is measured, see the first section. The explanations are not proven, and this page shows how often similar patterns were followed by the expected change."),
    el("section", el("h2", "Measured: how often is the satellite reading right?"), el("p", "Tested at places the models had never seen."),
      s2 ? meter("Built-up land, 10 m", s2.built_precision, `of the reported area is correct, ${pc(s2.built_recall)} of the real area is found`) : null,
      ls ? meter("Built-up land, before 2017", ls.built_precision, `of the reported area is correct, ${pc(ls.built_recall)} is found`) : null,
      nc ? meter("New construction", nc.precision, `of the marked area is really new, ${pc(nc.recall)} is found${nc.precision < .75 ? ". Use it as a hint" : ""}`) : null,
      b.building_precision ? meter("Single buildings, USA", b.building_precision, `of the marked roofs are correct, ${pc(b.building_recall)} are found`) : null),
    el("section", el("h2", "Interpreted: what followed after such patterns in the past?"), el("p", `The rules were fixed first and then checked against ${fmt(d.counties)} US counties. The mark at 50% is pure guessing.`),
      el("h3", "House prices, 2018 to 2025"), Object.entries(d.rules).map(([k, r]) => meter(RULES[k] || k, r.price.hits, `± ${fmt(r.price.uncertainty * 100)} points, ${r.price.cases} cases`, .5)),
      el("h3", "Rents, 2021 to 2024"), Object.entries(d.rules).map(([k, r]) => meter(RULES[k] || k, r.rent.hits, `± ${fmt(r.rent.uncertainty * 100)} points, ${r.rent.cases} cases`, .5)),
      el("p", `Of these ${every.length} checks, ${beat} did better than guessing, ${failed} did clearly worse and ${few} had too few cases to judge. The app therefore draws a conclusion about rents or prices only where a pattern beat guessing, and shows all others as a description of the place.`)),
    p ? el("section", el("h2", "Can satellites tell whether a campus will be ready on time?"), el("p", "The rule “visible growth means on schedule” was applied to past projects, using only images from before the outcome was known."),
      meter("The rule", p.hit_rate, `${p.hits} of ${p.cases} projects`), meter("Always saying “on schedule”", p.baseline_always_on_track, "without looking at any image"),
      el("p", `${p.p_not_better_than_baseline < .05 ? "The rule did better than chance." : "The difference is too small to rely on."} Of ${p.behind_cases} delayed projects, the rule caught ${p.behind_caught}. The images show clearly when building starts, but not whether the interior work will be finished.`)) : null,
    d.heat ? el("section", el("h2", "Can satellites see machines being switched off by their heat?"), el("p", "No. Landsat passes in the morning, and sun on the roofs outweighs waste heat. At Riot Rockdale in August 2023, when the company cut its power use by more than 95% at peak times, the difference stayed within the usual spread. Heat is therefore never used for a finding.")) : null,
    el("section", el("h2", "Good to know"), el("ul.plain", ["Aerial images carry the year in which the map was published. The photo can be one to three years older, except for US images with exact dates.", "Drought, snow and season can look like change in a single image.", "Ship counts only include vessels with their signal switched on. In the Gulf, the Red Sea and the Black Sea many are silent, so the app shows no direction there.", "The split into housing and commercial buildings ends in 2020.", "Models trained on Kaggle may only be used non-commercially."].map(t => el("li", t)))),
    el("p.foot", "Nothing in this app is investment advice."));
}
