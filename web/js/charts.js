// Line charts as SVG. Everything unchanged is ink or grey, only the part that changed gets the colour of the direction.
import { el, svg, colorOf, fmt, day, stated, time, INK } from "./util.js";

const MARK = { announced_target: "Stated date", reported_done: "Reported done", reported_delay: "Delay reported" };

export function markShape(kind, x, y, s = 5) {
  const common = { stroke: INK, "stroke-width": 1.6, "stroke-linejoin": "round" };
  if (kind === "reported_done") return svg("circle", { cx: x, cy: y, r: s - .5, ...common, fill: INK });
  if (kind === "reported_delay") return svg("path", { d: `M${x - s} ${y - s + 1}h${2 * s}l${-s} ${2 * s - 1}z`, ...common, fill: INK });
  return svg("path", { d: `M${x} ${y - s}l${s} ${s}l${-s} ${s}l${-s} ${-s}z`, ...common, fill: "#000" });
}

export function sparkline(values, direction, w = 76, h = 26) {
  if (!values || values.length < 2) return null;
  const lo = Math.min(...values), hi = Math.max(...values), k = (hi - lo) || 1;
  const at = values.map((v, i) => [2 + i / (values.length - 1) * (w - 7), h - 4 - (v - lo) / k * (h - 8)]);
  const end = at.at(-1), c = colorOf(direction);
  return svg("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, "aria-hidden": "true", class: "spark" },
    svg("path", { d: "M" + at.map(p => p.map(n => n.toFixed(1)).join(" ")).join("L"), fill: "none", stroke: "#777", "stroke-width": 1.5, "stroke-linejoin": "round" }),
    svg("circle", { cx: end[0], cy: end[1], r: 3, fill: c }));
}

const ticks = (lo, hi, n) => {
  const raw = (hi - lo) / n || 1, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 5, 10].find(f => f * p >= raw) * p, out = [];
  for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-9; v += s) out.push(Math.round(v / s) * s);
  return [out, s];
};
const when = v => typeof v === "number" ? String(v) : day(v);

export function chart(c, direction) {
  const W = 420, H = 178, L = 40, R = 14, T = c.marks?.length ? 24 : 10, B = 22;
  const lines = c.series.filter(s => s.points.length), all = lines.flatMap(s => s.points);
  if (all.length < 2) return el("div");
  const line = lines.find(s => s.role === "main") || lines[0], color = colorOf(direction);
  let x0 = Math.min(...all.map(p => time(p[0]))), x1 = Math.max(...all.map(p => time(p[0])));
  const marks = (c.marks || []).filter(m => time(m.date) >= x0);
  if (marks.length) x1 = Math.max(x1, ...marks.map(m => time(m.date)));
  const values = all.map(p => p[1]).concat(c.reference ? [c.reference.value] : []);
  let lo = Math.min(...values), hi = Math.max(...values);
  if (lo > 0 && lo < .6 * hi) lo = 0;
  const pad = (hi - lo || 1) * .08; hi += pad; if (lo !== 0) lo -= pad;
  const X = v => L + (time(v) - x0) / (x1 - x0) * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  // break_after: the source changed after this year, so the line is interrupted instead of joining two versions
  const path = pts => "M" + pts.map(p => X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).reduce((a, q, i) => a + (i ? pts[i - 1][0] === c.break_after ? "M" : "L" : "") + q, "");
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${c.title}: from ${fmt(line.points[0][1], c.decimals)} in ${when(line.points[0][0])} to ${fmt(line.points.at(-1)[1], c.decimals)} ${c.unit} in ${when(line.points.at(-1)[0])}` });
  const [ty, step] = ticks(lo, hi, 4), d = step < 1 ? 1 : 0;
  for (const v of ty) s.append(svg("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v === 0 ? "#5c5c5c" : "#262626" }), svg("text", { x: L - 7, y: Y(v) + 4, "text-anchor": "end" }, fmt(v, d)));
  const y0 = new Date(x0).getUTCFullYear(), y1 = new Date(x1).getUTCFullYear(), every = Math.ceil((y1 - y0 + 1) / 6), short = (x1 - x0) < 500 * 864e5;
  if (short) { for (let i = 0; i < 12; i += 3) { const t = new Date(x0); t.setUTCDate(1); t.setUTCMonth(t.getUTCMonth() + 1 + i); if (+t < x1) s.append(svg("text", { x: X(t.toISOString()), y: H - 5, "text-anchor": "middle" }, day(t.toISOString().slice(0, 7)))); } }
  else for (let y = y0; y <= y1; y += every) { const v = typeof line.points[0][0] === "number" ? y : `${y}-01-01`; if (time(v) >= x0) s.append(svg("text", { x: X(v), y: H - 5, "text-anchor": "middle" }, String(y))); }
  if (c.band) { const p = line.points; s.append(svg("path", { d: path(p.map(q => [q[0], q[1] + c.band])) + "L" + path(p.map(q => [q[0], q[1] - c.band]).reverse()).slice(1) + "Z", fill: "#232323" })); }
  if (c.break_after) { const x = X(c.break_after + .5); s.append(svg("line", { x1: x, x2: x, y1: T, y2: H - B, stroke: "#5c5c5c", "stroke-dasharray": "2 3" })); }
  if (c.reference) s.append(svg("line", { x1: L, x2: W - R, y1: Y(c.reference.value), y2: Y(c.reference.value), stroke: "#9c9c9c", "stroke-dasharray": "4 4" }), svg("text", { x: W - R, y: Y(c.reference.value) - 6, "text-anchor": "end" }, c.reference.label));
  for (const q of lines) {
    if (q.role === "dots") for (const p of q.points) s.append(svg("circle", { cx: X(p[0]), cy: Y(p[1]), r: 1.9, fill: "#777" }));
    else if (q !== line) s.append(svg("path", { d: path(q.points), fill: "none", stroke: "#8a8a8a", "stroke-width": 1.8, "stroke-dasharray": q.role === "reference" ? "4 4" : null }));
  }
  const from = c.highlight_from, plain = from ? line.points.filter(p => p[0] <= from) : [], hot = from ? line.points.filter(p => p[0] >= (plain.at(-1)?.[0] ?? from)) : line.points;
  if (plain.length > 1) s.append(svg("path", { d: path(plain), fill: "none", stroke: INK, "stroke-width": 2, "stroke-linejoin": "round" }));
  if (hot.length > 1) s.append(svg("path", { d: path(hot), fill: "none", stroke: direction === "none" ? INK : color, "stroke-width": 2.6, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  for (const m of marks) { const x = X(m.date); s.append(svg("line", { x1: x, x2: x, y1: T - 6, y2: H - B, stroke: "#9c9c9c", "stroke-width": 1, "stroke-dasharray": m.kind === "announced_target" ? "2 3" : null }), markShape(m.kind, x, T - 13)); }
  // Pointer: vertical line and values
  const rule = svg("line", { y1: T, y2: H - B, stroke: INK, "stroke-width": 1, visibility: "hidden" }), dot = svg("circle", { r: 4, fill: direction === "none" ? INK : color, stroke: "#000", "stroke-width": 2, visibility: "hidden" });
  s.append(rule, dot);
  const tip = el("div.tip", { hidden: true }), box = el("div.plot", s, tip);
  const move = e => {
    const r = s.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W;
    const p = line.points.reduce((a, b) => Math.abs(X(b[0]) - x) < Math.abs(X(a[0]) - x) ? b : a), near = marks.filter(m => Math.abs(X(m.date) - x) < 7);
    rule.setAttribute("x1", X(p[0])); rule.setAttribute("x2", X(p[0])); dot.setAttribute("cx", X(p[0])); dot.setAttribute("cy", Y(p[1]));
    rule.setAttribute("visibility", "visible"); dot.setAttribute("visibility", "visible");
    const others = lines.filter(q => q !== line && q.role !== "dots").map(q => [q.name, q.points.find(z => z[0] === p[0])]).filter(z => z[1]);
    tip.replaceChildren(el("b", `${fmt(p[1], c.decimals)} ${c.unit}`), " " + (typeof p[0] === "number" ? p[0] : day(short ? p[0] : p[0].slice(0, 7))), ...others.map(([n, z]) => el("div", `${n}: ${fmt(z[1], c.decimals)} ${c.unit}`)), ...near.map(m => el("div", `${MARK[m.kind]}, ${stated(m.stated)}: ${m.label}`)));
    tip.hidden = false; tip.classList.toggle("left", x > W / 2);
    tip.style.cssText = x > W / 2 ? `right:${(1 - X(p[0]) / W) * 100 + 2}%` : `left:${X(p[0]) / W * 100 + 2}%`;
  };
  const leave = () => { tip.hidden = true; rule.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); };
  box.addEventListener("pointermove", move); box.addEventListener("pointerleave", leave);
  const second = lines.filter(q => q.role === "second" || q.role === "reference");
  const key = second.length ? el("div.key", el("span", el("i.solid", { style: `background:${direction === "none" ? INK : color}` }), line.name), second.map(q => el("span", el("i" + (q.role === "reference" ? ".dash" : ".solid.grey")), q.name))) : null;
  const kinds = [...new Set(marks.map(m => m.kind))];
  const symbols = kinds.length ? el("div.key", kinds.map(k => el("span", svg("svg", { width: 14, height: 14, viewBox: "0 0 14 14" }, markShape(k, 7, 7)), MARK[k]))) : null;
  const table = el("details.values", el("summary", "Show the numbers"), el("div.scroll", el("table", el("thead", el("tr", el("th", "Date"), lines.filter(q => q.role !== "dots").map(q => el("th.n", `${q.name}${c.unit ? `, ${c.unit}` : ""}`)))), el("tbody", [...line.points].reverse().slice(0, 60).map(p => el("tr", el("td", when(p[0])), lines.filter(q => q.role !== "dots").map(q => el("td.n", fmt(q.points.find(z => z[0] === p[0])?.[1], c.decimals)))))))));
  return el("figure.chart", el("figcaption", el("b", c.title), c.unit ? el("span", ` in ${c.unit}`) : null), key, symbols, box, el("p.source", c.note), table);
}

// Yearly amounts as bars, because every year starts from zero. The years between `from` and `to` carry the colour. pts: [year, amount]
export function yearly({ title, unit, pts, from, to, color, inside, outside, decimals = 2, note }) {
  const W = 420, H = 150, L = 44, B = 22, T = 10, top = Math.max(...pts.map(p => p[1])) || 1, w = (W - L) / pts.length, Y = v => T + (1 - v / (top * 1.06)) * (H - T - B), hot = y => y >= from && y <= to;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title}, ${pts[0][0]} to ${pts.at(-1)[0]}, at most ${fmt(top, decimals)} ${unit} in ${pts.find(p => p[1] === top)?.[0]}` });
  const [ty, step] = ticks(0, top, 3), d = Math.max(0, -Math.floor(Math.log10(step)));
  for (const v of ty) s.append(svg("line", { x1: L, x2: W, y1: Y(v), y2: Y(v), stroke: v ? "#262626" : "#5c5c5c" }), svg("text", { x: L - 7, y: Y(v) + 4, "text-anchor": "end" }, fmt(v, d)));
  pts.forEach(([y, v], i) => {
    const b = svg("rect", { x: L + i * w + 1, width: w - 2, y: Y(v), height: Math.max(.5, Y(0) - Y(v)), rx: 1.5, fill: hot(y) ? color : "#707070" }); b.append(svg("title", {}, `${y}: ${fmt(v, decimals)} ${unit}`)); s.append(b);
    if (y % 5 === 0) s.append(svg("text", { x: L + (i + .5) * w, y: H - 5, "text-anchor": "middle" }, String(y)));
  });
  const key = pts.some(p => hot(p[0])) ? el("div.key", el("span", el("i.solid", { style: `background:${color}` }), inside), el("span", el("i.solid", { style: "background:#707070" }), outside)) : null;
  return el("figure.chart", el("figcaption", el("b", title), el("span", ` in ${unit}`)), key, el("div.plot", s), el("p.source", note),
    el("details.values", el("summary", "Show the numbers"), el("div.scroll", el("table", el("tbody", [...pts].reverse().map(([y, v]) => el("tr", el("td", String(y)), el("td.n", `${fmt(v, decimals)} ${unit}`))))))));
}
