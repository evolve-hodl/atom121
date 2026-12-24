// The arithmetic of the site search, without anything of the page, so that it can be tested alone.
// Every settled square of 0.1 degree has one byte per criterion. A byte stands for a value, a value for 0 to 100 points.
export const NONE = 255;

// Points of a value on the curve [[value, points], ...], straight lines in between, flat outside
export function points(c, v) {
  if (v == null) return null;
  const f = c.log ? x => Math.log10(Math.max(x, 1)) : x => x, p = c.curve, x = f(v);
  if (x <= f(p[0][0])) return p[0][1];
  for (let i = 1; i < p.length; i++) { const a = f(p[i - 1][0]), b = f(p[i][0]); if (x <= b) return p[i - 1][1] + (p[i][1] - p[i - 1][1]) * (x - a) / (b - a); }
  return p.at(-1)[1];
}

export function open(info, buffer) {
  const n = info.squares, D = { info, n, by: {}, criteria: info.criteria };
  let at = 0;
  for (const k of ["row", "col", "region", "town"]) { D[k] = new Uint16Array(buffer, at, n); at += 2 * n; }
  D.country = new Uint8Array(buffer, at, n); at += n;
  for (const c of info.criteria) {
    // Numbers of a whole country are looked up by country, the rest by square
    const own = !!c.countries, values = own ? c.countries : c.values, codes = own ? D.country : new Uint8Array(buffer, at, n);
    if (!own) at += n;
    D.by[c.id] = { c, own, values, codes, points: Float32Array.from({ length: 256 }, (_, i) => values[i] == null ? NaN : points(c, values[i])) };
  }
  if (at !== buffer.byteLength) throw new Error("The numbers of the site search do not fit together. Copy static/locate/ again.");
  return D;
}

export const value = (D, id, i) => D.by[id].values[D.by[id].codes[i]] ?? null;
export const lat = (D, i) => 90 - (D.row[i] + .5) / 10, lon = (D, i) => (D.col[i] + .5) / 10 - 180;

// Weighted average of the points for every square, -1 where a limit is broken or nothing is known.
// What is unknown is left out of the average. A limit counts as broken if the value is unknown.
export function score(D, weights, limits = {}, inside = null) {
  const { n } = D, sum = new Float32Array(n), total = new Float32Array(n), out = new Float32Array(n);
  for (const [id, w] of Object.entries(weights)) {
    if (!(w > 0) || !D.by[id]) continue;
    const { codes, points } = D.by[id];
    for (let i = 0; i < n; i++) { const p = points[codes[i]]; if (p === p) { sum[i] += w * p; total[i] += w; } }
  }
  for (let i = 0; i < n; i++) out[i] = total[i] > 0 ? sum[i] / total[i] : -1;
  for (const [id, limit] of Object.entries(limits)) {
    if (limit == null || !D.by[id]) continue;
    const { codes, values, c } = D.by[id], ok = Uint8Array.from({ length: 256 }, (_, i) => values[i] != null && (c.sense === "min" ? values[i] >= limit : values[i] <= limit));
    for (let i = 0; i < n; i++) if (!ok[codes[i]]) out[i] = -1;
  }
  if (inside) for (let i = 0; i < n; i++) if (!inside(i)) out[i] = -1;
  return out;
}

const km = (D, a, b) => { const y = (D.row[a] - D.row[b]) * 11.12, d = Math.abs(D.col[a] - D.col[b]), x = Math.min(d, 3600 - d) * 11.12 * Math.cos((lat(D, a) + lat(D, b)) * Math.PI / 360); return Math.hypot(x, y); };

// The indices of all squares that passed, best first
export function order(s) { const list = []; for (let i = 0; i < s.length; i++) if (s[i] >= 0) list.push(i); return Uint32Array.from(list).sort((a, b) => s[b] - s[a] || a - b); }

// The best squares that are at least `apart` km from each other, otherwise ten neighbours of one city would fill the list
export function best(D, s, count, apart = 60, ranked = order(s)) {
  const out = [];
  for (const i of ranked) { if (out.every(j => km(D, i, j) >= apart)) out.push(i); if (out.length === count) break; }
  return out;
}

// A region counts as much as its ten best squares on average. With fewer than ten it is too small to compare.
export function regions(D, s, ranked = order(s), need = 10) {
  const seen = new Map();
  for (const i of ranked) { let r = seen.get(D.region[i]); if (!r) seen.set(D.region[i], r = { region: D.region[i], sum: 0, n: 0, top: i }); if (r.n < need) { r.sum += s[i]; r.n++; } }
  return [...seen.values()].filter(r => r.n === need).map(r => ({ region: r.region, score: r.sum / need, top: r.top })).sort((a, b) => b.score - a.score);
}

// Does the order depend on the exact weights? Every weight is changed at random by up to a third, many times over.
// Returns for each place how often it stays among the first `keep` of the places offered.
export function steadiness(D, places, pool, weights, keep = 10, rounds = 200) {
  const ids = Object.keys(weights).filter(id => weights[id] > 0), count = new Map(places.map(i => [i, 0]));
  let seed = 121; const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let r = 0; r < rounds; r++) {
    const w = ids.map(id => weights[id] * (1 + (random() * 2 - 1) / 3));
    const list = pool.map(i => { let a = 0, b = 0; ids.forEach((id, k) => { const p = D.by[id].points[D.by[id].codes[i]]; if (p === p) { a += w[k] * p; b += w[k]; } }); return [i, b ? a / b : -1]; }).sort((x, y) => y[1] - x[1]);
    for (const [i] of list.slice(0, keep)) if (count.has(i)) count.set(i, count.get(i) + 1);
  }
  return new Map([...count].map(([i, c]) => [i, c / rounds]));
}
