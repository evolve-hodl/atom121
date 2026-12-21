// Small helpers shared by all modules.
export const MORE = "#c9186b", LESS = "#0087b8", STILL = "#7b8a94", INK = "#10222e";
export const colorOf = d => d === "up" ? MORE : d === "down" ? LESS : STILL;

// el("div.name", { onclick, "aria-label": "…" }, child, "text", …)
export function el(spec, attributes, ...children) {
  const [tag, ...classes] = spec.split("."), e = document.createElement(tag || "div");
  if (classes.length) e.className = classes.join(" ");
  if (attributes instanceof Node || typeof attributes === "string" || Array.isArray(attributes)) { children.unshift(attributes); attributes = null; }
  for (const [k, v] of Object.entries(attributes || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...children.flat(3).filter(c => c != null && c !== false));
  return e;
}
export function svg(tag, attributes = {}, ...children) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attributes)) if (v != null) e.setAttribute(k, v);
  e.append(...children.filter(c => c != null));
  return e;
}

export async function api(path, options) {
  let r;
  try { r = await fetch("/api/" + path, options); }
  catch { throw new Error("atom121 is not running. Start it again with start.command."); }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || "Something went wrong. Please reload the page.");
  return d;
}
export const post = (path, data) => api(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(data) });

// Starts slow work on the server and waits for it. `still()` returning false stops waiting.
export async function job(path, data, still = () => true) {
  const { job: id } = await post(path, data);
  for (;;) {
    await new Promise(r => setTimeout(r, 1500));
    if (!still()) return null;
    const j = await api("jobs/" + id);
    if (j.state === "done") return j.result;
    if (j.state === "failed") throw new Error(j.message);
  }
}

export const fmt = (v, d = 0, sign = false) => v == null ? "no data" : (sign && v > 0 ? "+" : "") + v.toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d }).replace("-", "−");
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const day = d => { const [y, m, t] = String(d).split("-"); return [t && +t, m && MONTHS[m - 1], y].filter(Boolean).join(" "); };
export const stated = d => /^\d{4}-(Q|H)/.test(d) ? d.replace(/^(\d{4})-(Q|H)(\d)/, (_, y, k, n) => k === "Q" ? `Q${n} ${y}` : `${n === "1" ? "first" : "second"} half of ${y}`) : /^\d{4}$/.test(d) ? `by the end of ${d}` : day(d);
export const time = v => typeof v === "number" ? Date.UTC(v, 6, 1) : Date.parse(v);

// Like replaceChildren, but leaves out what is missing
export const fill = (node, ...children) => node.replaceChildren(...children.flat(3).filter(c => c != null && c !== false));
export const upper = t => t.charAt(0).toUpperCase() + t.slice(1);

export function toast(text) {
  const t = document.querySelector(".toast");
  t.textContent = text; t.hidden = false;
  clearTimeout(t.timer); t.timer = setTimeout(() => { t.hidden = true; }, 6000);
}
