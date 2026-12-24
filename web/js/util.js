// Small helpers shared by all modules.
export const MORE = "#f2609b", LESS = "#5aaede", STILL = "#8a8a8a", INK = "#f2f2f2";
// How the page is laid out: home, split (text beside the map), story (image on top, text below), gallery, page
// What stands in the panel was made for one arrangement. Another one starts empty, otherwise the old page would jump around until the new one has loaded.
let made = "";
export const layout = (name, keep) => {
  const full = ["home", "page"].includes(name);
  document.body.dataset.view = name; document.querySelector(".work").inert = full;
  if (full || name === made) return;
  if (!keep) document.querySelector(".panel").replaceChildren();
  made = name;
};
// What scrolls depends on the layout
const scroller = () => document.querySelector(document.body.dataset.view === "story" ? ".work" : ".panel");
export const scroll = { get y() { return scroller().scrollTop; }, set y(v) { scroller().scrollTop = v; } };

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

// Starts slow work on the server and waits for it. `told` hears how it stands: { state: "waiting" or "running", step: what is being done, if the server says so }
export async function job(path, data, told) {
  const { job: id } = await post(path, data);
  for (;;) {
    const j = await api("jobs/" + id);
    if (j.state === "done") return j.result;
    if (j.state === "failed") throw new Error(j.message);
    told(j);
    await new Promise(r => setTimeout(r, 1500));
  }
}

export const fmt = (v, d = 0, sign = false) => v == null ? "no data" : (sign && v > 0 ? "+" : "") + v.toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d }).replace("-", "−");
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const day = d => { const [y, m, t] = String(d).split("-"); return [t && +t, m && MONTHS[m - 1], y].filter(Boolean).join(" "); };
export const stated = d => /^\d{4}-(Q|H)/.test(d) ? d.replace(/^(\d{4})-(Q|H)(\d)/, (_, y, k, n) => k === "Q" ? `Q${n} ${y}` : `${n === "1" ? "first" : "second"} half of ${y}`) : /^\d{4}$/.test(d) ? `by the end of ${d}` : day(d);
export const time = v => typeof v === "number" ? Date.UTC(v, 6, 1) : Date.parse(v);

// Like replaceChildren, but leaves out what is missing
export const fill = (node, ...children) => node.replaceChildren(...children.flat(3).filter(c => c != null && c !== false));
// Keeps a number and its unit on one line, and words with a hyphen
export const tied = t => t.replace(/(\d) (?=(ha|km²|m²|°C)(\W|$))/g, "$1\u00a0").replace(/(\p{L})-(?=\p{L})/gu, "$1-\u2060");
export const upper = t => t.charAt(0).toUpperCase() + t.slice(1);

export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const EASE = "cubic-bezier(.2,.8,.2,1)";
// Waits for an animation, but never longer than ms: in a background tab animations stand still
const done = (a, ms) => Promise.race([a.finished.catch(() => {}), new Promise(r => setTimeout(r, ms))]);

const PATHS = { chevron: "m4 6 4 4 4-4", close: "m4 4 8 8m0-8-8 8", layers: "M8 2.2 14 5.4 8 8.6 2 5.4zM2.6 8.6 8 11.4l5.4-2.8M2.6 11.4 8 14.2l5.4-2.8", check: "m3.5 8.4 3 3 6-6.6" };
export const icon = (name, cls = "") => svg("svg", { width: 16, height: 16, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true", class: "icon " + cls }, svg("path", { d: PATHS[name], pathLength: name === "check" ? 1 : null }));

// New content comes in softly. Short, because it happens on every click.
export function enter(node) {
  if (!calm()) node.animate([{ opacity: 0, filter: "blur(4px)", translate: "0 5px" }, { opacity: 1, filter: "blur(0)", translate: "0 0" }], { duration: 190, easing: EASE });
  return node;
}
export const shake = node => { if (!calm()) node.animate({ translate: [0, -6, 5, -3, 2, 0].map(x => x + "px 0") }, { duration: 320, easing: "ease-out" }); };

// One choice out of a few: [[value, name, full name]]
export function segments(label, options, value, pick) {
  const buttons = options.map(([v, n, full]) => el("button", { type: "button", "data-v": v, title: full, onclick: () => { if (v !== box.value) { box.classList.add("moving"); box.set(v); pick(v); } } }, n)), box = el("div.segments", { role: "group", "aria-label": label }, buttons);
  const place = () => { const b = buttons.find(b => b.dataset.v === box.value); if (b?.offsetWidth) { box.style.setProperty("--left", b.offsetLeft - 4 + "px"); box.style.setProperty("--right", box.clientWidth - b.offsetLeft - b.offsetWidth - 4 + "px"); box.style.setProperty("--up", b.offsetTop - 4 + "px"); box.style.setProperty("--down", box.clientHeight - b.offsetTop - b.offsetHeight - 4 + "px"); } };
  box.set = v => { box.value = v; for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.v === v)); place(); };
  box.set(value);
  const watch = new ResizeObserver(place); watch.observe(box); buttons.forEach(b => watch.observe(b));
  return box;
}

// Grey shapes in the size of what is coming, only shown when it takes a moment
const bone = (w, h) => el("div.bone", { style: `width:${w};height:${h}px` });
export const bones = kind => el("div.bones", { role: "status", "aria-label": "Loading" }, kind === "list" ? [bone("55%", 30), bone("92%", 16), bone("100%", 40), Array.from({ length: 6 }, () => el("div.pair", el("div.bones", bone("45%", 13), bone("95%", 17), bone("60%", 13)), bone("100%", 42)))]
  : kind === "page" ? [bone("30%", 38), bone("60%", 18), el("div", { style: "height:36px" }), bone("50%", 26), Array.from({ length: 9 }, () => bone("100%", 30))]
  : [bone("40%", 34), bone("35%", 18), bone("90%", 30), bone("65%", 30), bone("100%", 62), bone("100%", 178)]);
export function later(show, ms = 180) { const t = setTimeout(show, ms); return () => clearTimeout(t); }

// A running job: how long it has been running since `start`, and what box.say() was told last
export function busy(start) {
  const title = el("span.wait"), clock = el("span", { "aria-hidden": "true" }), step = el("p.step"), text = el("p"), box = el("div.busy", el("b", title, clock), step, text);
  const tick = () => { const s = Math.round((Date.now() - start) / 1000); clock.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
  const t = setInterval(() => box.isConnected ? tick() : clearInterval(t), 1000);
  box.say = (...words) => { [title, step, text].forEach((e, i) => { if (e.textContent !== words[i]) e.textContent = words[i]; }); step.hidden = !words[1]; };
  tick();
  return box;
}

// A short message goes away by itself. One that `stays` waits for whoever comes back to the page later. Returns how to take it away.
export function toast(text, ok = false, stays = false) {
  const box = document.querySelector("#messages"), t = el(ok ? "div.toast" : "div.toast.plainly", ok ? icon("check") : null, el("span", text));
  const leave = async () => {
    if (t.isConnected && !calm()) await done(t.animate({ opacity: 0, transform: "translateY(8px)" }, { duration: 150, easing: "ease-in", fill: "forwards" }), 250);
    t.remove();
  };
  if (stays) t.append(el("button.round", { type: "button", "aria-label": "Close message", onclick: leave }, icon("close")));
  else { box.querySelector(".toast:not(:has(button))")?.remove(); setTimeout(leave, ok ? 4000 : 7000); }
  box.prepend(t);
  if (!calm()) t.animate([{ opacity: 0, transform: "translateY(14px) scale(.97)", filter: "blur(4px)" }, { opacity: 1, transform: "none", filter: "blur(0)" }], { duration: 300, easing: EASE });
  return leave;
}

// For whoever is busy in another tab or another program: the title says it until the page is in use again
let title, said;
export function beckon(text) {
  if (!document.hidden && document.hasFocus()) return;
  if (document.title !== said) title = document.title;
  document.title = said = text;
  const back = () => { if (!document.hidden && document.title === said) document.title = title; };
  addEventListener("focus", back, { once: true }); document.addEventListener("visibilitychange", back, { once: true });
}

export function ask(title, text, yes) {
  return new Promise(resolve => {
    const d = el("dialog", { "aria-label": title }, el("h2", title), el("p", text), el("div", el("button.secondary", { type: "button", onclick: () => d.close() }, "Keep it"), el("button.danger", { type: "button", onclick: () => d.close("yes") }, yes)));
    d.addEventListener("close", () => { d.remove(); resolve(d.returnValue === "yes"); });
    d.addEventListener("click", e => { if (e.target === d) { const r = d.getBoundingClientRect(); if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) d.close(); } });
    document.body.append(d); d.showModal();
  });
}

// Empties a field. The words dissolve, the field can be used at once.
export function clearField(input) {
  const text = input.value;
  input.value = ""; input.dispatchEvent(new Event("input", { bubbles: true })); input.focus();
  if (!text || calm()) return;
  const cs = getComputedStyle(input), ghost = el("div.ghost", { "aria-hidden": "true" }, text.split(/(?<=\s)/).map(w => el("span", w)));
  Object.assign(ghost.style, { left: input.offsetLeft + "px", top: input.offsetTop + "px", width: input.offsetWidth + "px", height: input.offsetHeight + "px", paddingLeft: parseFloat(cs.paddingLeft) + 1 + "px", font: cs.font, color: cs.color });
  ghost.style.lineHeight = input.offsetHeight + "px";
  input.after(ghost);
  Promise.all([...ghost.children].map((s, i) => done(s.animate({ opacity: 0, translate: "0 5px", filter: "blur(6px)" }, { duration: 220, delay: i * 30, easing: "ease-out", fill: "forwards" }), 900))).then(() => ghost.remove());
}
