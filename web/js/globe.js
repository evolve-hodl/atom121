// The globe of the start page: every find as a spike standing on the surface, its height is the size of the changed area.
import { el, calm, MORE, LESS } from "./util.js";

const RAD = Math.PI / 180, SPIN = 3.2;   // degrees a second
const point = (lon, lat) => { const p = lat * RAD, l = lon * RAD, c = Math.cos(p); return [c * Math.sin(l), Math.sin(p), c * Math.cos(l)]; };

export function globe(countries, finds, open) {
  const canvas = el("canvas", { "aria-label": "Globe with all finds", role: "img" }), tip = el("div.globe-tip", { hidden: true }), box = el("div.globe", canvas, tip), g = canvas.getContext("2d");
  const rings = countries.features.flatMap(f => (f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates).map(p => p.map(r => r.map(c => point(...c)))));
  const marks = finds.map(f => ({ f, p: point(f.lon, f.lat), h: 1.012 + .24 * Math.sqrt(Math.min(1, f.km2 / 5000)) }));
  let lon = 35, lat = 14, W = 0, H = 0, R = 0, cx = 0, cy = 0, hot = null, held = null, seen = true, last = 0;

  // Turned so that lon/lat is in the middle: x right, y up, z towards the viewer
  let sl, cl, sp, cp;
  const turn = ([x, y, z]) => { const a = x * cl - z * sl, b = x * sl + z * cl; return [a, y * cp - b * sp, y * sp + b * cp]; };
  const size = () => {
    const d = Math.min(2, devicePixelRatio || 1); W = box.clientWidth; H = box.clientHeight; canvas.width = W * d; canvas.height = H * d; g.setTransform(d, 0, 0, d, 0, 0);
    const wide = W > 860; R = wide ? Math.min(H * .47, W * .33, (W - words() - 16) / 2.1) : Math.min(W * .47, H * .3); cx = wide ? W - R * 1.1 : W / 2; cy = wide ? H * .53 : H - R * 1.12; draw();
  };
  // How far the text beside the globe reaches to the right. The globe takes the room that is left
  const words = () => {
    const line = document.createRange(), left = box.getBoundingClientRect().left;
    return Math.max(0, ...[...box.parentElement.querySelectorAll("h1, h1 + p")].map(e => { line.selectNodeContents(e); return line.getBoundingClientRect().right - left; }));
  };
  function draw() {
    sl = Math.sin(lon * RAD); cl = Math.cos(lon * RAD); sp = Math.sin(lat * RAD); cp = Math.cos(lat * RAD);
    g.clearRect(0, 0, W, H);
    g.fillStyle = "#101112"; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fill();
    g.fillStyle = "#2f2f31"; g.strokeStyle = "#101112"; g.lineWidth = .7;
    for (const polygon of rings) {
      g.beginPath(); let any = false;
      for (const ring of polygon) {
        const t = ring.map(turn); if (!t.some(q => q[2] > 0)) continue; any = true;
        // What lies behind the edge is pushed onto the edge, so that shapes close along the horizon
        t.forEach(([x, y, z], i) => { const k = z < 0 ? 1 / (Math.hypot(x, y) || 1) : 1; g[i ? "lineTo" : "moveTo"](cx + x * k * R, cy - y * k * R); }); g.closePath();
      }
      if (any) { g.fill("evenodd"); g.stroke(); }
    }
    g.lineWidth = Math.max(1.1, R / 330); g.lineCap = "round";
    for (const d of ["down", "up"]) {
      g.strokeStyle = d === "up" ? MORE : LESS; g.globalAlpha = .85; g.beginPath();
      for (const m of marks) {
        const [x, y, z] = m.z = turn(m.p); if (m.f.direction !== d || z < .02) continue;
        g.moveTo(cx + x * R, cy - y * R); g.lineTo(cx + x * R * m.h, cy - y * R * m.h);
      }
      g.stroke();
    }
    g.globalAlpha = 1;
    if (hot) { const [x, y] = hot.z, k = hot.h * R; g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.moveTo(cx + x * R, cy - y * R); g.lineTo(cx + x * k, cy - y * k); g.stroke(); g.fillStyle = "#fff"; g.beginPath(); g.arc(cx + x * k, cy - y * k, 4, 0, 7); g.fill(); }
  }
  function near(e) {
    const r = canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top; let best = null, least = 14;
    for (const m of marks) if (m.z?.[2] > .02) for (const k of [m.h, 1]) { const d = Math.hypot(cx + m.z[0] * R * k - px, cy - m.z[1] * R * k - py) - (m.f.known ? 3 : 0); if (d < least) { least = d; best = m; } }
    return best;
  }
  function point_at(m) {
    if (m === hot) return; hot = m; tip.hidden = !m; canvas.style.cursor = m ? "pointer" : "grab";
    if (m) { const x = cx + m.z[0] * R * m.h, y = cy - m.z[1] * R * m.h, right = x > W - 280; tip.replaceChildren(el("b", m.f.name), el("span", m.f.headline)); tip.style.cssText = `left:${x + (right ? -14 : 14)}px;top:${y}px;translate:${right ? "-100%" : 0} -50%`; }
    draw();
  }
  canvas.onpointerdown = e => { held = { x: e.clientX, y: e.clientY, lon, lat, moved: false }; if (e.pointerType === "mouse") canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = e => {
    if (!held) return point_at(near(e));
    const dx = e.clientX - held.x, dy = e.clientY - held.y; if (Math.hypot(dx, dy) > 4) held.moved = true;
    if (held.moved) { hot = null; tip.hidden = true; lon = held.lon - dx / R / RAD; lat = Math.max(-70, Math.min(70, held.lat + dy / R / RAD)); draw(); }
  };
  canvas.onpointerup = e => { const was = held; held = null; if (was && !was.moved) { const m = near(e); if (m) open(m.f); } };
  canvas.onpointercancel = () => { held = null; };
  canvas.onpointerleave = () => { if (!held) point_at(null); };
  new ResizeObserver(size).observe(box);
  document.fonts.ready.then(() => { if (box.isConnected) size(); });
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; }).observe(box);
  const step = now => {
    if (!box.isConnected && last) return;
    if (seen && !held && !hot && !calm()) { lon += SPIN * Math.min(.05, (now - last) / 1000 || 0); draw(); }
    last = now; requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  return box;
}
