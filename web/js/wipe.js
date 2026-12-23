// Two images on top of each other with a divider that can be dragged. The range field makes it work with the keyboard too.
import { el } from "./util.js";

export function wipe(before, after, [was, now], name, start = 50) {
  const input = el("input", { type: "range", min: 0, max: 100, step: .5, value: start, "aria-label": `Divider between ${was} and ${now}` });
  const box = el("div.wipe", el("img", { src: after, alt: `${name}, ${now}`, draggable: "false" }), el("img.was", { src: before, alt: `${name}, ${was}`, draggable: "false" }), el("i.rule", { "aria-hidden": "true" }), input, el("span.when.a", was), el("span.when.b", now));
  const set = () => box.style.setProperty("--x", input.value + "%");
  input.oninput = set; set();
  return box;
}
