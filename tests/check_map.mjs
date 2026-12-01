// Exercise the real map component's render and click protocol without a listening socket.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const root = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const features = (directory, name) => JSON.parse(read(directory + "/" + name + ".geojson")).features;
const messages = [];
const listeners = new Map();
const rendered = { strokes: 0, fills: 0 };
class Path {
  rings = [];
  moveTo(x, y) { this.rings.push([[x, y]]); }
  lineTo(x, y) { this.rings.at(-1).push([x, y]); }
  closePath() {}
  arc(x, y, radius) { this.circle = [x, y, radius]; }
}
const context = {
  clearRect() {}, fillRect() {}, fillText() {},
  fill() { rendered.fills++; },
  stroke() { rendered.strokes++; },
  isPointInPath(path, x, y) {
    if (path.circle) {
      const [cx, cy, radius] = path.circle;
      return Math.hypot(cx - x, cy - y) <= radius;
    }
    let inside = false;
    for (const ring of path.rings) {
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [ax, ay] = ring[i], [bx, by] = ring[j];
        if ((ay > y) !== (by > y) && x < (bx - ax) * (y - ay) / (by - ay) + ax) inside = !inside;
      }
    }
    return inside;
  },
};
const canvas = {
  clientWidth: 1000, clientHeight: 540, getContext: () => context,
  setPointerCapture() {}, setAttribute() {}, addEventListener: (event, callback) => listeners.set(event, callback),
};
const elements = new Map([["canvas", canvas]]);
const makeElement = () => ({ style: {}, append() {}, replaceChildren() {}, setAttribute() {} });
const document = {
  documentElement: {},
  querySelector(selector) {
    if (!elements.has(selector)) elements.set(selector, makeElement());
    return elements.get(selector);
  },
  createElement: makeElement, createTextNode: text => text,
};
const parent = { postMessage: value => messages.push(value) };
const bridge = { addEventListener: (event, callback) => listeners.set(event, callback) };
const sandbox = vm.createContext({
  document, parent, window: bridge, Path2D: Path, ResizeObserver: class { observe() {} },
});
const code = read("map_component/index.html").split("<script>")[1].split("</script>")[0];
vm.runInContext(code, sandbox);
assert.equal(messages[0].type, "streamlit:componentReady");

const iris = features("phase2", "iris_indicators");
const stops = features("processed", "stops");
const routes = features("processed", "tram");
const layers = [
  { id: "iris", label: "IRIS", features: iris, color: "#abc", opacity: .5 },
  { id: "tram", label: "Tram", features: routes, color: "#f00", opacity: 1, width: 2 },
  { id: "stops", label: "Stops", features: stops, color: "#123", opacity: 1 },
];
const render = (metric, visible, language = "en", strings = {}) => listeners.get("message")({
  source: parent, data: { type: "streamlit:render", args: {
    bounds: [4.65,45.54,5.10,45.96], metric, highlight: [], layers: visible, language, strings,
  }},
});
render("coverage_300m_pct", layers);
assert.ok(rendered.strokes >= iris.length + routes.length);
assert.ok(rendered.fills >= iris.length + stops.length);
const withinScreen = ([lon, lat]) => {
  sandbox.coords = [lon, lat];
  return vm.runInContext("screen(coords)", sandbox);
};
const click = ([offsetX, offsetY]) => {
  listeners.get("pointerdown")({offsetX, offsetY, pointerId: 1});
  listeners.get("pointerup")({offsetX, offsetY});
};
const stop = stops.find(f => f.properties.iris_assignment === "assigned");
click(withinScreen(stop.geometry.coordinates));
assert.match(elements.get("#detail").textContent, /Accessible|Inaccessible|Unknown accessibility/);

render("coverage_500m_pct", layers.slice(0, 2));
click(withinScreen(stop.geometry.coordinates));
assert.equal(messages.at(-1).type, "streamlit:setComponentValue");
assert.equal(messages.at(-1).value.code, String(stop.properties.iris_code));
const initialClick = messages.at(-1).value.id;
assert.match(elements.get("#detail").textContent, /within 500 m/);
render("coverage_500m_pct", layers.slice(0, 2), "fr", {distance: "à moins de {radius} m", reset: "Recentrer"});
assert.match(elements.get("#detail").textContent, /à moins de 500 m/);
assert.equal(document.documentElement.lang, "fr");
assert.equal(elements.get("#reset").textContent, "Recentrer");
const before = vm.runInContext("scale", sandbox);
const wheel = deltaY => listeners.get("wheel")({deltaY, deltaMode: 0, offsetX: 500, offsetY: 270, preventDefault() {}});
wheel(-1);
const fine = vm.runInContext("scale", sandbox);
assert.ok(fine > before && fine / before < 1.002);
wheel(-120);
const notch = vm.runInContext("scale", sandbox);
assert.ok(notch > fine && notch / fine < 1.1);
wheel(120);
wheel(1);
assert.ok(Math.abs(vm.runInContext("scale", sandbox) / before - 1) < 1e-12);
elements.get("#plus").onclick();
assert.ok(vm.runInContext("scale", sandbox) > before);
listeners.get("pointerdown")({offsetX: 500, offsetY: 270, pointerId: 1});
listeners.get("pointermove")({offsetX: 545, offsetY: 293});
listeners.get("pointerup")({offsetX: 545, offsetY: 293});
const camera = vm.runInContext("JSON.stringify([cx, cy, scale])", sandbox);
click(withinScreen(stop.geometry.coordinates));
assert.notEqual(messages.at(-1).value.id, initialClick);
render("coverage_500m_pct", layers.slice(0, 2));
assert.equal(vm.runInContext("JSON.stringify([cx, cy, scale])", sandbox), camera);
elements.get("#reset").onclick();
assert.equal(vm.runInContext("scale", sandbox), before);
console.log("PASS Map render protocol, actual IRIS/stops/routes, stop tooltip, IRIS click, zoom and reset");
