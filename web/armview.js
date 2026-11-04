// Arm view: drawing of the arm TO SCALE (axes in metres, same scale on x and y), overlays,
// mode animation, draggable TCP, KPI strip and info line.
// All positions come from api.pose_state / api.mode_frames; this file only draws them.
//
// The axes are fixed (±1.5 m) while the arm fits in them, so that a longer link really looks
// longer; they grow (by steps of 0.25 m) only for an arm that does not fit.

import { viridis } from "./plot-style.js";

const NS = "http://www.w3.org/2000/svg";
export const VISUAL_PERIOD = 1.6;     // [s] one period of the animation on screen
const ELLIPSE_SIZE = 0.12;            // drawn semi-major axis of the compliance ellipse / reach
const MARGIN = { left: 46, right: 64, top: 8, bottom: 34 };

const COLORS = {
  text: "#5A5A55", axis: "#8C8C86", grid: "#EEEEEA", faint: "#E3E3DF",
  undeformed: "#999999", commanded: "#1C1C1A", accent: "#2E6F9E", mode: "#C8553D",
  joint: "#1C1C1A", danger: "#B42318", payload: "#8C8C86",
};

let svg = null;
let onDrag = null;                    // callback(x, y) [m] while the TCP handle is dragged
let current = null;                   // {state, params, options}
let anim = null;                      // last api.mode_frames result
let playing = false;
let rafId = null;
let animationStart = 0;
let view = null;                      // {span, side, x0, y0}: world -> pixel mapping
let dragging = false;
let ghost = null;                     // [base, elbow, tcp] of the hovered figure point, or null

export function initArmView(svgElement, dragCallback) {
  svg = svgElement;
  onDrag = dragCallback;
  new ResizeObserver(() => render()).observe(svg);
  // Dragging the TCP handle. The listeners are on the <svg> itself, which survives the
  // redraws (the handle is redrawn at every pose update during the drag).
  svg.addEventListener("pointerdown", (event) => {
    if (event.target.id !== "tcp-handle") return;
    dragging = true;
    svg.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  svg.addEventListener("pointermove", (event) => {
    if (!dragging || !view) return;
    const [x, y] = toWorld(event.clientX, event.clientY);
    if (onDrag) onDrag(x, y);
  });
  const stop = () => { dragging = false; };
  svg.addEventListener("pointerup", stop);
  svg.addEventListener("pointercancel", stop);
}

// ---------------------------------------------------------------------------
// Helpers: world [m] <-> pixels, SVG elements
// ---------------------------------------------------------------------------

function px([x, y]) {
  const s = view.side / (2 * view.span);
  return [view.x0 + (x + view.span) * s, view.y0 + (view.span - y) * s];
}

function toWorld(clientX, clientY) {
  const box = svg.getBoundingClientRect();
  const s = view.side / (2 * view.span);
  return [(clientX - box.left - view.x0) / s - view.span, view.span - (clientY - box.top - view.y0) / s];
}

function el(tag, attrs = {}, parent = svg) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  parent.appendChild(node);
  return node;
}

function text(content, attrs, parent = svg) {
  const node = el("text", { class: "svg-text", ...attrs }, parent);
  node.textContent = content;
  return node;
}

function fmt(value, digits = 3) {
  return Number(value.toPrecision(digits)).toLocaleString("en-US");
}

// Half-width of the axes [m]: 1.5 m (both presets fit), larger only for an arm that does not
// fit (multiple of 0.25 m >= 1.1 x reach). Fixed axes = a longer link really looks longer.
function axisSpan(reach) {
  return Math.max(1.5, Math.ceil((1.1 * reach) / 0.25) * 0.25);
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// state = api.pose_state, params = arm fields, animation = api.mode_frames (or null),
// options = {mode, amplitude, dimensions, ellipse, modeDirection, commanded, exaggeration, invalid}
export function drawArm(state, params, options, animation) {
  current = { state, params, options };
  anim = animation && animation.frames && animation.frames.length ? animation : null;
  render();
  updateLoop();
}

// Thin outline of another configuration (the point hovered in the figure), or null
export function setGhost(points) {
  ghost = points;
  render();
}

export function setPlaying(value) {
  playing = value;
  updateLoop();
}

function render() {
  if (!svg || !current) return;
  const { state, params, options } = current;
  const width = svg.clientWidth;
  const height = svg.clientHeight;
  if (width === 0 || height === 0) return;
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.classList.toggle("invalid", Boolean(options.invalid));

  const side = Math.max(Math.min(width - MARGIN.left - MARGIN.right, height - MARGIN.top - MARGIN.bottom), 50);
  view = {
    span: axisSpan(state.reach), side,
    x0: MARGIN.left + (width - MARGIN.left - MARGIN.right - side) / 2,
    y0: MARGIN.top + (height - MARGIN.top - MARGIN.bottom - side) / 2,
  };

  drawAxes();
  const reachPx = (state.reach * side) / (2 * view.span);
  const [ox, oy] = px([0, 0]);
  el("circle", { cx: ox, cy: oy, r: reachPx, fill: "none", stroke: COLORS.faint, "stroke-dasharray": "3 4" });
  drawBase();
  if (params.g > 0) drawGravity(params.g);

  // undeformed arm (grey) and commanded rigid pose theta, exaggerated (dashed)
  polyline(state.positions, { stroke: COLORS.undeformed, "stroke-width": 2, opacity: 0.8 });
  if (options.commanded) {
    polyline(state.commanded_positions, { stroke: COLORS.commanded, "stroke-width": 1.2, "stroke-dasharray": "5 4" });
  }
  if (state.stable && options.ellipse) drawEllipse(state);
  if (anim) drawTrace();
  if (options.dimensions) drawDimensions(state);

  // the arm: coloured segments (|u| of the mode) when the mode is known, plain links otherwise
  const arm = el("g", { id: "arm" });
  if (anim) drawSegments(arm, anim.rest);
  else polyline(state.positions, { stroke: state.stable ? COLORS.joint : COLORS.danger, "stroke-width": 7 }, arm);
  drawBodies(arm, state, params);
  if (state.stable && options.modeDirection) drawModeDirection(state, options.mode);
  if (ghost) {
    polyline(ghost, { stroke: COLORS.accent, "stroke-width": 2, "stroke-dasharray": "6 3",
                      opacity: 0.9, "pointer-events": "none" });
    for (const point of ghost) {
      const [x, y] = px(point);
      el("circle", { cx: x, cy: y, r: 3, fill: COLORS.accent, "pointer-events": "none" });
    }
  }
  if (!options.invalid) drawHandle(state);
  drawLegend(options, state);
  if (anim) drawColorbar(options.mode);
  if (anim && playing) placeFrame(performance.now());
}

function drawAxes() {
  const { span, side, x0, y0 } = view;
  const step = span <= 1.5 ? 0.25 : span <= 3 ? 0.5 : 1;
  const labelEvery = span <= 1.5 ? 2 : 1;
  const grid = el("g", {});
  const n = Math.round(span / step);
  for (let i = -n; i <= n; i++) {
    const v = i * step;
    const [gx] = px([v, 0]);
    const [, gy] = px([0, v]);
    el("line", { x1: gx, y1: y0, x2: gx, y2: y0 + side, stroke: COLORS.grid }, grid);
    el("line", { x1: x0, y1: gy, x2: x0 + side, y2: gy, stroke: COLORS.grid }, grid);
    if (i % labelEvery === 0) {
      const label = String(Number(v.toFixed(2)));
      text(label, { x: gx, y: y0 + side + 14, "text-anchor": "middle" }, grid);
      text(label, { x: x0 - 6, y: gy + 4, "text-anchor": "end" }, grid);
    }
  }
  el("rect", { x: x0, y: y0, width: side, height: side, fill: "none", stroke: COLORS.axis, "stroke-width": 1 });
  text("x [m]", { x: x0 + side / 2, y: y0 + side + 29, "text-anchor": "middle" });
  text("y [m]", { x: 0, y: 0, "text-anchor": "middle",
                  transform: `translate(${x0 - 34} ${y0 + side / 2}) rotate(-90)` });
}

function drawBase() {
  const [ox, oy] = px([0, 0]);
  el("rect", { x: ox - 12, y: oy, width: 24, height: 7, fill: "url(#hatch)", stroke: COLORS.joint, "stroke-width": 1 });
  const defs = el("defs");
  const pattern = el("pattern", { id: "hatch", width: 4, height: 4, patternUnits: "userSpaceOnUse",
                                  patternTransform: "rotate(45)" }, defs);
  el("line", { x1: 0, y1: 0, x2: 0, y2: 4, stroke: COLORS.joint, "stroke-width": 1 }, pattern);
}

function drawGravity(g) {
  const x = view.x0 + view.side - 92;          // bottom right, clear of legend and colour bar
  const y = view.y0 + view.side - 34;
  el("line", { x1: x, y1: y, x2: x, y2: y + 20, stroke: COLORS.joint, "stroke-width": 1.2 });
  el("path", { d: `M ${x - 3.5} ${y + 16} L ${x} ${y + 23} L ${x + 3.5} ${y + 16} Z`, fill: COLORS.joint });
  text(`g = ${fmt(g)} m/s²`, { x: x + 6, y: y + 14 });
}

function polyline(points, attrs, parent = svg) {
  return el("polyline", { points: points.map((p) => px(p).join(",")).join(" "), fill: "none",
                          "stroke-linecap": "round", "stroke-linejoin": "round", ...attrs }, parent);
}

// Link lengths written along each link (to see the real size of the arm)
function drawDimensions(state) {
  const [a, b, c] = state.positions;
  const pairs = [[a, b, `l1 = ${fmt(state.lengths[0])} m`], [b, c, `l2 = ${fmt(state.lengths[1])} m`]];
  for (const [p, q, label] of pairs) {
    const [x1, y1] = px(p);
    const [x2, y2] = px(q);
    const len = Math.hypot(x2 - x1, y2 - y1) || 1;
    // label offset 14 px on the left of the link direction, kept readable (never upside down)
    const nx = -(y2 - y1) / len;
    const ny = (x2 - x1) / len;
    let angle = (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI;
    if (angle > 90) angle -= 180;
    if (angle < -90) angle += 180;
    const mx = (x1 + x2) / 2 - 14 * nx;
    const my = (y1 + y2) / 2 - 14 * ny;
    text(label, { x: mx, y: my, "text-anchor": "middle", "dominant-baseline": "middle",
                  class: "svg-text svg-dimension", transform: `rotate(${angle} ${mx} ${my})` });
  }
}

function drawSegments(parent, points) {
  const n = anim.n_per_link;
  for (let i = 0; i < 2 * n - 1; i++) {
    if (i === n - 1) continue;                      // end of link 1 -> start of link 2: same point
    const m = (anim.magnitude[i] + anim.magnitude[i + 1]) / 2;
    const [x1, y1] = px(points[i]);
    const [x2, y2] = px(points[i + 1]);
    el("line", { class: "seg", "data-i": i, x1, y1, x2, y2, stroke: viridis(m), "stroke-width": 7,
                 "stroke-linecap": "round" }, parent);
  }
}

// Joints, centres of mass, actuators, payload, placed at the three joint points
function drawBodies(parent, state, params) {
  const color = state.stable ? COLORS.joint : COLORS.danger;
  const mP = params.m_P || 0;
  if (mP > 0) {
    const size = 6 + 2.5 * Math.sqrt(mP);
    el("rect", { id: "payload", width: size, height: size, rx: 1.5, fill: COLORS.payload, "fill-opacity": 0.35,
                 stroke: COLORS.payload, "data-tip": `Payload ${fmt(mP)} kg` }, parent);
  }
  state.com.forEach((point, k) => {
    if (!point) return;
    const tip = `Centre of mass of link ${k + 1} (lc${k + 1} = ${fmt(k === 0 ? params.lc1 : params.lc2)} m, ` +
                `m${k + 1} = ${fmt(k === 0 ? params.m1 : params.m2)} kg)`;
    const g = el("g", { id: `com-${k + 1}`, "data-tip": tip }, parent);
    el("circle", { r: 4, fill: "#FFFFFF", stroke: color, "stroke-width": 1.2 }, g);
    el("path", { d: "M -4 0 L 4 0 M 0 -4 L 0 4", stroke: color, "stroke-width": 1 }, g);
  });
  const joints = [
    ["base", `Shoulder · k1 = ${fmt(state.k[0])} N m/rad · static deflection ${fmt(state.deflection_deg[0], 2)}°`],
    ["elbow", `Elbow · k2 = ${fmt(state.k[1])} N m/rad · static deflection ${fmt(state.deflection_deg[1], 2)}°`],
    ["tcp", "TCP"],
  ];
  for (const [id, tip] of joints) {
    el("circle", { id: `joint-${id}`, r: id === "tcp" ? 4 : 5.5, fill: "#FFFFFF", stroke: color,
                   "stroke-width": 2, "data-tip": tip }, parent);
  }
  if ((params.m_B || 0) > 0) {
    el("circle", { id: "actuator-elbow", r: 2.2, fill: color, "data-tip": `Elbow actuator ${fmt(params.m_B)} kg` }, parent);
  }
  placeBodies(state.positions, anim ? anim.rest : null);
}

// Moves joints, payload and centres of mass. joints = [base, elbow, tcp]; points = the
// 2n points of the links (to place the centres of mass on the deformed links), or null.
function placeBodies(joints, points) {
  const [a, b, c] = joints.map(px);
  const set = (id, attrs) => {
    const node = svg.querySelector(`#${id}`);
    if (node) for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  };
  set("joint-base", { cx: a[0], cy: a[1] });
  set("joint-elbow", { cx: b[0], cy: b[1] });
  set("joint-tcp", { cx: c[0], cy: c[1] });
  set("actuator-elbow", { cx: b[0], cy: b[1] });
  const payload = svg.querySelector("#payload");
  if (payload) {
    const size = Number(payload.getAttribute("width"));
    payload.setAttribute("x", c[0] - size / 2);
    payload.setAttribute("y", c[1] - size / 2);
  }
  const { state, params } = current;
  [[params.lc1, params.l1, 0], [params.lc2, params.l2, 1]].forEach(([lc, l, k]) => {
    const node = svg.querySelector(`#com-${k + 1}`);
    if (!node) return;
    let point = state.com[k];
    if (points) {                                   // same fraction lc / l along the drawn link
      const n = anim.n_per_link;
      const t = (lc / l) * (n - 1);
      const i = Math.min(Math.floor(t), n - 2);
      const p0 = points[k * n + i];
      const p1 = points[k * n + i + 1];
      point = [p0[0] + (p1[0] - p0[0]) * (t - i), p0[1] + (p1[1] - p0[1]) * (t - i)];
    }
    const [x, y] = px(point);
    node.setAttribute("transform", `translate(${x} ${y})`);
  });
}

// Static compliance ellipse at the TCP, semi-major axis = 12 % of the reach (as plots.workspace)
function drawEllipse(state) {
  const { C_max, C_min, angle_deg } = state.compliance;
  const [x, y] = px(state.positions[2]);
  const s = view.side / (2 * view.span);
  const rx = ELLIPSE_SIZE * state.reach * s;
  const ry = Math.max((rx * C_min) / C_max, 0.8);
  el("ellipse", { cx: x, cy: y, rx, ry, transform: `rotate(${-angle_deg} ${x} ${y})`, fill: COLORS.accent,
                  "fill-opacity": 0.15, stroke: COLORS.accent, "stroke-width": 1.2,
                  "data-tip": "Static compliance ellipse at the TCP (scaled, see the line under the drawing)" });
}

function drawTrace() {
  const n = anim.n_per_link;
  const tcp = anim.frames.map((frame) => frame[2 * n - 1]);
  polyline([...tcp, tcp[0]], { stroke: COLORS.accent, "stroke-width": 1.5 });
}

// Direction of the TCP motion in the selected mode: double arrow through the TCP
function drawModeDirection(state, mode) {
  const ux = state.U[0][mode - 1];
  const uy = state.U[1][mode - 1];
  const norm = Math.hypot(ux, uy) || 1;
  const halfLength = Math.max(1.3 * (anim ? anim.max_displacement : 0), 0.05 * state.reach);
  const tcp = state.positions[2];
  const p0 = px([tcp[0] - (halfLength * ux) / norm, tcp[1] - (halfLength * uy) / norm]);
  const p1 = px([tcp[0] + (halfLength * ux) / norm, tcp[1] + (halfLength * uy) / norm]);
  const defs = el("defs");
  const marker = el("marker", { id: "arrow-head", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6,
                                markerHeight: 6, orient: "auto-start-reverse" }, defs);
  el("path", { d: "M 0 0 L 10 5 L 0 10 Z", fill: COLORS.mode }, marker);
  el("line", { x1: p0[0], y1: p0[1], x2: p1[0], y2: p1[1], stroke: COLORS.mode, "stroke-width": 1.8,
               "marker-start": "url(#arrow-head)", "marker-end": "url(#arrow-head)",
               "data-tip": `Direction of the TCP motion in mode ${mode}` });
}

// Large transparent circle on the TCP: drag it to move the TCP (inverse kinematics in Python)
function drawHandle(state) {
  const [x, y] = px(state.positions[2]);
  el("circle", { id: "tcp-handle", cx: x, cy: y, r: 12, fill: COLORS.accent, "fill-opacity": 0.15,
                                stroke: COLORS.accent, "stroke-width": 1.5, class: "tcp-handle",
                                "data-tip": "Drag to move the TCP" });
}

function drawLegend(options, state) {
  const items = [["undeformed", { stroke: COLORS.undeformed, "stroke-width": 2 }]];
  if (options.commanded) {
    items.push([`commanded θ (sag ×${fmt(options.exaggeration)})`,
                { stroke: COLORS.commanded, "stroke-width": 1.2, "stroke-dasharray": "5 4" }]);
  }
  if (state.stable && options.ellipse) items.push(["static compliance", { stroke: COLORS.accent, "stroke-width": 6, opacity: 0.35 }]);
  if (anim) items.push(["TCP trace", { stroke: COLORS.accent, "stroke-width": 1.5 }]);
  if (ghost) items.push(["hovered point of the figure", { stroke: COLORS.accent, "stroke-width": 2, "stroke-dasharray": "6 3" }]);
  const x = view.x0 + 8;
  let y = view.y0 + 8;
  const g = el("g", { "pointer-events": "none" });        // never in the way of the TCP handle
  el("rect", { x: x - 4, y: y - 4, width: 178, height: items.length * 15 + 6, fill: "#FFFFFF", "fill-opacity": 0.85,
               stroke: COLORS.faint, rx: 4 }, g);
  for (const [label, style] of items) {
    el("line", { x1: x, y1: y + 6, x2: x + 18, y2: y + 6, ...style }, g);
    text(label, { x: x + 24, y: y + 10 }, g);
    y += 15;
  }
}

function drawColorbar(mode) {
  const x = view.x0 + view.side + 14;
  const y = view.y0 + 10;
  const h = Math.min(view.side - 20, 180);
  const defs = el("defs");
  const gradient = el("linearGradient", { id: "viridis-bar", x1: 0, y1: 1, x2: 0, y2: 0 }, defs);
  for (let i = 0; i <= 8; i++) el("stop", { offset: i / 8, "stop-color": viridis(i / 8) }, gradient);
  el("rect", { x, y, width: 10, height: h, fill: "url(#viridis-bar)", stroke: COLORS.faint });
  text("1", { x: x + 14, y: y + 8 });
  text("0", { x: x + 14, y: y + h });
  text(`|u| mode ${mode} / max`, { x: 0, y: 0, "text-anchor": "middle",
                                    transform: `translate(${x + 36} ${y + h / 2}) rotate(-90)` });
}

// ---------------------------------------------------------------------------
// Mode animation: frames from api.mode_frames, interpolated at the screen frame rate
// ---------------------------------------------------------------------------

function updateLoop() {
  if (playing && anim && rafId === null) {
    animationStart = performance.now();
    rafId = requestAnimationFrame(tick);
  } else if ((!playing || !anim) && rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
    render();                                       // back to the rest pose
  }
}

function tick(now) {
  placeFrame(now);
  rafId = requestAnimationFrame(tick);
}

// Places the arm at the animation time `now` (linear interpolation between two frames)
function placeFrame(now) {
  if (!anim || !svg.querySelector(".seg")) return;
  const frames = anim.frames;
  const elapsed = Math.max(now - animationStart, 0) / 1000;  // first frame time can be early
  const x = ((elapsed % VISUAL_PERIOD) / VISUAL_PERIOD) * frames.length;
  const i = Math.floor(x) % frames.length;
  const j = (i + 1) % frames.length;
  const w = x - Math.floor(x);
  const points = frames[i].map((p, k) => [p[0] + (frames[j][k][0] - p[0]) * w, p[1] + (frames[j][k][1] - p[1]) * w]);
  for (const seg of svg.querySelectorAll(".seg")) {
    const k = Number(seg.dataset.i);
    const [x1, y1] = px(points[k]);
    const [x2, y2] = px(points[k + 1]);
    seg.setAttribute("x1", x1);
    seg.setAttribute("y1", y1);
    seg.setAttribute("x2", x2);
    seg.setAttribute("y2", y2);
  }
  const n = anim.n_per_link;
  placeBodies([points[0], points[n - 1], points[2 * n - 1]], points);
}

// ---------------------------------------------------------------------------
// KPI strip and info line
// ---------------------------------------------------------------------------

function energyBar(shoulder) {
  const pct = Math.round(100 * shoulder);
  return `<div class="energy-bar" data-tip="Strain energy of the mode: shoulder ${pct} %, elbow ${100 - pct} %">
      <span class="shoulder" style="width:${pct}%"></span><span class="elbow"></span></div>
    <div class="energy-legend"><span>shoulder ${pct} %</span><span>elbow ${100 - pct} %</span></div>`;
}

export function renderKpis(container, state) {
  if (!state.stable) {
    container.innerHTML = `<div class="kpi-warning">No stable equilibrium</div>
      <div class="kpi-note">K + dG/dq is not positive definite at this pose: the joints are too
      soft to hold the arm against gravity (buckling).</div>`;
    return;
  }
  const sag = Math.hypot(state.sag[0], state.sag[1]);
  const modes = [0, 1].map((r) => `
    <div class="kpi-mode">
      <div class="kpi" data-tip="Natural frequency of mode ${r + 1}"><span class="kpi-name">f${r + 1}</span>
        <span class="kpi-value">${state.f[r].toFixed(3)} Hz</span></div>
      ${energyBar(state.strain_share[0][r])}
    </div>`).join("");
  const others = [
    ["payload (KE, mode 1)", `${Math.round(100 * state.kinetic_share.payload[0])} %`,
     "Share of the kinetic energy of mode 1 carried by the payload"],
    ["TCP sag", `${(1000 * sag).toFixed(2)} mm`,
     "Static sag of the TCP: flexible arm vs rigid arm at the same motor angles"],
    ["max compliance", `${(1e6 * state.compliance.C_max).toFixed(1)} µm/N`,
     "Largest static compliance at the TCP (long axis of the ellipse)"],
  ].map(([name, value, tip]) =>
    `<div class="kpi" data-tip="${tip}"><span class="kpi-name">${name}</span><span class="kpi-value">${value}</span></div>`);
  container.innerHTML = modes + others.join("");
}

// One line under the drawing: animation speed, amplitude, ellipse scale
export function infoText(state, options) {
  if (!state.stable) return "";
  const parts = [];
  const r = options.mode - 1;
  const f = state.f[r];
  parts.push(`Mode ${options.mode}: real ${f.toFixed(3)} Hz, shown at ${(1 / VISUAL_PERIOD).toFixed(2)} Hz ` +
             `(slow motion ×${(f * VISUAL_PERIOD).toFixed(1)})`);
  if (anim) {
    parts.push(`largest joint swing ${fmt(options.amplitude)}° → largest displacement ` +
               `${(1000 * anim.max_displacement).toFixed(0)} mm, drawn to scale`);
  }
  if (options.ellipse) {
    const perTenth = (1e6 * state.compliance.C_max * 0.1) / (ELLIPSE_SIZE * state.reach);
    parts.push(`ellipse: 0.1 m on the drawing = ${perTenth.toPrecision(3)} µm/N`);
  }
  return parts.join(" · ");
}
