// Arm view: SVG drawing of the arm at one pose, overlays, mode animation and KPI strip.
// All positions come from api.pose_state / api.mode_frames; this file only draws them.
//
// Drawing units: the reach l1 + l2 is 100 units, base at (0, 0), y up in the world
// (the SVG y axis points down, hence the minus sign in pt()).

const NS = "http://www.w3.org/2000/svg";
const VISUAL_PERIOD = 1.6;        // [s] one period of the animation on screen (slowed down)

const COLORS = {
  arm: "#2B2B28", ring: "#FFFFFF", faint: "#E3E3DF", ghost: "#D6D6D1",
  accent: "#2E6F9E", mode: "#C8553D", sag: "#B7791F", danger: "#B42318", payload: "#8C8C86",
};

let svg = null;
let scale = 100;                  // drawing units per metre
let current = null;               // {state, params, options} of the last draw
let frames = [];                  // animation frames [[base, elbow, tcp], ...] in metres
let playing = false;
let rafId = null;
let animationStart = 0;

export function initArmView(svgElement) {
  svg = svgElement;
  svg.setAttribute("viewBox", "-118 -112 236 224");
}

// world [x, y] in metres -> SVG [x, y]
function pt([x, y]) {
  return [x * scale, -y * scale];
}

function el(tag, attrs = {}, parent = svg) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  parent.appendChild(node);
  return node;
}

function fmt(value, digits = 3) {
  return Number(value.toPrecision(digits)).toLocaleString("en-US");
}

// Draws the arm. state = api.pose_state result, params = arm fields,
// options = {ellipse, modeDirection, sag, sagScale, mode, invalid}
export function drawArm(state, params, options) {
  current = { state, params, options };
  svg.innerHTML = "";
  scale = 100 / state.reach;
  svg.classList.toggle("invalid", Boolean(options.invalid));
  const unstable = !state.stable;

  // reach circle and ground under the base
  el("circle", { cx: 0, cy: 0, r: 100, fill: "none", stroke: COLORS.faint,
                 "stroke-dasharray": "2 3", "stroke-width": 0.8 });
  el("path", { d: "M -6 9 L 6 9 L 0 0 Z", fill: "#EDEDEA", stroke: COLORS.arm, "stroke-width": 1 });
  el("line", { x1: -12, y1: 9, x2: 12, y2: 9, stroke: COLORS.arm, "stroke-width": 1.2 });
  for (let x = -12; x < 12; x += 4) {
    el("line", { x1: x, y1: 9, x2: x + 3, y2: 13, stroke: COLORS.arm, "stroke-width": 0.8 });
  }

  // gravity arrow (top left)
  if (params.g > 0) {
    el("line", { x1: -110, y1: -106, x2: -110, y2: -90, stroke: COLORS.arm, "stroke-width": 1.2 });
    el("path", { d: "M -113 -92 L -110 -86 L -107 -92 Z", fill: COLORS.arm });
    const label = el("text", { x: -104, y: -95, class: "svg-label" });
    label.textContent = `g = ${fmt(params.g)} m/s²`;
  }

  // static sag overlay: rigid arm at the motor angles (dashed) + deflected arm exaggerated
  if (options.sag) {
    polyline(state.rigid_positions, { stroke: COLORS.ghost, "stroke-width": 2.5,
                                      "stroke-dasharray": "4 3" });
    polyline(state.sag_positions, { stroke: COLORS.sag, "stroke-width": 2 });
    const [x, y] = pt(state.sag_positions[2]);
    const label = el("text", { x: x + 6, y: y + 12, class: "svg-label", fill: COLORS.sag });
    label.textContent = `sag ×${options.sagScale}`;
  }

  // light ghost of the rest pose (visible when the arm moves)
  el("g", { id: "ghost" });

  // the arm itself (moved by the animation)
  const color = unstable ? COLORS.danger : COLORS.arm;
  const arm = el("g", { id: "arm" });
  el("line", { id: "link1", stroke: color, "stroke-width": 7, "stroke-linecap": "round" }, arm);
  el("line", { id: "link2", stroke: color, "stroke-width": 6, "stroke-linecap": "round" }, arm);
  const mP = params.m_P || 0;
  if (mP > 0) {
    const side = 5 + 2.5 * Math.sqrt(mP);
    el("rect", { id: "payload", width: side, height: side, rx: 1.5, fill: COLORS.payload,
                 "fill-opacity": 0.35, stroke: COLORS.payload, "stroke-width": 1,
                 "data-tip": `Payload ${fmt(mP)} kg` }, arm);
  }
  const joints = [
    ["base", 6.5, `Shoulder · k1 = ${fmt(state.k[0])} N m/rad · deflection ${fmt(state.deflection_deg[0], 2)}°`],
    ["elbow", 5.5, `Elbow · k2 = ${fmt(state.k[1])} N m/rad · deflection ${fmt(state.deflection_deg[1], 2)}°`],
    ["tcp", 3, "TCP"],
  ];
  for (const [id, r, tip] of joints) {
    el("circle", { id: `joint-${id}`, r, fill: COLORS.ring, stroke: color, "stroke-width": 2.2,
                   "data-tip": tip }, arm);
  }
  if ((params.m_B || 0) > 0) {
    el("circle", { id: "actuator-elbow", r: 2.4, fill: color, "data-tip":
                   `Elbow actuator ${fmt(params.m_B)} kg` }, arm);
  }
  if ((params.m_C || 0) > 0) {
    el("circle", { id: "actuator-wrist", r: 2.4, fill: color, "data-tip":
                   `Wrist ${fmt(params.m_C)} kg` }, arm);
  }
  placeArm(state.positions);

  // overlays at the TCP
  if (state.stable && options.ellipse) drawEllipse(state);
  if (state.stable && options.modeDirection) drawModeDirection(state, options.mode);
}

function polyline(points, attrs, parent = svg) {
  return el("polyline", { points: points.map((p) => pt(p).join(",")).join(" "), fill: "none",
                          "stroke-linecap": "round", "stroke-linejoin": "round", ...attrs }, parent);
}

// Moves the arm elements to positions [base, elbow, tcp] (metres)
function placeArm(positions) {
  const [a, b, c] = positions.map(pt);
  const set = (id, attrs) => {
    const node = svg.querySelector(`#${id}`);
    if (node) for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  };
  set("link1", { x1: a[0], y1: a[1], x2: b[0], y2: b[1] });
  set("link2", { x1: b[0], y1: b[1], x2: c[0], y2: c[1] });
  set("joint-base", { cx: a[0], cy: a[1] });
  set("joint-elbow", { cx: b[0], cy: b[1] });
  set("joint-tcp", { cx: c[0], cy: c[1] });
  set("actuator-elbow", { cx: b[0], cy: b[1] });
  set("actuator-wrist", { cx: c[0], cy: c[1] });
  const payload = svg.querySelector("#payload");
  if (payload) {
    const side = Number(payload.getAttribute("width"));
    set("payload", { x: c[0] - side / 2, y: c[1] - side / 2 });
  }
}

// Static compliance ellipse at the TCP, largest axis = 22 % of the reach (normalised, as in
// plots.workspace); the true value is in the KPI strip.
function drawEllipse(state) {
  const { C_max, C_min, angle_deg } = state.compliance;
  const [x, y] = pt(state.positions[2]);
  const rx = 22;
  const ry = Math.max(22 * C_min / C_max, 0.6);
  el("ellipse", { cx: x, cy: y, rx, ry, transform: `rotate(${-angle_deg} ${x} ${y})`,
                  fill: COLORS.accent, "fill-opacity": 0.08, stroke: COLORS.accent,
                  "stroke-width": 1.2, "data-tip": "Static compliance ellipse at the TCP (scaled)" });
}

// Direction of the TCP motion in the selected mode: double arrow through the TCP
function drawModeDirection(state, mode) {
  const ux = state.U[0][mode - 1];
  const uy = state.U[1][mode - 1];
  const norm = Math.hypot(ux, uy) || 1;
  const [x, y] = pt(state.positions[2]);
  const dx = (20 * ux) / norm;
  const dy = (-20 * uy) / norm;
  if (!svg.querySelector("#arrow-head")) {
    const defs = el("defs");
    const marker = el("marker", { id: "arrow-head", viewBox: "0 0 10 10", refX: 8, refY: 5,
                                  markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, defs);
    el("path", { d: "M 0 0 L 10 5 L 0 10 Z", fill: COLORS.mode }, marker);
  }
  el("line", { x1: x - dx, y1: y - dy, x2: x + dx, y2: y + dy, stroke: COLORS.mode,
               "stroke-width": 1.6, "marker-start": "url(#arrow-head)", "marker-end": "url(#arrow-head)",
               "data-tip": `Direction of the TCP motion in mode ${mode}` });
}

// ---------------------------------------------------------------------------
// Mode animation: frames from api.mode_frames, interpolated at the screen frame rate
// ---------------------------------------------------------------------------

export function setFrames(newFrames) {
  frames = newFrames || [];
  if (!playing) return;
  if (frames.length) startLoop();
  else stopLoop();
}

export function setPlaying(value) {
  playing = value;
  if (playing && frames.length) startLoop();
  else stopLoop();
}

function startLoop() {
  if (rafId === null) {
    animationStart = performance.now();
    rafId = requestAnimationFrame(tick);
  }
  drawGhost();
}

function stopLoop() {
  if (rafId !== null) cancelAnimationFrame(rafId);
  rafId = null;
  if (current) placeArm(current.state.positions);
  const ghost = svg && svg.querySelector("#ghost");
  if (ghost) ghost.innerHTML = "";
}

function drawGhost() {
  const ghost = svg.querySelector("#ghost");
  if (!ghost || !current) return;
  ghost.innerHTML = "";
  polyline(current.state.positions, { stroke: COLORS.ghost, "stroke-width": 5 }, ghost);
}

function tick(now) {
  // drawArm() rebuilds the SVG: put the ghost back if it is gone
  if (!svg.querySelector("#ghost polyline")) drawGhost();
  // the first frame time can be slightly before animationStart: clamp to 0
  const elapsed = Math.max(now - animationStart, 0) / 1000;
  const phase = (elapsed % VISUAL_PERIOD) / VISUAL_PERIOD;
  const x = phase * frames.length;
  const i = Math.floor(x) % frames.length;
  const j = (i + 1) % frames.length;
  const w = x - Math.floor(x);
  const positions = frames[i].map((p, k) => [
    p[0] + (frames[j][k][0] - p[0]) * w,
    p[1] + (frames[j][k][1] - p[1]) * w,
  ]);
  placeArm(positions);
  rafId = requestAnimationFrame(tick);
}

// ---------------------------------------------------------------------------
// KPI strip
// ---------------------------------------------------------------------------

// Fills `container` with the main numbers of the pose (or the reason why there are none)
export function renderKpis(container, state, mode) {
  if (!state.stable) {
    container.innerHTML = `<div class="kpi-warning">No stable equilibrium</div>
      <div class="kpi-note">K + dG/dq is not positive definite at this pose: the joints are too
      soft to hold the arm against gravity (buckling).</div>`;
    return;
  }
  const sag = Math.hypot(state.sag[0], state.sag[1]);
  const items = [
    ["f1", `${state.f[0].toFixed(2)} Hz`, "First natural frequency"],
    ["f2", `${state.f[1].toFixed(2)} Hz`, "Second natural frequency"],
    ["shoulder", `${Math.round(100 * state.strain_share[0][0])} %`,
     "Share of the strain energy of mode 1 stored in the shoulder joint (e11)"],
    ["payload", `${Math.round(100 * state.kinetic_share.payload[0])} %`,
     "Share of the kinetic energy of mode 1 carried by the payload"],
    ["sag", `${(1000 * sag).toFixed(1)} mm`,
     "Static sag of the TCP: flexible arm vs rigid arm at the same motor angles"],
    ["compliance", `${(1e6 * state.compliance.C_max).toFixed(1)} µm/N`,
     "Largest static compliance at the TCP (long axis of the ellipse)"],
  ];
  container.innerHTML = items.map(([name, value, tip]) =>
    `<div class="kpi" data-tip="${tip}"><span class="kpi-name">${name}</span>` +
    `<span class="kpi-value">${value}</span></div>`).join("") +
    `<div class="kpi-note">Mode ${mode}: real period ${(1000 / state.f[mode - 1]).toFixed(0)} ms, ` +
    `animation slowed down</div>`;
}
