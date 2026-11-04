// Page logic: connects the arm builder, the arm view and the figure to the Python worker.
// Every number shown comes from api.py (n1); this file only moves data between the parts.
//
//   python.js   worker connection (call, latestOnly, debounce)
//   builder.js  arm builder form (left)
//   armview.js       SVG drawing to scale, mode animation, KPI strip (centre top)
//   figure-panel.js  figure picker, settings, run, Plotly chart (centre bottom)
//   figures.js       figure library; charts.js chart builders; settings.js settings form
//   drawer.js        explanation and Point card (right)
//   exports.js       export menu (chart, thesis figure, CSV, arm, session)
//   ui.js            tooltips, error toast, file helpers
//
// Linked views: hovering a point of the figure draws its arm as a ghost in the arm view;
// clicking it pins it: the arm view then shows that arm and pose (the builder is unchanged
// until "Use this arm").

import { call, onStatus, latestOnly, debounce } from "./python.js";
import { buildForm, readValues, writeValues, showErrors, markChanged, format } from "./builder.js";
import { initArmView, drawArm, setPlaying, setGhost, renderKpis, infoText } from "./armview.js";
import { initFigurePanel, setFiguresReady, armChanged, setPinned, figureState,
         setFigureState } from "./figure-panel.js";
import { initExports, enableExports } from "./exports.js";
import { showPoint } from "./drawer.js";
import { initTooltips, initToast, showError, downloadText, slug } from "./ui.js";

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  presets: {},              // api.presets()
  reference: null,          // {key, label, params}: preset or loaded file the arm is compared to
  params: null,             // current arm fields (numbers) + name
  valid: false,             // the arm shown in the arm view is valid
  builderValid: false,      // the arm of the builder is valid (the figures use it)
  pose: { q1: 0, q2: 90 },
  mode: 1,
  amplitude: 4,             // [deg] largest joint swing of the animation
  overlays: { dimensions: true, ellipse: true, modeDirection: false, commanded: true, exaggeration: 20 },
  lastPose: null,           // last api.pose_state result
  lastParams: null,         // arm of lastPose
  lastAnim: null,           // last api.mode_frames result
  fieldNames: [],           // ArmParams fields (from api.field_specs)
  figuresReady: false,
  pinned: null,             // {row, index}: point of the figure shown in the arm view
};

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

const STEPS = ["Loading Python", "Loading numpy, scipy", "Loading n1", "Loading figures", "Ready"];

function showStep(step) {
  const k = STEPS.indexOf(step);
  $("progress").style.width = `${(100 * (k + 1)) / STEPS.length}%`;
  $("status").textContent = step;
}

onStatus(async (msg) => {
  if (msg.step === "Failed") {
    $("status").textContent = "Python could not be loaded";
    showError(`Python could not be loaded: ${msg.error}`,
              "Check the internet connection (Pyodide is loaded from cdn.jsdelivr.net) and reload.");
    return;
  }
  if (state.figuresReady) {                    // packages loaded on demand later (matplotlib)
    $("status").textContent = msg.step === "Packages loaded" ? "Ready" : `${msg.step}…`;
    return;
  }
  if (msg.step !== "Arm ready") {
    showStep(msg.step);
    return;
  }
  await startArm();
  showStep("Loading figures");
  await call("load_figures");                  // imports pandas (~4 s), arm view stays usable
  state.figuresReady = true;
  showStep("Ready");
  $("status").textContent = `Python ready in ${(performance.now() / 1000).toFixed(1)} s`;
  setTimeout(() => $("progress-line").classList.add("done"), 400);
  setFiguresReady();
});

// Second loading step: builder and arm view (numpy + scipy only)
async function startArm() {
  const [{ result: presets }, { result: specs }] =
    await Promise.all([call("presets"), call("field_specs")]);
  state.presets = presets;
  state.fieldNames = specs.map((s) => s.name);
  buildForm($("form"), specs, onFieldChange);
  $("preset").innerHTML = Object.entries(presets)
    .map(([key, p]) => `<option value="${key}">${key} · ${p.label}</option>`).join("");
  for (const id of ["preset", "reset-arm", "arm-name", "save-arm", "load-arm"]) $(id).disabled = false;
  applyReference({ key: "A", label: presets.A.label, params: presets.A.params });
  enableExports();
  await refreshArm();
}

// ---------------------------------------------------------------------------
// Arm builder
// ---------------------------------------------------------------------------

// Loads a reference arm (preset or file) into the builder
function applyReference(reference) {
  state.reference = reference;
  state.params = { ...reference.params };
  writeValues(state.params);
  $("arm-name").value = state.params.name;
  if (![...$("preset").options].some((o) => o.value === reference.key)) {
    $("preset").add(new Option(`File · ${reference.label}`, reference.key));
  }
  $("preset").value = reference.key;
  afterArmChange();
}

// commit = false while a builder slider moves (arm view only), true on release or typing
function onFieldChange(name, commit) {
  const values = readValues();
  if (Object.values(values).some((v) => v === null)) {      // a field is not a number
    state.builderValid = false;
    if (!state.pinned) setArmInvalid("Some fields are not numbers.");
    return;
  }
  state.params = { ...values, name: $("arm-name").value };
  afterArmChange(commit);
}

function afterArmChange(commit = true) {
  markChanged(state.reference.params);
  const ref = state.reference.params;
  const modified = Object.keys(ref).some((k) => k !== "name" && state.params[k] !== ref[k]);
  $("modified-dot").hidden = !modified;
  $("arm-title").textContent = state.params.name;
  refreshArmSoon();
  // figures are heavier: they re-run when a slider is released, not while it moves
  if (state.figuresReady && commit) armChanged();
}

function setArmInvalid(message) {
  state.valid = false;
  $("arm-svg").classList.add("invalid");
  $("arm-message").textContent = message;
  $("arm-message").hidden = false;
  $("kpis").innerHTML = "";
  $("derived").innerHTML = "";
  $("arm-info").textContent = "";
  draw();
}

function renderDerived(summary) {
  const rows = [
    ["Total moving mass", `${format(Number(summary.total_moving_mass.toPrecision(4)))} kg`],
    ["Reach l1 + l2", `${format(Number(summary.reach.toPrecision(4)))} m`],
    ["a1, a2, a3", [summary.a1, summary.a2, summary.a3].map((v) => v.toPrecision(3)).join(", ") + " kg m²"],
    ["Gravity A, B", `${summary.A.toPrecision(3)}, ${summary.B.toPrecision(3)} kg m`],
    ["g A / k1", summary.gA_over_k1.toExponential(2)],
    ["g B / k2", summary.gB_over_k2.toExponential(2)],
  ];
  $("derived").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

// ---------------------------------------------------------------------------
// Arm view: check_arm + pose_state + mode_frames, latest request only
// ---------------------------------------------------------------------------

// Arm and pose shown in the arm view: the pinned point, or the builder
function viewArm() {
  if (!state.pinned) return { params: state.params, pose: state.pose };
  const row = state.pinned.row;
  const params = Object.fromEntries(state.fieldNames.map((k) => [k, row[k]]));
  return { params: { ...params, name: row.name }, pose: { q1: row.q1_deg, q2: row.q2_deg } };
}

const refreshArm = latestOnly(async () => {
  try {
    // the builder arm is always checked (field messages, derived values, figures)
    const { result: check, seconds: s1 } = await call("check_arm", { params: state.params });
    state.builderValid = check.ok;
    if (!check.ok) {
      showErrors(check.errors);
      $("derived").innerHTML = "";
      if (!state.pinned) {
        setArmInvalid(check.message.split(": ").slice(1).join(": ") || check.message);
        return;
      }
    } else {
      showErrors({});
      renderDerived(check.summary);
    }
    // the arm shown: the pinned point (always valid, it was computed) or the builder
    const { params, pose: viewPose } = viewArm();
    state.valid = true;
    $("arm-message").hidden = true;

    const { q1, q2 } = viewPose;
    const { result: pose, seconds: s2 } = await call("pose_state",
      { params, q1_deg: q1, q2_deg: q2, exaggeration: state.overlays.exaggeration });
    const { result: anim, seconds: s3 } = await call("mode_frames",
      { params, q1_deg: q1, q2_deg: q2, mode: state.mode, amplitude_deg: state.amplitude });
    // drawn once both are known, so that the arm never shows frames of the previous pose
    state.lastPose = pose;
    state.lastParams = params;
    state.lastAnim = anim;
    draw();
    // Python time of the three calls (the transfer adds a few ms)
    $("last-run").textContent = `arm view ${Math.round(1000 * (s1 + s2 + s3))} ms`;
  } catch (err) {
    setArmInvalid(err.error);
    showError(err.error, err.details);
  }
});
const refreshArmSoon = debounce(refreshArm, 50);

// Redraws the arm from the last results (overlay changes need no Python call)
function draw() {
  if (!state.lastPose) return;
  const options = { ...state.overlays, mode: state.mode, amplitude: state.amplitude, invalid: !state.valid };
  drawArm(state.lastPose, state.lastParams, options, state.valid ? state.lastAnim : null);
  if (!state.valid) return;
  renderKpis($("kpis"), state.lastPose);
  $("arm-info").textContent = infoText(state.lastPose, options);
}

// Dragging the TCP: inverse kinematics on the current elbow branch, then a normal pose update
const dragTcp = latestOnly(async (x, y) => {
  if (!state.valid || state.pinned) return;
  try {
    const { result } = await call("pose_from_tcp",
      { params: state.params, x, y, elbow_up: state.pose.q2 < 0 });
    setPose(Number(result.q_deg[0].toFixed(1)), Number(result.q_deg[1].toFixed(1)));
    await refreshArm();
  } catch (err) {
    showError(err.error, err.details);
  }
});

function setPose(q1, q2) {
  state.pose = { q1, q2 };
  for (const [q, value] of [["q1", q1], ["q2", q2]]) {
    $(q).value = value;
    $(`${q}-slider`).value = value;
  }
}

// ---------------------------------------------------------------------------
// Linked views: hover (ghost) and pinned point
// ---------------------------------------------------------------------------

// Rows of a CSV computed elsewhere may lack the arm or the joint positions
const hasPositions = (row) => row && ["x_elbow", "y_elbow", "x_tcp", "y_tcp"].every((c) => typeof row[c] === "number");
const hasArm = (row) => row && [...state.fieldNames, "q1_deg", "q2_deg"].every((c) => typeof row[c] === "number");

function onHover(row) {
  setGhost(hasPositions(row) ? [[0, 0], [row.x_elbow, row.y_elbow], [row.x_tcp, row.y_tcp]] : null);
  if (!state.pinned) showPoint($("point"), row);
}

function onPin(row, index) {
  if (!row) {
    if (state.pinned) unpin();
    return;
  }
  if (!hasArm(row)) {                    // nothing to show in the arm view: only the Point card
    showPoint($("point"), row);
    return;
  }
  state.pinned = { row, index };
  const parts = [`q1 = ${fmtShort(row.q1_deg)}°`, `q2 = ${fmtShort(row.q2_deg)}°`, `${fmtShort(row.m_P)} kg`];
  for (const [c, name] of [["mass_factor", "mass ×"], ["stiffness_factor", "stiffness ×"]]) {
    if (c in row) parts.push(`${name}${fmtShort(row[c])}`);
  }
  $("pin-text").textContent = `Pinned: ${parts.join(", ")}`;
  $("pin-badge").hidden = false;
  setPoseControls(false);
  showPoint($("point"), row, { pinned: true, onUse: useArm, onRelease: unpin });
  setPinned(index);
  refreshArm();
}

function unpin() {
  state.pinned = null;
  $("pin-badge").hidden = true;
  setPoseControls(true);
  showPoint($("point"), null);
  setPinned(null);
  refreshArm();
}

// "Use this arm": the pinned arm and pose go into the builder
function useArm() {
  const row = state.pinned.row;
  const params = Object.fromEntries(state.fieldNames.map((k) => [k, row[k]]));
  state.params = { ...params, name: $("arm-name").value };
  writeValues(state.params);
  setPose(row.q1_deg, row.q2_deg);
  unpin();
  afterArmChange();
}

function setPoseControls(enabled) {
  for (const id of ["q1", "q2", "q1-slider", "q2-slider"]) $(id).disabled = !enabled;
}

const fmtShort = (v) => String(Number(Number(v).toPrecision(4)));

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

function parseAngle(text) {
  const value = Number(String(text).trim().replace(",", "."));
  return Number.isFinite(value) ? value : null;
}

for (const q of ["q1", "q2"]) {
  $(`${q}-slider`).addEventListener("input", (e) => {
    state.pose[q] = Number(e.target.value);
    $(q).value = e.target.value;
    refreshArmSoon();
  });
  $(q).addEventListener("change", (e) => {
    const value = parseAngle(e.target.value);
    if (value === null) {
      e.target.value = state.pose[q];
      return;
    }
    state.pose[q] = value;
    $(`${q}-slider`).value = value;
    refreshArmSoon();
  });
}

for (const mode of [1, 2]) {
  $(`mode-${mode}`).addEventListener("click", () => {
    state.mode = mode;
    for (const m of [1, 2]) {
      $(`mode-${m}`).classList.toggle("active", m === mode);
      $(`mode-${m}`).setAttribute("aria-pressed", String(m === mode));
    }
    refreshArmSoon();
  });
}

let playing = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function updatePlay() {
  setPlaying(playing);
  $("icon-pause").hidden = !playing;
  $("icon-play").hidden = playing;
}
$("play").addEventListener("click", () => {
  playing = !playing;
  updatePlay();
});
updatePlay();

$("amplitude").addEventListener("input", (e) => {
  state.amplitude = Number(e.target.value);
  refreshArmSoon();
});
for (const [id, key] of [["show-dimensions", "dimensions"], ["show-ellipse", "ellipse"],
                         ["show-direction", "modeDirection"], ["show-commanded", "commanded"]]) {
  $(id).addEventListener("change", (e) => {
    state.overlays[key] = e.target.checked;
    draw();
  });
}
$("exaggeration").addEventListener("input", (e) => {
  state.overlays.exaggeration = Number(e.target.value);
  $("exaggeration-value").textContent = e.target.value;
  refreshArmSoon();                        // the commanded pose depends on E: new pose_state
});

$("preset").addEventListener("change", (e) => {
  const key = e.target.value;
  const preset = state.presets[key];
  if (preset) applyReference({ key, label: preset.label, params: preset.params });
  else if (state.reference.key === key) applyReference(state.reference);
});
$("reset-arm").addEventListener("click", () => applyReference(state.reference));
$("arm-name").addEventListener("input", (e) => {
  state.params = { ...state.params, name: e.target.value };
  $("arm-title").textContent = e.target.value;
});
$("pin-use").addEventListener("click", useArm);
$("pin-release").addEventListener("click", unpin);

// Save / load arm (a small JSON file with every field and the name)
function saveArm() {
  const { name, ...fields } = state.params;
  const file = { format: "n1-arm", version: 1, saved: new Date().toISOString(), name, params: fields };
  downloadText(`${slug(name)}.json`, JSON.stringify(file, null, 2) + "\n");
}
$("save-arm").addEventListener("click", saveArm);
$("load-arm").addEventListener("click", () => $("load-arm-file").click());
$("load-arm-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";                   // so that the same file can be loaded again
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    const params = { ...(data.params || data), name: data.name || data.params?.name || file.name };
    const { result: check } = await call("check_arm", { params });
    if (!check.ok) {
      showError(`${file.name}: not a valid arm. ${check.message}`);
      return;
    }
    applyReference({ key: `file:${file.name}`, label: params.name, params: check.params });
  } catch (err) {
    showError(`${file.name} could not be read: ${err.error || err.message}`, err.details || "");
  }
});

// Session: arm (with its reference preset), pose, arm-view options, figure and settings
function sessionData() {
  const { name, ...fields } = state.params;
  return {
    arm: { name, params: fields }, reference: { key: state.reference.key, label: state.reference.label },
    pose: state.pose, mode: state.mode, amplitude: state.amplitude, overlays: state.overlays,
    figure: figureState(),
  };
}

async function applySession(data, fileName) {
  const params = { ...data.arm.params, name: data.arm.name };
  const { result: check } = await call("check_arm", { params });
  if (!check.ok) throw new Error(`the arm of the session is not valid. ${check.message}`);
  const preset = state.presets[data.reference?.key];
  applyReference(preset ? { key: data.reference.key, label: preset.label, params: preset.params }
                        : { key: `file:${fileName}`, label: params.name, params: check.params });
  state.params = { ...check.params };                // the session arm, maybe modified vs its preset
  writeValues(state.params);
  $("arm-name").value = state.params.name;
  setPose(data.pose.q1, data.pose.q2);
  state.mode = data.mode || 1;
  state.amplitude = data.amplitude || state.amplitude;
  $("amplitude").value = state.amplitude;
  for (const m of [1, 2]) $(`mode-${m}`).classList.toggle("active", m === state.mode);
  Object.assign(state.overlays, data.overlays || {});
  for (const [id, key] of [["show-dimensions", "dimensions"], ["show-ellipse", "ellipse"],
                           ["show-direction", "modeDirection"], ["show-commanded", "commanded"]]) {
    $(id).checked = state.overlays[key];
  }
  $("exaggeration").value = state.overlays.exaggeration;
  $("exaggeration-value").textContent = state.overlays.exaggeration;
  afterArmChange(false);
  if (data.figure) setFigureState(data.figure);
}

// Help popover, explanation drawer, Esc
$("help-button").addEventListener("click", () => {
  $("help").hidden = !$("help").hidden;
  $("help-button").setAttribute("aria-expanded", String(!$("help").hidden));
});
$("drawer-toggle").addEventListener("click", () => {
  const layout = $("layout");
  if (window.innerWidth >= 1280) layout.classList.toggle("drawer-closed");
  else layout.classList.toggle("drawer-open");
  if (window.Plotly && $("chart").data) Plotly.Plots.resize($("chart"));
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  $("help").hidden = true;
  $("toast").hidden = true;
  $("layout").classList.remove("drawer-open");
});

initTooltips();
initToast();
initArmView($("arm-svg"), dragTcp);
initFigurePanel({ getArm: () => (state.builderValid ? state.params : null), onHover, onPin });
initExports({ saveArm, sessionData, applySession });
showPoint($("point"), null);
