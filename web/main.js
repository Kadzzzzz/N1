// Page logic: connects the arm builder, the arm view and the figure to the Python worker.
// Every number shown comes from api.py (n1); this file only moves data between the parts.
//
//   python.js   worker connection (call, latestOnly, debounce)
//   builder.js  arm builder form (left)
//   armview.js  SVG drawing, mode animation, KPI strip (centre top)
//   figures.js  figure library: settings and Plotly chart builders (centre bottom)
//   ui.js       tooltips, error toast, file helpers

import { call, onStatus, latestOnly, debounce } from "./python.js";
import { buildForm, readValues, writeValues, showErrors, markChanged, format } from "./builder.js";
import { initArmView, drawArm, setPlaying, renderKpis, infoText } from "./armview.js";
import { FIGURES } from "./figures.js";
import { initTooltips, initToast, showError, downloadText, slug } from "./ui.js";

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  presets: {},              // api.presets()
  reference: null,          // {key, label, params}: preset or loaded file the arm is compared to
  params: null,             // current arm fields (numbers) + name
  valid: false,
  pose: { q1: 0, q2: 90 },
  mode: 1,
  amplitude: 4,             // [deg] largest joint swing of the animation
  overlays: { dimensions: true, ellipse: true, modeDirection: false, commanded: true, exaggeration: 20 },
  lastPose: null,           // last api.pose_state result
  lastParams: null,         // arm of lastPose
  lastAnim: null,           // last api.mode_frames result
  figuresReady: false,
  figure: FIGURES.F1,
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
  $("run").disabled = false;
  runFigure();
});

// Second loading step: builder and arm view (numpy + scipy only)
async function startArm() {
  const [{ result: presets }, { result: specs }] =
    await Promise.all([call("presets"), call("field_specs")]);
  state.presets = presets;
  buildForm($("form"), specs, onFieldChange);
  $("preset").innerHTML = Object.entries(presets)
    .map(([key, p]) => `<option value="${key}">${key} · ${p.label}</option>`).join("");
  for (const id of ["preset", "reset-arm", "arm-name", "save-arm", "load-arm"]) $(id).disabled = false;
  applyReference({ key: "A", label: presets.A.label, params: presets.A.params });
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
    setArmInvalid("Some fields are not numbers.");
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
  if (state.figuresReady && commit) runFigureSoon();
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

const refreshArm = latestOnly(async () => {
  const params = state.params;
  try {
    const { result: check, seconds: s1 } = await call("check_arm", { params });
    if (!check.ok) {
      showErrors(check.errors);
      setArmInvalid(check.message.split(": ").slice(1).join(": ") || check.message);
      return;
    }
    showErrors({});
    state.valid = true;
    $("arm-message").hidden = true;
    renderDerived(check.summary);

    const { q1, q2 } = state.pose;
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
  if (!state.valid) return;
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
// Figure (M1: F1 only, re-run automatically when the arm changes)
// ---------------------------------------------------------------------------

const plotlyReady = new Promise((resolve) => {
  if (window.Plotly) resolve();
  else $("plotly-js").addEventListener("load", resolve);
});

const runFigure = latestOnly(async () => {
  if (!state.valid) {
    $("chart").classList.add("stale");
    return;
  }
  const fig = state.figure;
  $("run").disabled = true;
  $("figure-cost").textContent = "Running…";
  try {
    const { result, seconds } = await call("run_figure",
      { figure_id: fig.id, params: state.params, settings: fig.defaults });
    await plotlyReady;
    $("chart").querySelector(".empty")?.remove();
    const { traces, layout } = fig.build(result);
    await Plotly.react($("chart"), traces, layout, {
      displaylogo: false, responsive: true,
      modeBarButtons: [["toImage", "zoom2d", "resetScale2d"]],
    });
    $("chart").classList.remove("stale");
    $("figure-cost").textContent = `${result.rows.length} points · ${seconds.toFixed(2)} s`;
  } catch (err) {
    $("figure-cost").textContent = "Failed";
    showError(`${fig.id} failed: ${err.error}`, err.details);
  } finally {
    $("run").disabled = false;
  }
});
const runFigureSoon = debounce(runFigure, 300);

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
$("run").addEventListener("click", runFigure);

// Save / load arm (a small JSON file with every field and the name)
$("save-arm").addEventListener("click", () => {
  const { name, ...fields } = state.params;
  const file = { format: "n1-arm", version: 1, saved: new Date().toISOString(), name, params: fields };
  downloadText(`${slug(name)}.json`, JSON.stringify(file, null, 2) + "\n");
});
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
