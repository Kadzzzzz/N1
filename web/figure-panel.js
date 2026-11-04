// Figure panel (centre bottom): figure picker, settings, cost estimate, auto-run or
// "out of date" banner, Plotly chart, hover / click events, path-A runs, CSV loading.
//
// Path B: only the figure on screen is computed. It re-runs by itself when its estimated cost
// is below AUTO_RUN_SECONDS (or its sweeps are cached); otherwise the chart is dimmed with a
// banner and waits for Run.
// Path A (V1-V3): never automatic. "Run quick" / "Run full" send one simulation per request
// (api.verification_point), so that the progress is shown and Cancel stops between two
// simulations; the arm view stays usable meanwhile.
// A CSV computed elsewhere (main.py, verification.py, later N2/N3) can replace the computed
// data of any figure ("Load CSV").

import { call, latestOnly, debounce } from "./python.js";
import { FIGURES, GROUPS, settingsOwner } from "./figures.js";
import { buildSettings } from "./settings.js";
import { showExplanation } from "./drawer.js";
import { rowsOf } from "./plot-style.js";
import { showError } from "./ui.js";

const AUTO_RUN_SECONDS = 1.0;
const $ = (id) => document.getElementById(id);

const panel = {
  figureId: "F1",
  settings: {},          // settings per owner figure id (F2a and F2b share those of F1)
  ready: false,          // figures loaded (pandas imported)
  choices: { params: [], columns: [] },     // what custom figures can sweep and plot
  shown: null,           // {figureId, result, source: "computed" | file name} on screen
  rows: [],              // rows of its main table
  pinned: null,          // pinned row index in rows, or null
  pathA: {},             // figure id -> result of the last path-A run
  loaded: {},            // figure id -> {result, name}: results loaded from a CSV
  run: null,             // path-A run in progress: {figureId, cancel}
  secondsPerSimulation: 3.0,                // path A, updated after each simulation
  hooks: null,           // {getArm, onHover, onPin}
};

const plotlyReady = new Promise((resolve) => {
  if (window.Plotly) resolve();
  else $("plotly-js").addEventListener("load", resolve);
});

// hooks.getArm() -> current arm fields or null if invalid; hooks.onHover(row | null);
// hooks.onPin(row | null, index)
export function initFigurePanel(hooks) {
  panel.hooks = hooks;
  for (const [id, fig] of Object.entries(FIGURES)) {
    if (fig.defaults) panel.settings[id] = structuredClone(fig.defaults);
  }
  buildPicker();
  showFigureHeader();
  $("picker-button").addEventListener("click", () => togglePicker());
  $("run").addEventListener("click", () => run());
  $("run-quick").addEventListener("click", () => runVerification("quick"));
  $("run-full").addEventListener("click", () => runVerification("full"));
  $("cancel-run").addEventListener("click", () => { if (panel.run) panel.run.cancel = true; });
  $("settings-reset").addEventListener("click", () => {
    const owner = settingsOwner(panel.figureId);
    panel.settings[owner] = structuredClone(FIGURES[owner].defaults);
    showSettings();
    update();
  });
  $("load-csv").addEventListener("click", () => $("load-csv-file").click());
  $("load-csv-file").addEventListener("change", loadCsv);
  $("loaded-clear").addEventListener("click", () => {
    delete panel.loaded[panel.figureId];
    showFigureHeader();
    update();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") togglePicker(false); });
  document.addEventListener("click", (e) => {
    if (!$("picker").hidden && !e.target.closest("#picker, #picker-button")) togglePicker(false);
  });
}

// Called once pandas is loaded
export async function setFiguresReady() {
  panel.ready = true;
  for (const id of ["picker-button", "run", "load-csv"]) $(id).disabled = false;
  try {
    panel.choices = (await call("custom_options")).result;
  } catch (err) {
    showError(err.error, err.details);
  }
  showSettings();
  update();
}

// The arm (or anything the figure depends on) changed: re-run or mark out of date
export const armChanged = debounce(() => update(), 300);

// Ring on the pinned point (index in the rows of the main table), or none
export function setPinned(index) {
  panel.pinned = index;
  if (panel.shown) draw();
}

// What is on screen, for the exports: {figure, result, settings, source} or null
export function currentFigure() {
  if (!panel.shown || panel.shown.figureId !== panel.figureId) return null;
  return { figure: FIGURES[panel.figureId], result: panel.shown.result, source: panel.shown.source,
           settings: panel.settings[settingsOwner(panel.figureId)] || panel.shown.result.meta.settings };
}

// Session: figure on screen and the settings of every figure
export function figureState() {
  return { figureId: panel.figureId, settings: structuredClone(panel.settings) };
}

export function setFigureState(saved) {
  for (const [id, values] of Object.entries(saved.settings || {})) {
    if (FIGURES[id]) panel.settings[id] = values;
  }
  if (FIGURES[saved.figureId]) panel.figureId = saved.figureId;
  panel.hooks.onPin(null);
  showFigureHeader();
  update();
}

// ---------------------------------------------------------------------------
// Picker and settings
// ---------------------------------------------------------------------------

function buildPicker() {
  $("picker").innerHTML = GROUPS.map((group) => `
    <div class="picker-group">${group}</div>
    ${Object.values(FIGURES).filter((f) => f.group === group).map((f) => `
      <button class="picker-item" role="menuitem" data-id="${f.id}">
        <span class="picker-item-id">${f.id}</span>
        <span><span class="picker-item-question">${f.question}</span>
        <span class="picker-item-hint">${f.hint}</span></span>
      </button>`).join("")}`).join("");
  for (const item of $("picker").querySelectorAll(".picker-item")) {
    item.addEventListener("click", () => selectFigure(item.dataset.id));
  }
}

function togglePicker(open = $("picker").hidden) {
  $("picker").hidden = !open;
  $("picker-button").setAttribute("aria-expanded", String(open));
  if (open) $("picker").querySelector(`[data-id="${panel.figureId}"]`)?.focus();
}

function selectFigure(id) {
  togglePicker(false);
  if (id === panel.figureId) return;
  panel.figureId = id;
  panel.hooks.onPin(null);                  // a pinned row belongs to the previous table
  showFigureHeader();
  update();
}

function showFigureHeader() {
  const fig = FIGURES[panel.figureId];
  $("picker-group").textContent = `${fig.group} ·`;
  $("picker-id").textContent = fig.id;
  $("figure-title").textContent = fig.question;
  showExplanation($("explanation"), fig);
  showSettings();
  const loaded = panel.loaded[fig.id];
  $("loaded-badge").hidden = !loaded;
  if (loaded) $("loaded-text").textContent = `Loaded: ${loaded.name}`;
}

function showSettings() {
  const fig = FIGURES[panel.figureId];
  const pathA = fig.path === "A";
  $("figure-settings").hidden = pathA;
  $("path-a").hidden = !pathA || Boolean(panel.run);
  $("run").hidden = pathA;
  $("settings-reset").hidden = pathA;
  if (pathA) {
    showPathAButtons(fig);
    $("figure-note").textContent = "path A: full non-linear simulations, never run automatically";
    return;
  }
  const owner = settingsOwner(panel.figureId);
  buildSettings($("figure-settings"), FIGURES[owner].settings, panel.settings[owner], (values) => {
    panel.settings[owner] = values;
    update();
  }, panel.choices);
  const shared = owner !== panel.figureId ? `same data as ${owner} · ` : "";
  $("figure-note").textContent = shared + (FIGURES[owner].note || "");
}

// Run quick / Run full, with the number of simulations and the estimated time
async function showPathAButtons(fig) {
  for (const grid of ["quick", "full"]) {
    $(`${grid}-text`).textContent = fig.grids[grid];
    if (!panel.ready) continue;
    try {
      const { result } = await call("verification_plan", { kind: fig.id, grid });
      const n = result.tasks.length;
      $(`${grid}-text`).textContent = `${fig.grids[grid]} · ${n} simulations · ≈ ${duration(n * panel.secondsPerSimulation)}`;
    } catch (err) {
      showError(err.error, err.details);
    }
  }
}

function duration(seconds) {
  return seconds < 90 ? `${Math.round(seconds)} s` : `${(seconds / 60).toFixed(1)} min`;
}

// ---------------------------------------------------------------------------
// Path B: estimate, run
// ---------------------------------------------------------------------------

function request() {
  return { figure_id: panel.figureId, params: panel.hooks.getArm(),
           settings: panel.settings[settingsOwner(panel.figureId)] };
}

// What to show for the figure on screen: loaded CSV, path-A result, or path-B computation
const update = latestOnly(async () => {
  if (!panel.ready) return;
  const id = panel.figureId;
  if (panel.loaded[id]) return show(id, panel.loaded[id].result, panel.loaded[id].name);
  if (FIGURES[id].path === "A") {
    if (panel.pathA[id]) return show(id, panel.pathA[id], "computed");
    clearChart("Path A is never run automatically: use Run quick (less than a minute), Run full, " +
               "or load the CSV written by verification.py.");
    return;
  }
  const args = request();
  if (!args.params) {
    setStale("The arm is not valid: fix the fields on the left.");
    return;
  }
  try {
    const { result: cost } = await call("estimate_cost", args);
    if (cost.points_to_compute === 0 || cost.seconds < AUTO_RUN_SECONDS) {
      await run();
    } else {
      $("figure-cost").textContent = `${cost.points} points · ≈ ${cost.seconds.toFixed(1)} s`;
      if (!panel.shown || panel.shown.figureId !== id) clearChart("");
      setStale(`Out of date — Run (≈ ${cost.seconds.toFixed(1)} s)`, true);
    }
  } catch (err) {
    setStale(err.error);
    showError(err.error, err.details);
  }
});

function setStale(message, runnable = false) {
  $("chart").classList.add("stale");
  $("chart-banner").textContent = message;
  $("chart-banner").hidden = !message;
  $("chart-banner").classList.toggle("clickable", runnable);
  $("chart-banner").onclick = runnable ? () => run() : null;
}

// Empty chart with a message (what to do)
function clearChart(message) {
  panel.shown = null;
  panel.rows = [];
  if (window.Plotly) Plotly.purge($("chart"));
  delete $("chart").dataset.linked;
  $("chart-empty").textContent = message;
  $("chart-empty").hidden = !message;
  $("chart-banner").hidden = true;
  $("figure-cost").textContent = "";
}

const run = latestOnly(async () => {
  const args = request();
  if (!args.params || FIGURES[args.figure_id].path === "A") return;
  const id = args.figure_id;
  $("run").disabled = true;
  setStale("Running…");
  try {
    const { result, seconds } = await call("run_figure", args);
    if (panel.figureId !== id) return;                         // another figure was picked
    await show(id, result, "computed");
    $("figure-cost").textContent = `${panel.rows.length} points · ${seconds.toFixed(2)} s`;
    $("last-run").textContent = `${id} ${seconds.toFixed(2)} s`;
  } catch (err) {
    setStale(`${id} failed: ${err.error}`);
    showError(`${id} failed: ${err.error}`, err.details);
  } finally {
    $("run").disabled = false;
  }
});

// Draws a result (a new table releases the pinned point)
async function show(figureId, result, source) {
  if (!panel.shown || panel.shown.result !== result) panel.hooks.onPin(null);
  panel.shown = { figureId, result, source };
  panel.rows = rowsOf(result.tables.main);
  await draw();
  $("chart").classList.remove("stale");
  $("chart-banner").hidden = true;
  $("chart-empty").hidden = true;
  if (source !== "computed") $("figure-cost").textContent = `${panel.rows.length} rows from ${source}`;
}

// ---------------------------------------------------------------------------
// Path A: one simulation per request, progress, cancel
// ---------------------------------------------------------------------------

async function runVerification(grid) {
  const fig = FIGURES[panel.figureId];
  const params = panel.hooks.getArm();
  if (!params) {
    showError("The arm is not valid: fix the fields on the left.");
    return;
  }
  const { result: plan } = await call("verification_plan", { kind: fig.id, grid });
  const tasks = plan.tasks;
  if (grid === "full" && !window.confirm(
    `${fig.id}, full grid: ${tasks.length} simulations, about ${duration(tasks.length * panel.secondsPerSimulation)}. ` +
    "The page stays usable meanwhile. Run it?")) return;
  panel.run = { figureId: fig.id, cancel: false };
  $("path-a").hidden = true;
  $("progress-a").hidden = false;
  $("progress-bar").max = tasks.length;
  const rows = [];
  try {
    for (const task of tasks) {
      if (panel.run.cancel) break;
      $("progress-bar").value = rows.length;
      $("progress-text").textContent = `${rows.length} / ${tasks.length} simulations` +
        (rows.length ? ` · ≈ ${duration((tasks.length - rows.length) * panel.secondsPerSimulation)} left` : "");
      const { result: row, seconds } = await call("verification_point", { kind: fig.id, params, task });
      rows.push(row);
      if (rows.length > 1) panel.secondsPerSimulation = 0.7 * panel.secondsPerSimulation + 0.3 * seconds;
      else panel.secondsPerSimulation = seconds;    // the first one includes the import of n1.simulate
    }
    if (rows.length) {
      const { result } = await call("verification_table", { kind: fig.id, params, rows, grid });
      panel.pathA[fig.id] = result;
      if (panel.figureId === fig.id) {
        await show(fig.id, result, "computed");
        $("figure-cost").textContent = `${rows.length} / ${tasks.length} simulations` +
          (rows.length < tasks.length ? " (cancelled)" : "");
      }
    }
  } catch (err) {
    showError(`${fig.id} failed: ${err.error}`, err.details);
  } finally {
    panel.run = null;
    $("progress-a").hidden = true;
    showSettings();
  }
}

// ---------------------------------------------------------------------------
// Results loaded from a CSV
// ---------------------------------------------------------------------------

async function loadCsv(event) {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  const id = panel.figureId;
  try {
    const text = await file.text();
    const params = panel.hooks.getArm() || "A";
    const { result } = await call("load_results", { figure_id: id, csv_text: text, params,
                                                    settings: panel.settings[settingsOwner(id)] || {} });
    panel.loaded[id] = { result, name: file.name };
    showFigureHeader();
    await show(id, result, file.name);
  } catch (err) {
    showError(`${file.name}: ${err.error || err.message}`, err.details || "");
  }
}

// ---------------------------------------------------------------------------
// Drawing and linked events
// ---------------------------------------------------------------------------

async function draw() {
  await plotlyReady;
  const fig = FIGURES[panel.shown.figureId];
  const { traces, layout } = fig.build(panel.shown.result, { pinned: panel.pinned });
  const chart = $("chart");
  await Plotly.react(chart, traces, layout, {
    displaylogo: false, responsive: true, modeBarButtons: [["toImage", "zoom2d", "resetScale2d"]],
  });
  if (!chart.dataset.linked) {                      // event handlers, once per chart
    chart.dataset.linked = "1";
    chart.on("plotly_hover", (e) => {
      const index = pointIndex(e);
      if (index !== null) panel.hooks.onHover(panel.rows[index]);
    });
    chart.on("plotly_unhover", () => panel.hooks.onHover(null));
    chart.on("plotly_click", (e) => {
      const index = pointIndex(e);
      if (index !== null) panel.hooks.onPin(panel.rows[index], index);
    });
  }
}

// Row index of the point under the cursor (customdata of the point traces)
function pointIndex(event) {
  const point = event.points && event.points[0];
  if (!point || point.customdata === undefined || point.customdata === null) return null;
  const index = Array.isArray(point.customdata) ? point.customdata[0] : point.customdata;
  return Number.isInteger(index) && panel.rows[index] ? index : null;
}
