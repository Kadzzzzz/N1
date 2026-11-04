// Figure panel (centre bottom): figure picker, settings, cost estimate, auto-run or
// "out of date" banner, Plotly chart, hover / click events.
// Only the figure on screen is computed. A figure re-runs by itself when its estimated cost is
// below AUTO_RUN_SECONDS (or when its sweeps are already in the cache); otherwise the chart is
// dimmed with a banner and waits for Run.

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
  result: null,          // last api.run_figure result drawn
  rows: [],              // rows of its main table
  pinned: null,          // pinned row index in rows, or null
  hooks: null,           // {getArm, onHover, onPin}
};

const plotlyReady = new Promise((resolve) => {
  if (window.Plotly) resolve();
  else $("plotly-js").addEventListener("load", resolve);
});

// hooks.getArm() -> current arm fields or null if invalid; hooks.onHover(row | null);
// hooks.onPin(row | null)
export function initFigurePanel(hooks) {
  panel.hooks = hooks;
  for (const [id, fig] of Object.entries(FIGURES)) {
    if (fig.defaults) panel.settings[id] = structuredClone(fig.defaults);
  }
  buildPicker();
  showFigureHeader();
  $("picker-button").addEventListener("click", () => togglePicker());
  $("run").addEventListener("click", () => run());
  $("settings-reset").addEventListener("click", () => {
    const owner = settingsOwner(panel.figureId);
    panel.settings[owner] = structuredClone(FIGURES[owner].defaults);
    showSettings();
    update();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") togglePicker(false); });
  document.addEventListener("click", (e) => {
    if (!$("picker").hidden && !e.target.closest("#picker, #picker-button")) togglePicker(false);
  });
}

// Called once pandas is loaded
export function setFiguresReady() {
  panel.ready = true;
  $("picker-button").disabled = false;
  $("run").disabled = false;
  update();
}

// The arm (or anything the figure depends on) changed: re-run or mark out of date
export const armChanged = debounce(() => update(), 300);

// Ring on the pinned point (index in the rows of the main table), or none
export function setPinned(index) {
  panel.pinned = index;
  if (panel.result) draw();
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
}

function showSettings() {
  const owner = settingsOwner(panel.figureId);
  const fig = FIGURES[owner];
  buildSettings($("figure-settings"), fig.settings, panel.settings[owner], (values) => {
    panel.settings[owner] = values;
    update();
  });
  const shared = owner !== panel.figureId ? `same data as ${owner} · ` : "";
  $("figure-note").textContent = shared + (fig.note || "");
}

// ---------------------------------------------------------------------------
// Estimate, run, draw
// ---------------------------------------------------------------------------

function request() {
  return { figure_id: panel.figureId, params: panel.hooks.getArm(),
           settings: panel.settings[settingsOwner(panel.figureId)] };
}

// Auto-run if cheap (or cached), otherwise show the "out of date" banner
const update = latestOnly(async () => {
  if (!panel.ready) return;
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
  $("chart-banner").hidden = false;
  $("chart-banner").classList.toggle("clickable", runnable);
  $("chart-banner").onclick = runnable ? () => run() : null;
}

const run = latestOnly(async () => {
  const args = request();
  if (!args.params) return;
  const fig = FIGURES[panel.figureId];
  $("run").disabled = true;
  $("chart-banner").textContent = "Running…";
  $("chart-banner").hidden = false;
  $("chart-banner").onclick = null;
  try {
    const { result, seconds } = await call("run_figure", args);
    if (panel.result !== result) panel.hooks.onPin(null);       // new table: release the pin
    panel.result = result;
    panel.rows = rowsOf(result.tables.main);
    panel.figureDrawn = fig.id;
    await draw();
    $("chart").classList.remove("stale");
    $("chart-banner").hidden = true;
    $("chart-empty").hidden = true;
    $("figure-cost").textContent = `${panel.rows.length} points · ${seconds.toFixed(2)} s`;
    $("last-run").textContent = `${fig.id} ${seconds.toFixed(2)} s`;
  } catch (err) {
    setStale(`${fig.id} failed: ${err.error}`);
    showError(`${fig.id} failed: ${err.error}`, err.details);
  } finally {
    $("run").disabled = false;
  }
});

async function draw() {
  await plotlyReady;
  const fig = FIGURES[panel.figureDrawn];
  const { traces, layout } = fig.build(panel.result, { pinned: panel.pinned });
  const chart = $("chart");
  await Plotly.react(chart, traces, layout, {
    displaylogo: false, responsive: true, modeBarButtons: [["toImage", "zoom2d", "resetScale2d"]],
  });
  if (!chart.dataset.linked) {                      // event handlers, once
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
