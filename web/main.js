// UI logic. M0: start the worker, show its loading steps, run F1 and draw it,
// time one path-A simulation. Every number shown comes from the worker (n1).

import { FIGURES } from "./figures.js";

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const pending = new Map();           // request id -> {resolve, reject}
let nextId = 0;

const $ = (id) => document.getElementById(id);

// Plotly is loaded with "async" in index.html; charts wait for it here
const plotlyReady = new Promise((resolve) => {
  if (window.Plotly) resolve();
  else $("plotly-js").addEventListener("load", resolve);
});

// Send {fn, args} to the worker; resolves with {result, seconds} or rejects with the Python error
function call(fn, args) {
  const id = nextId++;
  worker.postMessage({ id, fn, args });
  return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
}

worker.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "status") return onStatus(msg);
  const { resolve, reject } = pending.get(msg.id);
  pending.delete(msg.id);
  if (msg.ok) resolve(msg);
  else reject(msg);
};

const STEPS = ["Loading Python", "Loading numpy, scipy, pandas", "Loading n1", "Ready"];

function onStatus(msg) {
  const k = STEPS.indexOf(msg.step);
  $("progress").style.width = `${(100 * (k + 1)) / STEPS.length}%`;
  $("status").textContent = msg.step;
  if (msg.step === "Failed") {
    $("status").textContent = `Python failed to load: ${msg.error}`;
    return;
  }
  if (msg.step !== "Ready") return;
  const t = msg.timings;
  const sinceOpen = performance.now() / 1000;
  $("status").textContent = `Python ready in ${sinceOpen.toFixed(1)} s · ${msg.versions}`;
  log(`Ready ${sinceOpen.toFixed(2)} s after the page was opened (worker: Pyodide ${t.python.toFixed(2)} s, ` +
      `packages ${t.packages.toFixed(2)} s, n1 ${t.n1.toFixed(2)} s)`);
  setTimeout(() => $("progress-line").classList.add("done"), 400);
  $("run-f1").disabled = false;
  $("run-fv").disabled = false;
  runF1();
}

function log(text) {
  const li = document.createElement("li");
  li.textContent = text;
  $("log").appendChild(li);
  console.log("[N1]", text);
}

async function runF1() {
  const fig = FIGURES.F1;
  $("run-f1").disabled = true;
  const t0 = performance.now();
  try {
    const { result, seconds } = await call("run_figure",
      { figure_id: "F1", params: "A", settings: fig.defaults });
    const tPython = performance.now();
    await plotlyReady;
    $("chart").querySelector(".empty")?.remove();     // placeholder text
    const { traces, layout } = fig.build(result);
    await Plotly.react($("chart"), traces, layout, {
      displaylogo: false, responsive: true,
      modeBarButtons: [["toImage", "zoom2d", "resetScale2d"]],
    });
    const total = (performance.now() - t0) / 1000;
    log(`F1: ${result.rows.length} points, Python ${seconds.toFixed(2)} s, ` +
        `total with transfer and drawing ${total.toFixed(2)} s ` +
        `(draw ${((performance.now() - tPython) / 1000).toFixed(2)} s)`);
    $("chart-meta").textContent =
      `${result.rows.length} points · ${result.columns.length} columns · ${total.toFixed(2)} s`;
  } catch (err) {
    log(`F1 failed: ${err.error}`);
    $("chart-meta").textContent = err.error;
  } finally {
    $("run-f1").disabled = false;
  }
}

async function timeFreeVibration() {
  $("run-fv").disabled = true;
  try {
    const { result, seconds } = await call("time_free_vibration",
      { params: "A", q_deg: [0, 90], alpha0_deg: [0.3, 0.3], t_end: 5 });
    log(`free_vibration(t_end=5): ${result.seconds.toFixed(2)} s in Python ` +
        `(${seconds.toFixed(2)} s round trip, ${result.n_samples} samples)`);
  } catch (err) {
    log(`free_vibration failed: ${err.error}`);
  } finally {
    $("run-fv").disabled = false;
  }
}

$("run-f1").addEventListener("click", runF1);
$("run-fv").addEventListener("click", timeFreeVibration);
// First paint of the page (browser paint timing), for the M0 report
new PerformanceObserver((list) => {
  for (const entry of list.getEntries()) {
    if (entry.name === "first-contentful-paint") {
      log(`UI visible (first paint) ${(entry.startTime / 1000).toFixed(2)} s after the page was opened`);
    }
  }
}).observe({ type: "paint", buffered: true });
