// Web worker: loads Pyodide, the n1 package (straight from ../n1/) and api.py, then answers
// requests {id, fn, args} from python.js with {id, ok, result, seconds}
// or {id, ok: false, error, details}. All Python runs here, so the page never freezes.

import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";

// Modules of the n1 package. A static server cannot list a folder, so a new module of n1
// must be added to this list. plots.py is not loaded yet (thesis exports, milestone M3).
const N1_MODULES = ["__init__", "params", "kinematics", "model", "modal", "simulate", "sweeps"];

let handle = null;            // api.handle, set when api.py is imported

function status(step, extra = {}) {
  self.postMessage({ type: "status", step, ...extra });
}

// Fetch a text file relative to this worker ("no-cache": the model is always the current one)
async function fetchText(url) {
  const response = await fetch(new URL(url, import.meta.url), { cache: "no-cache" });
  if (!response.ok) throw new Error(`cannot load ${url} (HTTP ${response.status})`);
  return response.text();
}

async function start() {
  const t0 = performance.now();
  status("Loading Python");
  const pyodide = await loadPyodide();

  status("Loading numpy, scipy");
  // the n1 sources are fetched while the packages load
  const sources = Promise.all([
    ...N1_MODULES.map((m) => fetchText(`../n1/${m}.py`)),
    fetchText("./api.py"),
  ]);
  await pyodide.loadPackage(["numpy", "scipy", "pandas"]);

  status("Loading n1");
  const texts = await sources;
  pyodide.FS.mkdirTree("/home/pyodide/n1");
  N1_MODULES.forEach((m, i) => pyodide.FS.writeFile(`/home/pyodide/n1/${m}.py`, texts[i]));
  pyodide.FS.writeFile("/home/pyodide/api.py", texts[texts.length - 1]);
  // api.py imports n1.params, n1.model, n1.modal; pandas (figures) is imported later by
  // the request "load_figures" sent by the page, so that the arm view is usable first.
  pyodide.runPython("import api");
  handle = pyodide.globals.get("api").handle;
  status("Arm ready", { seconds: (performance.now() - t0) / 1000 });
}

const ready = start().catch((err) => {
  status("Failed", { error: String(err.message || err) });
  throw err;
});

self.onmessage = async (event) => {
  const { id, fn, args } = event.data;
  try {
    await ready;
    const t0 = performance.now();
    const json = handle(JSON.stringify({ fn, args }));
    const seconds = (performance.now() - t0) / 1000;
    self.postMessage({ id, ok: true, result: JSON.parse(json), seconds });
  } catch (err) {
    // Python errors: the last line is the message, the full text is the traceback
    const text = String(err.message || err);
    const lines = text.trim().split("\n");
    self.postMessage({ id, ok: false, error: lines[lines.length - 1], details: text });
  }
};
