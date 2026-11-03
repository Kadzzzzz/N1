// Web worker: loads Pyodide, the n1 package (straight from ../n1/) and api.py, then answers
// requests {id, fn, args} from main.js with {id, ok, result} or {id, ok: false, error, details}.
// All Python runs here, so the page never freezes.

import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs";

// Modules of the n1 package. A static server cannot list a folder, so a new module of n1
// must be added to this list.
const N1_MODULES = ["__init__", "params", "kinematics", "model", "modal", "simulate", "sweeps"];

let pyodide = null;

function status(step, extra = {}) {
  self.postMessage({ type: "status", step, ...extra });
}

// Fetch a text file relative to this worker (cache: "no-cache" so the model is always current).
async function fetchText(url) {
  const response = await fetch(new URL(url, import.meta.url), { cache: "no-cache" });
  if (!response.ok) throw new Error(`cannot load ${url} (${response.status})`);
  return response.text();
}

async function start() {
  const t0 = performance.now();
  status("Loading Python");
  pyodide = await loadPyodide();
  const tPython = performance.now();

  status("Loading numpy, scipy, pandas");
  await pyodide.loadPackage(["numpy", "scipy", "pandas"]);
  const tPackages = performance.now();

  status("Loading n1");
  pyodide.FS.mkdirTree("/home/pyodide/n1");
  const sources = await Promise.all(N1_MODULES.map((m) => fetchText(`../n1/${m}.py`)));
  N1_MODULES.forEach((m, i) => pyodide.FS.writeFile(`/home/pyodide/n1/${m}.py`, sources[i]));
  pyodide.FS.writeFile("/home/pyodide/api.py", await fetchText("./api.py"));
  pyodide.runPython("import api");            // also imports n1 (cwd is /home/pyodide)
  const tReady = performance.now();

  status("Ready", {
    timings: {
      python: (tPython - t0) / 1000,
      packages: (tPackages - tPython) / 1000,
      n1: (tReady - tPackages) / 1000,
      total: (tReady - t0) / 1000,
    },
    versions: pyodide.runPython(
      "import sys, numpy, scipy, pandas; " +
      "f'Python {sys.version.split()[0]}, numpy {numpy.__version__}, " +
      "scipy {scipy.__version__}, pandas {pandas.__version__}'"),
  });
}

const ready = start().catch((err) => status("Failed", { error: String(err) }));

self.onmessage = async (event) => {
  const { id, fn, args } = event.data;
  await ready;
  try {
    const handle = pyodide.globals.get("api").handle;
    const t0 = performance.now();
    const json = handle(JSON.stringify({ fn, args }));
    const seconds = (performance.now() - t0) / 1000;
    self.postMessage({ id, ok: true, result: JSON.parse(json), seconds });
  } catch (err) {
    // Python errors arrive as PythonError: first line = message, full text = traceback
    const text = String(err.message || err);
    const lines = text.trim().split("\n");
    self.postMessage({ id, ok: false, error: lines[lines.length - 1], details: text });
  }
};
