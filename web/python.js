// Connection to the Python worker: call(fn, args) returns a Promise of {result, seconds}.
// Errors reject with {error: one-line message, details: Python traceback}.

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const pending = new Map();           // request id -> {resolve, reject}
const statusListeners = [];
let nextId = 0;

worker.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === "status") {
    statusListeners.forEach((listener) => listener(msg));
    return;
  }
  const { resolve, reject } = pending.get(msg.id);
  pending.delete(msg.id);
  if (msg.ok) resolve(msg);
  else reject(msg);
};

export function call(fn, args = {}) {
  const id = nextId++;
  worker.postMessage({ id, fn, args });
  return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
}

// listener({step, ...}) is called for every loading step of the worker
export function onStatus(listener) {
  statusListeners.push(listener);
}

// Wraps an async function so that only the latest call runs: while one call is running,
// further calls replace each other and the last one runs when the first has finished.
// Used for live updates (sliders), so that requests never pile up in the worker.
export function latestOnly(fn) {
  let running = false;
  let queued = null;
  return async function run(...args) {
    if (running) {
      queued = args;
      return;
    }
    running = true;
    try {
      await fn(...args);
    } finally {
      running = false;
      if (queued) {
        const next = queued;
        queued = null;
        run(...next);
      }
    }
  };
}

// Calls fn after `ms` without a new call (for typing and dragging)
export function debounce(fn, ms) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}
