// Settings form of a figure (under the chart): ranges (from, to, points), lists, numbers and
// poses. It reads and writes values only; the sweep itself is run by api.py.

const parseNumber = (text) => {
  const clean = String(text).trim().replace(",", ".");
  if (!/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(clean)) return null;
  return Number(clean);
};

// "0, 4, 8" -> [0, 4, 8] (null if one item is not a number)
function parseList(text) {
  const items = String(text).split(/[;,\s]+/).filter((s) => s !== "");
  const values = items.map(parseNumber);
  return items.length && values.every((v) => v !== null) ? values : null;
}

// "-60/90, 0/30" -> [[-60, 90], [0, 30]]
function parsePoses(text) {
  const items = String(text).split(/[,;]+/).map((s) => s.trim()).filter((s) => s !== "");
  const poses = items.map((item) => item.split("/").map(parseNumber));
  return items.length && poses.every((p) => p.length === 2 && p.every((v) => v !== null)) ? poses : null;
}

const show = (v) => String(Number(Number(v).toPrecision(6)));

const options = (list, selected, none = false) =>
  (none ? `<option value="" ${selected ? "" : "selected"}>none</option>` : "") +
  list.map((o) => `<option value="${o}" ${o === selected ? "selected" : ""}>${o}</option>`).join("");

// Builds the form for `specs` with `values`; onChange(values) is called with valid values only.
// choices = {params, columns}: what custom figures can sweep and plot (api.custom_options).
export function buildSettings(container, specs, values, onChange, choices = { params: [], columns: [] }) {
  container.innerHTML = "";
  if (!specs) return;
  const current = structuredClone(values);
  for (const [key, spec] of Object.entries(specs)) {
    const group = document.createElement("span");
    group.className = "setting";
    const unit = spec.unit ? ` [${spec.unit}]` : "";
    const value = current[key];
    if (spec.type === "range") {
      group.innerHTML = `<span class="setting-label">${spec.label}${unit}</span>
        <input data-part="start" value="${show(value.start)}" aria-label="${spec.label} from">
        <span class="muted">to</span>
        <input data-part="stop" value="${show(value.stop)}" aria-label="${spec.label} to">
        <span class="muted">,</span>
        <input data-part="num" value="${value.num}" class="short" aria-label="${spec.label} number of points">
        <span class="muted">pts${value.log ? ", log" : ""}</span>`;
    } else if (spec.type === "list") {
      group.innerHTML = `<span class="setting-label">${spec.label}${unit}</span>
        <input data-part="list" value="${value.map(show).join(", ")}" class="wide" aria-label="${spec.label}">`;
    } else if (spec.type === "poses") {
      group.innerHTML = `<span class="setting-label">${spec.label}${unit}</span>
        <input data-part="poses" value="${value.map((p) => p.map(show).join("/")).join(", ")}" class="wide"
               aria-label="${spec.label}" data-tip="q1/q2 pairs in degrees, separated by commas">`;
    } else if (spec.type === "param") {                       // custom: parameter + range
      group.innerHTML = `<span class="setting-label">${spec.label}</span>
        <select data-part="name" aria-label="${spec.label} parameter">${options(choices.params, value.name)}</select>
        <input data-part="start" value="${show(value.start)}" aria-label="${spec.label} from">
        <span class="muted">to</span>
        <input data-part="stop" value="${show(value.stop)}" aria-label="${spec.label} to">
        <span class="muted">,</span>
        <input data-part="num" value="${value.num}" class="short" aria-label="${spec.label} number of points">
        <label class="muted"><input type="checkbox" data-part="log" ${value.log ? "checked" : ""}> log</label>`;
    } else if (spec.type === "group") {                       // custom: optional family
      group.innerHTML = `<span class="setting-label">${spec.label}</span>
        <select data-part="name" aria-label="${spec.label}">${options(choices.params, value.name, true)}</select>
        <input data-part="values" value="${value.values.map(show).join(", ")}" class="wide" aria-label="${spec.label} values">`;
    } else if (spec.type === "columns") {                     // custom: columns to plot
      group.innerHTML = `<span class="setting-label">${spec.label}</span>
        <input data-part="columns" value="${value.join(", ")}" class="wide" list="column-list"
               aria-label="${spec.label}" data-tip="Column names, separated by commas (e.g. f1, f2)">
        <datalist id="column-list">${options(choices.columns, null)}</datalist>`;
    } else if (spec.type === "column") {                      // custom: one column
      group.innerHTML = `<span class="setting-label">${spec.label}</span>
        <select data-part="column" aria-label="${spec.label}">${options(choices.columns, value)}</select>`;
    } else {
      group.innerHTML = `<span class="setting-label">${spec.label}${unit}</span>
        <input data-part="number" value="${show(value)}" class="short" aria-label="${spec.label}">`;
    }
    for (const input of group.querySelectorAll("input, select")) {
      input.addEventListener("change", () => {
        const parsed = input.type === "checkbox" ? input.checked : read(input.dataset.part, input.value);
        input.classList.toggle("invalid", parsed === null);
        if (parsed === null) return;
        if (["range", "param", "group"].includes(spec.type)) {
          current[key] = { ...current[key], [input.dataset.part]: parsed };
        } else {
          current[key] = parsed;
        }
        onChange(structuredClone(current));
      });
    }
    container.appendChild(group);
  }
}

function read(part, text) {
  if (part === "name" || part === "column") return text;
  if (part === "columns") {
    const names = text.split(/[,;\s]+/).filter((n) => n !== "");
    return names.length ? names : null;
  }
  if (part === "list" || part === "values") return parseList(text);
  if (part === "poses") return parsePoses(text);
  const value = parseNumber(text);
  if (part === "num") return value !== null && Number.isInteger(value) && value >= 2 && value <= 400 ? value : null;
  return value;
}
