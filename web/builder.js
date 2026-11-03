// Arm builder (left column): one numeric field per ArmParams field, grouped in collapsible
// sections, with an optional slider (logarithmic for the stiffnesses).
// It only reads and writes values; validation messages come from ArmParams (api.check_arm).

const OPEN_GROUPS = ["Joints", "Payload"];       // sections open at start
const SLIDER_STEPS = 1000;

const fields = new Map();      // field name -> {spec, input, slider, row, message}
let onChange = () => {};

// Builds the form in `container` from api.field_specs(). change(name, commit) is called on every
// edit: commit = false while a slider moves, true when it is released or a value is typed.
export function buildForm(container, specs, change) {
  onChange = change;
  container.innerHTML = "";
  const groups = [...new Set(specs.map((s) => s.group))];
  for (const group of groups) {
    const section = document.createElement("details");
    section.className = "group";
    section.open = OPEN_GROUPS.includes(group);
    section.innerHTML = `<summary>${group}</summary>`;
    for (const spec of specs.filter((s) => s.group === group)) {
      section.appendChild(fieldRow(spec));
    }
    container.appendChild(section);
  }
}

function fieldRow(spec) {
  const row = document.createElement("div");
  row.className = "field";
  const id = `field-${spec.name}`;
  row.innerHTML = `
    <label for="${id}" data-tip="${spec.help}">${spec.label}</label>
    <div class="numeric">
      <input id="${id}" type="text" inputmode="decimal" spellcheck="false" autocomplete="off">
      <span class="unit">${spec.unit}</span>
    </div>
    <input type="range" min="0" max="${SLIDER_STEPS}" step="1" aria-label="${spec.label}" tabindex="-1">
    <div class="field-message" role="alert"></div>`;
  const input = row.querySelector(`#${id}`);
  const slider = row.querySelector("input[type=range]");
  const message = row.querySelector(".field-message");
  fields.set(spec.name, { spec, input, slider, row, message });

  input.addEventListener("input", () => {
    const value = parseNumber(input.value);
    if (value === null) {
      setMessage(spec.name, "Enter a number (for example 1e4)");
      return;
    }
    setMessage(spec.name, "");
    slider.value = toSlider(spec, value);
    onChange(spec.name, true);
  });
  slider.addEventListener("input", () => {
    input.value = String(fromSlider(spec, Number(slider.value)));
    setMessage(spec.name, "");
    onChange(spec.name, false);
  });
  slider.addEventListener("change", () => onChange(spec.name, true));     // released
  return row;
}

// "1e4", "10000", "1,5" -> number; anything else -> null
function parseNumber(text) {
  const clean = text.trim().replace(",", ".");
  if (clean === "" || !/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(clean)) return null;
  return Number(clean);
}

// Slider position <-> value (linear, or logarithmic between min and max)
function toSlider(spec, value) {
  const t = spec.log
    ? Math.log(value / spec.min) / Math.log(spec.max / spec.min)
    : (value - spec.min) / (spec.max - spec.min);
  return Math.round(Math.min(Math.max(t, 0), 1) * SLIDER_STEPS);
}

function fromSlider(spec, position) {
  const t = position / SLIDER_STEPS;
  const value = spec.log ? spec.min * (spec.max / spec.min) ** t : spec.min + t * (spec.max - spec.min);
  return Number(value.toPrecision(spec.log ? 3 : 4));
}

// Short display of a value: 10000 -> "10000", 0.0371234 -> "0.0371234", 1.5e-7 -> "1.5e-7"
export function format(value) {
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs >= 1e-3 && abs < 1e7) return String(Number(value.toPrecision(6)));
  return value.toExponential(3).replace(/\.?0+e/, "e").replace("e+", "e");
}

// Current values of the form, or null for a field that is not a number
export function readValues() {
  const values = {};
  for (const [name, { input }] of fields) values[name] = parseNumber(input.value);
  return values;
}

export function writeValues(params) {
  for (const [name, { spec, input, slider }] of fields) {
    if (params[name] === undefined) continue;
    input.value = String(params[name]);        // exact value (no rounding)
    slider.value = toSlider(spec, params[name]);
    setMessage(name, "");
  }
}

// Messages from ArmParams, per field ({} clears every message)
export function showErrors(errors) {
  for (const name of fields.keys()) setMessage(name, errors[name] || "");
}

function setMessage(name, text) {
  const { row, message } = fields.get(name);
  message.textContent = text;
  row.classList.toggle("invalid", text !== "");
  if (text) row.closest("details").open = true;
}

// Fields whose value differs from `reference` get a marker
export function markChanged(reference) {
  for (const [name, { row, input }] of fields) {
    const value = parseNumber(input.value);
    row.classList.toggle("changed", value !== null && reference[name] !== undefined &&
      Math.abs(value - reference[name]) > 1e-12 * Math.max(1, Math.abs(reference[name])));
  }
}
