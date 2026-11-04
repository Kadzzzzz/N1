// Shared chart style: colour scales (sampled from matplotlib, as in n1/plots.py), Plotly layout
// and axes (spec section 7.2), hover text of a row. Drawing helpers only: no computation.

// matplotlib colormaps, 9 or 11 stops
const VIRIDIS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c",
                 "#28ae80", "#5ec962", "#addc30", "#fde725"];
const PUOR = ["#7f3b08", "#b25706", "#e08214", "#fcb761", "#fee0b6", "#f6f6f7",
              "#d8daeb", "#b1aad1", "#8073ac", "#532687", "#2d004b"];
const RDBU = ["#67001f", "#b1182b", "#d6604d", "#f3a481", "#fddbc7", "#f6f7f7",
              "#d1e5f0", "#90c4dd", "#4393c3", "#2065ab", "#053061"];

// Plotly colour scale [[0, c0], ..., [1, cn]] from a list of stops
function scale(stops) {
  return stops.map((c, i) => [i / (stops.length - 1), c]);
}
export const COLORSCALES = { viridis: scale(VIRIDIS), PuOr: scale(PUOR), RdBu: scale(RDBU) };

// Categorical colours (spec 7.1) and the colours of n1/plots.py
export const COLORS = {
  accent: "#2E6F9E", strain: "#c8553d", kinetic: "#2e6f9e", arm: "#262626", grey: "#595959",
  band: "#EBEBEB", mode: "#e4572e", text: "#1C1C1A",
};

// Colour of viridis at t in [0, 1] (linear interpolation between the stops)
export function viridis(t) {
  const x = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1);
  const i = Math.min(Math.floor(x), VIRIDIS.length - 2);
  const a = hexToRgb(VIRIDIS[i]);
  const b = hexToRgb(VIRIDIS[i + 1]);
  const mix = a.map((v, k) => Math.round(v + (b[k] - v) * (x - i)));
  return `rgb(${mix.join(",")})`;
}

function hexToRgb(hex) {
  return [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));
}

// Colours of the groups of a family of curves, as plots.lines: viridis from 0.85 (first, light)
// down to 0 (last, dark)
export function familyColors(n) {
  return Array.from({ length: n }, (_, g) => viridis(0.85 - 0.85 * (n > 1 ? g / (n - 1) : 0)));
}

// Table {columns, rows} -> list of row objects {column: value}
export function rowsOf(table) {
  return table.rows.map((r) => Object.fromEntries(table.columns.map((c, i) => [c, r[i]])));
}

export function baseLayout() {
  return {
    font: { family: "Inter, system-ui, sans-serif", size: 12, color: COLORS.text },
    paper_bgcolor: "#FFFFFF",
    plot_bgcolor: "#FFFFFF",
    margin: { l: 64, r: 24, t: 28, b: 52 },
    // hover label: dark text on white (Plotly would otherwise use the trace colour)
    hoverlabel: { bgcolor: "#FFFFFF", bordercolor: "#C9C9C4", align: "left",
                  font: { family: "Inter, system-ui, sans-serif", size: 12, color: COLORS.text } },
    legend: { x: 1.02, y: 1, xanchor: "left", tracegroupgap: 0 },
    hovermode: "closest",
  };
}

export function axis(title, extra = {}) {
  return { title: { text: title }, gridcolor: "#EEEEEA", zeroline: false, linecolor: "#8C8C86",
           ticks: "outside", tickcolor: "#8C8C86", automargin: true, ...extra };
}

export function colorbar(title, extra = {}) {
  return { title: { text: title, side: "right" }, thickness: 12, outlinewidth: 0, ...extra };
}

// Number for display: 4 significant digits, plain notation for usual magnitudes
export function fmt(value, digits = 4) {
  if (value === null || value === undefined) return "–";
  if (typeof value !== "number") return String(value);
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs >= 1e-3 && abs < 1e6) return String(Number(value.toPrecision(digits)));
  return value.toExponential(digits - 1);
}

// Configuration columns shown in the hover text when they vary in the table
const CONFIG = [["q1_deg", "q1", "°"], ["q2_deg", "q2", "°"], ["m_P", "payload", " kg"],
                ["k1", "k1", " N m/rad"], ["k2", "k2", " N m/rad"],
                ["mass_factor", "mass factor", ""], ["stiffness_factor", "stiffness factor", ""]];

// Columns of the configuration that vary in the table (computed once per table)
export function varyingColumns(rows) {
  return CONFIG.filter(([c]) => rows.length && c in rows[0] &&
                                new Set(rows.map((r) => r[c])).size > 1);
}

// Hover text of a row: varying configuration, then f1, f2 and the shoulder share e11
export function hoverText(row, varying, extra = "") {
  const config = varying.map(([c, name, unit]) => `${name} = ${fmt(row[c])}${unit}`).join("<br>");
  const out = row.stable === false ? "no stable equilibrium" :
    `f1 = ${fmt(row.f1)} Hz, f2 = ${fmt(row.f2)} Hz<br>shoulder share e11 = ${fmt(row.e11, 2)}`;
  return `${config}${config ? "<br>" : ""}${extra}${out}`;
}
