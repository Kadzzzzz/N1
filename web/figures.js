// Figure library: id, group, question, one-line answer hint, settings with the defaults of
// main.py, chart builder. The sweeps themselves are run by api.py (one function per figure).
//
// Settings: a range is {start, stop, num, log}, a list is [values], a number is a value,
// poses are [[q1, q2], ...] in degrees. F2a and F2b use the data (and settings) of F1.

import { buildF1, buildF2a, buildF2b, buildF3a, buildF3b, buildF4, buildF5, buildG1,
         buildF6a, buildF6b } from "./charts.js";

export { viridis } from "./plot-style.js";

export const GROUPS = ["Configuration", "Mass & stiffness", "Gravity"];

// Settings description: key -> {label, unit, type}
const Q2_RANGE = { label: "elbow angle q2", unit: "deg", type: "range" };
const PAYLOADS = { label: "payloads m_P", unit: "kg", type: "list" };

export const FIGURES = {
  F1: {
    id: "F1", group: "Configuration", path: "B", plot: "lines",
    question: "How do f1 and f2 change with the elbow angle and the payload?",
    hint: "f1 is lowest with the arm stretched; folding the elbow raises it.",
    settings: { q2: Q2_RANGE, m_P: PAYLOADS },
    defaults: { q2: { start: -150, stop: 150, num: 61 }, m_P: [0, 4, 8, 12, 16] },
    note: "q1 = 0°",
    build: buildF1,
  },
  F2a: {
    id: "F2a", group: "Configuration", path: "B", plot: "inertia_collapse", dataOf: "F1",
    question: "Why do pose and payload change f1?",
    hint: "Through the inertia seen by the shoulder: the points follow √(k1/M11)/2π.",
    build: buildF2a,
  },
  F2b: {
    id: "F2b", group: "Configuration", path: "B", plot: "first_mode_bounds", dataOf: "F1",
    question: "Where does f1 sit between its classical bounds?",
    hint: "Between Dunkerley (lower) and Rayleigh (upper); widest band at equal one-joint frequencies.",
    build: buildF2b,
  },
  F5: {
    id: "F5", group: "Configuration", path: "B", plot: "workspace",
    question: "Where is the arm most compliant, and which way does it vibrate?",
    hint: "f1 depends on the distance TCP–base; the TCP vibrates along its most compliant direction.",
    settings: { q1: { label: "shoulder angle q1", unit: "deg", type: "range" },
                q2: Q2_RANGE, arms: { label: "arms drawn (q1, q2)", unit: "deg", type: "poses" } },
    defaults: { q1: { start: -90, stop: 90, num: 37 }, q2: { start: 0, stop: 150, num: 31 },
                arms: [[-60, 90], [0, 30], [40, 100], [70, 145]] },
    note: "one elbow branch (q2 ≥ 0)",
    build: buildF5,
  },
  F3a: {
    id: "F3a", group: "Mass & stiffness", path: "B", plot: "energy_budget",
    question: "Where is mode 1 deformed, and what moves?",
    hint: "Right: joints that deform (stiffen them); left: bodies that move (lighten them).",
    settings: { q2: { label: "elbow angles q2", unit: "deg", type: "list" } },
    defaults: { q2: [0, 90, 150] },
    note: "q1 = 0°",
    build: buildF3a,
  },
  F3b: {
    id: "F3b", group: "Mass & stiffness", path: "B", plot: "colormap",
    question: "Which joint governs mode 1?",
    hint: "Purple: the shoulder; orange: the elbow; black line: equal shares (e11 = 0.5).",
    settings: { q2: Q2_RANGE, m_P: { label: "payload m_P", unit: "kg", type: "range" } },
    defaults: { q2: { start: -150, stop: 150, num: 61 }, m_P: { start: 0, stop: 16, num: 17 } },
    note: "q1 = 0°",
    build: buildF3b,
  },
  F4: {
    id: "F4", group: "Mass & stiffness", path: "B", plot: "iso_frequency",
    question: "How much joint stiffness does a lighter link structure pay for?",
    hint: "Bold line: same f1 as the nominal arm; the box reads the stiffness kept for lighter links.",
    settings: { mass_factor: { label: "link mass factor", unit: "", type: "range" },
                stiffness_factor: { label: "joint stiffness factor", unit: "", type: "range" },
                m_P: PAYLOADS, mark_x: { label: "read at mass factor", unit: "", type: "number" } },
    defaults: { mass_factor: { start: 0.5, stop: 1.2, num: 15 },
                stiffness_factor: { start: 0.8, stop: 1.2, num: 41 }, m_P: [0, 16], mark_x: 0.8 },
    note: "pose q = (0°, 90°); the grid must contain the nominal arm (1, 1)",
    build: buildF4,
  },
  F6a: {
    id: "F6a", group: "Mass & stiffness", path: "B", plot: "stiffness_curves",
    question: "How do k1 and k2 shape f1 and f2?",
    hint: "f1 follows the softer joint; stiffening the other one stops paying.",
    settings: { ratio: { label: "stiffness ratio k2 / k1", unit: "", type: "range" }, m_P: PAYLOADS },
    defaults: { ratio: { start: 0.05, stop: 100, num: 61, log: true }, m_P: [0, 8, 16] },
    note: "k1 of the arm, pose q = (0°, 90°)",
    build: buildF6a,
  },
  F6b: {
    id: "F6b", group: "Mass & stiffness", path: "B", plot: "stiffness_map",
    question: "Which joint limits f1 over the (k1, k2) plane?",
    hint: "Iso-f1 lines are L-shaped: vertical where the shoulder limits, horizontal where the elbow does.",
    settings: { k: { label: "k1 and k2", unit: "N m/rad", type: "range" },
                box: { label: "cobot stiffness range", unit: "N m/rad", type: "list" } },
    defaults: { k: { start: 1e3, stop: 1e6, num: 31, log: true }, box: [6e3, 1e5] },
    note: "pose q = (0°, 90°)",
    build: buildF6b,
  },
  G1: {
    id: "G1", group: "Gravity", path: "B", plot: "colormap",
    question: "When does gravity change the frequencies?",
    hint: "Blue: gravity raises f1 (arm down); red: it lowers f1 (arm up); crosses: buckling.",
    settings: { q1: { label: "shoulder angle q1", unit: "deg", type: "range" },
                q2: { label: "elbow angle q2", unit: "deg", type: "number" },
                stiffness_factor: { label: "stiffness factor (k1 and k2)", unit: "", type: "range" } },
    defaults: { q1: { start: -90, stop: 90, num: 37 }, q2: 0,
                stiffness_factor: { start: 0.01, stop: 10, num: 31, log: true } },
    note: "two sweeps, with and without gravity",
    build: buildG1,
  },
};

// Figure whose settings (and data) a figure uses: F2a and F2b -> F1
export function settingsOwner(id) {
  return FIGURES[id].dataOf || id;
}
