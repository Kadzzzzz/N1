// Export menu (top bar): chart (Plotly PNG / SVG), thesis figure (n1.plots, PNG / PDF),
// data (CSV with a header), arm (JSON), session (JSON: arm, pose, figure and settings).

import { call } from "./python.js";
import { currentFigure } from "./figure-panel.js";
import { showError, downloadText } from "./ui.js";

const $ = (id) => document.getElementById(id);

// File names of main.py / verification.py, so that exports match the thesis files
const FILE_NAMES = {
  F1: "F1_frequencies_vs_elbow_angle", F2a: "F2a_mode1_vs_shoulder_inertia", F2b: "F2b_mode1_bounds",
  F3a: "F3a_energy_budget_mode1", F3b: "F3b_dominant_joint_mode1", F4: "F4_mass_stiffness_exchange",
  F5: "F5_workspace_f1", F6a: "F6a_frequencies_vs_stiffness_ratio", F6b: "F6b_f1_over_k1_k2",
  G1: "G1_gravity_effect", V1: "V1_path_A_vs_B_grid", V2: "V2_validity_amplitude",
  V3: "V3_validity_speed", C1: "C1_custom_curve", C2: "C2_custom_map",
};

let hooks = null;          // {saveArm(), sessionData(), applySession(data)}

export function initExports(exportHooks) {
  hooks = exportHooks;
  $("export-button").addEventListener("click", () => toggleMenu());
  for (const item of $("export-menu").querySelectorAll(".menu-item")) {
    item.addEventListener("click", () => {
      toggleMenu(false);
      run(item.dataset.export);
    });
  }
  $("load-session-file").addEventListener("change", loadSession);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleMenu(false); });
  document.addEventListener("click", (e) => {
    if (!$("export-menu").hidden && !e.target.closest("#export-menu, #export-button")) toggleMenu(false);
  });
}

export function enableExports() {
  $("export-button").disabled = false;
}

function toggleMenu(open = $("export-menu").hidden) {
  if (open) {                                   // figure exports need a figure on screen
    const shown = Boolean(currentFigure());
    for (const key of ["chart-png", "chart-svg", "thesis-png", "thesis-pdf", "csv"]) {
      $("export-menu").querySelector(`[data-export="${key}"]`).disabled = !shown;
    }
  }
  $("export-menu").hidden = !open;
  $("export-button").setAttribute("aria-expanded", String(open));
}

async function run(kind) {
  try {
    if (kind === "arm") return hooks.saveArm();
    if (kind === "session-save") return saveSession();
    if (kind === "session-load") return $("load-session-file").click();
    const shown = currentFigure();
    if (!shown) return;
    const name = FILE_NAMES[shown.figure.id] || shown.figure.id;
    if (kind === "chart-png" || kind === "chart-svg") {
      const chart = $("chart");
      await Plotly.downloadImage(chart, { format: kind.slice(6), filename: name,
                                          width: chart.clientWidth, height: chart.clientHeight, scale: 2 });
    } else if (kind === "thesis-png" || kind === "thesis-pdf") {
      const fmt = kind.slice(7);
      $("status").textContent = "Drawing the thesis figure…";
      const { result } = await call("thesis_figure", { figure_id: shown.figure.id, tables: shown.result.tables,
        params: shown.result.meta.arm, settings: shown.settings, fmt });
      downloadBase64(`${name}.${fmt}`, result.base64, result.mime);
      $("status").textContent = "Ready";
    } else if (kind === "csv") {
      const { result } = await call("export_csv", { figure_id: shown.figure.id, question: shown.figure.question,
        table: shown.result.tables.main, meta: shown.result.meta });
      downloadText(`${name}.csv`, result, "text/csv");
    }
  } catch (err) {
    showError(`Export failed: ${err.error || err.message}`, err.details || "");
  }
}

function downloadBase64(filename, base64, mime) {
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function saveSession() {
  const data = { format: "n1-session", version: 1, saved: new Date().toISOString(), ...hooks.sessionData() };
  downloadText("n1-session.json", JSON.stringify(data, null, 2) + "\n");
}

async function loadSession(event) {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (data.format !== "n1-session") throw new Error("not a session file of N1 Arm Explorer");
    await hooks.applySession(data, file.name);
  } catch (err) {
    showError(`${file.name}: ${err.error || err.message}`, err.details || "");
  }
}
