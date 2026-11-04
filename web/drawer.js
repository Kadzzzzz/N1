// Right drawer: explanation of the figure on screen (from content/figures.md) and the Point
// card (hovered or pinned row of the figure table).
//
// figures.md: one "# <figure id>" heading per figure, then "## <section>" headings; each
// section becomes a collapsible block (the first two open).

import { marked } from "https://cdn.jsdelivr.net/npm/marked@18.1.3/lib/marked.esm.js";
import { fmt } from "./plot-style.js";

let sections = null;              // figure id -> [{title, html}]

async function loadTexts() {
  if (sections) return sections;
  sections = {};
  try {
    const response = await fetch(new URL("./content/figures.md", import.meta.url), { cache: "no-cache" });
    const text = await response.text();
    // a figure heading is a line with only "# <id>" (code comments like "# F1 - ..." are not)
    const parts = text.split(/^# ([A-Za-z0-9]+)[ \t]*$/m);
    for (let i = 1; i < parts.length; i += 2) {
      sections[parts[i]] = parts[i + 1].split(/^## (.+)$/m).slice(1).reduce((list, part, k, all) => {
        if (k % 2 === 0) list.push({ title: part.trim(), html: marked.parse(all[k + 1] || "") });
        return list;
      }, []);
    }
  } catch (err) {
    sections = {};
  }
  return sections;
}

// Explanation of `figure` in `container`
export async function showExplanation(container, figure) {
  const texts = (await loadTexts())[figure.id];
  const head = `<div class="drawer-figure">${figure.id}</div><h3 class="drawer-question">${figure.question}</h3>`;
  if (!texts || !texts.length) {
    container.innerHTML = `${head}<p class="muted">No explanation for this figure yet.</p>`;
    return;
  }
  container.innerHTML = head + texts.map((s, i) =>
    `<details class="explain" ${i < 2 ? "open" : ""}><summary>${s.title}</summary>${s.html}</details>`).join("");
}

// Order of the columns in the Point card: configuration, then the main results
const CONFIG = ["q1_deg", "q2_deg", "m_P", "k1", "k2", "mass_factor", "stiffness_factor"];
const RESULTS = ["f1", "f2", "e11", "e21", "f_sh", "f_el", "M11", "M22", "C_max", "f1_gravity_ratio"];

// Point card. row = object {column: value} or null; pinned = true for a pinned point.
export function showPoint(container, row, { pinned, onUse, onRelease } = {}) {
  if (!row) {
    container.innerHTML = `<div class="section-title">Point</div>
      <p class="muted">Hover a point of the figure to read it; click it to pin it and see its
      arm and mode in the arm view.</p>`;
    return;
  }
  const line = (c) => `<dt>${c}</dt><dd>${fmt(row[c])}</dd>`;
  const present = (list) => list.filter((c) => c in row);
  const others = Object.keys(row).filter((c) => !CONFIG.includes(c) && !RESULTS.includes(c));
  container.innerHTML = `
    <div class="point-head"><span class="section-title">${pinned ? "Pinned point" : "Hovered point"}</span>
      ${pinned ? `<button class="btn small-btn" id="use-arm">Use this arm</button>
                  <button class="btn ghost small-btn" id="release-pin" aria-label="Release the pinned point">✕</button>` : ""}
    </div>
    <dl class="point-list">${present(CONFIG).map(line).join("")}</dl>
    <dl class="point-list">${present(RESULTS).map(line).join("")}</dl>
    <details class="explain"><summary>All ${Object.keys(row).length} columns</summary>
      <dl class="point-list">${others.map(line).join("")}</dl></details>`;
  if (pinned) {
    container.querySelector("#use-arm").addEventListener("click", onUse);
    container.querySelector("#release-pin").addEventListener("click", onRelease);
  }
}
