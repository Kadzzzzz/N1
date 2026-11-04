// Chart builders: one per figure, same encodings as the matching function of n1/plots.py.
// build(result, ctx) -> {traces, layout}. result = api.run_figure (tables + extras),
// ctx = {pinned: row index of the pinned point in the main table, or null}.
// Every point trace carries customdata = row index in the main table, so that main.js can
// link hover / click to the arm view. Builders only draw: every number comes from api.py.

import { COLORSCALES, COLORS, baseLayout, axis, colorbar, rowsOf, familyColors, fmt,
         varyingColumns, hoverText } from "./plot-style.js";

// ---------------------------------------------------------------------------
// Shared pieces
// ---------------------------------------------------------------------------

function prepare(result) {
  const rows = rowsOf(result.tables.main);
  return { rows, varying: varyingColumns(rows) };
}

// Points for hover and click: one marker per row (transparent on maps, visible on scatters),
// plus a ring on the pinned point when it is one of them.
function points(x, y, indices, data, ctx, marker = {}, axes = {}) {
  const { rows, varying } = data;
  const traces = [{
    type: "scatter", mode: "markers", x, y, customdata: indices, showlegend: false,
    text: indices.map((i) => hoverText(rows[i], varying)), hovertemplate: "%{text}<extra></extra>",
    marker: { size: 8, color: "rgba(0,0,0,0)", ...marker }, ...axes,
  }];
  const k = indices.indexOf(ctx.pinned);
  if (k >= 0) {
    traces.push({ type: "scatter", mode: "markers", x: [x[k]], y: [y[k]], showlegend: false,
                  hoverinfo: "skip", marker: { size: 14, color: "rgba(0,0,0,0)",
                  line: { color: COLORS.accent, width: 2.5 } }, ...axes });
  }
  return traces;
}

const range = (n) => Array.from({ length: n }, (_, i) => i);

// Filled contour of a regular grid {x, y, z}, discrete levels as plots.colormap
function filled(grid, colorscale, start, end, size, bar, axes = {}, showscale = true) {
  return { type: "contour", x: grid.x, y: grid.y, z: grid.z, colorscale, zmin: start, zmax: end,
           autocontour: false, contours: { start, end, size, coloring: "fill", showlines: false },
           line: { width: 0 }, colorbar: bar, showscale, showlegend: false, hoverinfo: "skip",
           connectgaps: false, ...axes };
}

// One contour line at `level` (black by default), optionally labelled
function isoline(grid, level, line, labels = true, axes = {}, labelformat = ".3~g") {
  return { type: "contour", x: grid.x, y: grid.y, z: grid.z, autocontour: false, showscale: false,
           contours: { start: level, end: level, size: 1, coloring: "none", showlabels: labels,
                       labelformat, labelfont: { size: 10, color: line.color || "#000" } },
           line: { color: "#000", width: 1.2, ...line }, hoverinfo: "skip", connectgaps: false,
           showlegend: false, ...axes };
}

// Legend entry only (a line or marker style without data)
function legendEntry(name, style) {
  return { type: "scatter", x: [null], y: [null], name, hoverinfo: "skip", ...style };
}

// Panels side by side (one per value of a column): x axis domains with a gap
function panelAxes(n, k, gap = 0.08) {
  const width = (1 - gap * (n - 1)) / n;
  return [k * (width + gap), k * (width + gap) + width];
}

function panelTitle(text, k, n, gap = 0.08) {
  const [a, b] = panelAxes(n, k, gap);
  return { text, x: (a + b) / 2, y: 1.02, xref: "paper", yref: "paper", xanchor: "center",
           yanchor: "bottom", showarrow: false, font: { size: 12 } };
}

// ---------------------------------------------------------------------------
// F1: plots.lines(df, "q2_deg", ["f1", "f2"], by="m_P")
// ---------------------------------------------------------------------------

export function buildF1(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const payloads = [...new Set(rows.map((r) => r.m_P))].sort((a, b) => a - b);
  const colors = familyColors(payloads.length);
  const traces = [];
  payloads.forEach((mP, g) => {
    const idx = range(rows.length).filter((i) => rows[i].m_P === mP)
      .sort((a, b) => rows[a].q2_deg - rows[b].q2_deg);
    for (const [mode, dash] of [["f1", "solid"], ["f2", "dash"]]) {
      traces.push({
        type: "scatter", mode: "lines", x: idx.map((i) => rows[i].q2_deg), y: idx.map((i) => rows[i][mode]),
        line: { color: colors[g], dash, width: 2 }, name: `payload m_P = ${fmt(mP)} kg`,
        legendgroup: `m${mP}`, showlegend: mode === "f1", customdata: idx,
        text: idx.map((i) => hoverText(rows[i], data.varying)), hovertemplate: "%{text}<extra></extra>",
      });
    }
  });
  traces.push(legendEntry("f1", { mode: "lines", line: { color: COLORS.grey, width: 2 } }));
  traces.push(legendEntry("f2", { mode: "lines", line: { color: COLORS.grey, width: 2, dash: "dash" } }));
  const all = range(rows.length);
  traces.push(...points(all.map((i) => rows[i].q2_deg), all.map((i) => rows[i].f1), all, data, ctx)
    .slice(1));                                     // ring of the pinned point only
  return { traces, layout: { ...baseLayout(), xaxis: axis("elbow angle q2 [deg]"),
                             yaxis: axis("natural frequency [Hz]") } };
}

// ---------------------------------------------------------------------------
// F2a: plots.inertia_collapse(df, mode=1, joint=1)
// ---------------------------------------------------------------------------

export function buildF2a(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const traces = result.extras.laws.map((law) => ({
    type: "scatter", mode: "lines", x: law.J, y: law.f, hoverinfo: "skip",
    line: { color: COLORS.grey, dash: "dash", width: 1.5 },
    name: `√(k1/M11) / 2π, k1 = ${fmt(law.k)}`,
  }));
  const all = range(rows.length);
  traces.push(...points(all.map((i) => rows[i].M11), all.map((i) => rows[i].f1), all, data, ctx, {
    size: 7, color: all.map((i) => rows[i].e11), colorscale: COLORSCALES.viridis, cmin: 0, cmax: 1,
    line: { color: "#FFFFFF", width: 0.5 }, showscale: true,
    colorbar: colorbar("shoulder share of the strain energy of mode 1 [-]"),
  }));
  return { traces, layout: {
    ...baseLayout(), legend: { x: 0.98, y: 0.98, xanchor: "right", bgcolor: "rgba(255,255,255,0.8)" },
    xaxis: axis("inertia seen by the shoulder M11 [kg m²]", { type: "log" }),
    yaxis: axis("f1 [Hz]", { type: "log" }) } };
}

// ---------------------------------------------------------------------------
// F2b: plots.first_mode_bounds(df)
// ---------------------------------------------------------------------------

export function buildF2b(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const ex = result.extras;
  const ones = ex.x_line.map(() => 1);
  const traces = [
    { type: "scatter", mode: "lines", x: ex.x_line, y: ex.lower, line: { color: COLORS.grey, dash: "dot", width: 1.5 },
      name: "Dunkerley (lower)", hoverinfo: "skip" },
    { type: "scatter", mode: "lines", x: ex.x_line, y: ones, line: { color: COLORS.grey, dash: "dash", width: 1.5 },
      fill: "tonexty", fillcolor: COLORS.band, name: "Rayleigh (upper), admissible band", hoverinfo: "skip" },
  ];
  const all = range(rows.length);
  traces.push(...points(ex.x, ex.y, all, data, ctx, {
    size: 7, color: all.map((i) => rows[i].e11), colorscale: COLORSCALES.viridis, cmin: 0, cmax: 1,
    line: { color: "#FFFFFF", width: 0.5 }, showscale: true,
    colorbar: colorbar("shoulder share of the strain energy of mode 1 [-]"),
  }));
  return { traces, layout: {
    ...baseLayout(), legend: { x: 0.02, y: 0.02, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.8)" },
    xaxis: axis("f_el / f_sh (elbow-only over shoulder-only frequency) [-]", { type: "log" }),
    yaxis: axis("f1 / min(f_sh, f_el) [-]", { range: [0.68, 1.03] }),
    shapes: [{ type: "line", x0: 1, x1: 1, yref: "paper", y0: 0, y1: 1, line: { color: "#999999", width: 0.8 } }],
    annotations: [{ x: Math.log10(1.03), y: 0.715, text: "equal one-joint<br>frequencies", showarrow: false,
                    xanchor: "left", yanchor: "bottom", align: "left", font: { size: 10, color: COLORS.grey } }],
  } };
}

// ---------------------------------------------------------------------------
// F3a: plots.energy_budget(df, mode=1, label_column="q2_deg")
// ---------------------------------------------------------------------------

const BODIES = [["link1", "link 1"], ["elbow", "elbow actuator"], ["link2", "link 2"],
                ["wrist", "wrist actuators"], ["payload", "payload"]];

export function buildF3a(result, ctx) {
  const { rows } = prepare(result);
  const strain = [["e11", "shoulder joint"], ["e21", "elbow joint"]];
  const kinetic = BODIES.map(([b, name]) => [`kin_${b}_1`, name])
    .filter(([c]) => rows.some((r) => Math.abs(r[c] || 0) > 1e-6));      // absent bodies not drawn
  const items = [...strain, ...kinetic];
  const labels = items.map(([, name]) => name);
  const n = rows.length;
  const traces = [];
  const layout = { ...baseLayout(), showlegend: true, bargap: 0.4, annotations: [],
                   legend: { orientation: "h", x: 0.5, xanchor: "center", y: -0.2 },
                   margin: { l: 110, r: 24, t: 48, b: 70 } };
  rows.forEach((row, k) => {
    const suffix = k === 0 ? "" : String(k + 1);
    const values = [...strain.map(([c]) => row[c]), ...kinetic.map(([c]) => -row[c])];
    for (const [part, color, name] of [[strain, COLORS.strain, "strain energy (joints)"],
                                        [kinetic, COLORS.kinetic, "kinetic energy (bodies)"]]) {
      const sel = items.map((item, i) => [item, i]).filter(([item]) => part.includes(item));
      traces.push({
        type: "bar", orientation: "h", y: sel.map(([, i]) => labels[i]), x: sel.map(([, i]) => values[i]),
        marker: { color }, name, legendgroup: name, showlegend: k === 0,
        text: sel.map(([, i]) => (Math.abs(values[i]) >= 0.05 ? `${Math.round(100 * Math.abs(values[i]))}%` : "")),
        textposition: "outside", textfont: { size: 10 }, cliponaxis: false,
        customdata: sel.map(() => k), hovertemplate: "%{y}: %{text}<extra></extra>",
        xaxis: `x${suffix}`, yaxis: `y${suffix}`,
      });
    }
    const pinned = ctx.pinned === k;
    layout[`xaxis${suffix}`] = axis("kinetic  |  strain", {
      domain: panelAxes(n, k), range: [-1.25, 1.25], tickvals: [-1, -0.5, 0, 0.5, 1],
      ticktext: ["100%", "50%", "0", "50%", "100%"], zeroline: true, zerolinecolor: "#4D4D4D",
      linecolor: pinned ? COLORS.accent : "#8C8C86", linewidth: pinned ? 2 : 1 });
    layout[`yaxis${suffix}`] = axis("", { anchor: `x${suffix}`, categoryorder: "array",
      categoryarray: [...labels].reverse(), showticklabels: k === 0, showgrid: false });
    layout.annotations.push(panelTitle(`elbow angle q2 = ${fmt(row.q2_deg)} deg<br>f1 = ${row.f1.toFixed(2)} Hz`
      + (pinned ? " · pinned" : ""), k, n));
  });
  return { traces, layout };
}

// ---------------------------------------------------------------------------
// F3b: plots.colormap(df, "q2_deg", "m_P", "e11", contours=[0.5], cmap="PuOr", vmin=0, vmax=1)
// ---------------------------------------------------------------------------

export function buildF3b(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const grid = result.extras.grid;
  const all = range(rows.length);
  const traces = [
    filled(grid, COLORSCALES.PuOr, 0, 1, 0.05, colorbar("shoulder share of the strain energy of mode 1 [-]")),
    isoline(grid, 0.5, { width: 1.5 }),
    ...points(all.map((i) => rows[i].q2_deg), all.map((i) => rows[i].m_P), all, data, ctx),
  ];
  return { traces, layout: { ...baseLayout(), xaxis: axis("elbow angle q2 [deg]", { showgrid: false }),
                             yaxis: axis("payload m_P [kg]", { showgrid: false }) } };
}

// ---------------------------------------------------------------------------
// F4: plots.iso_frequency(df, by="m_P", mark_x=0.8)
// ---------------------------------------------------------------------------

export function buildF4(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const panels = result.extras.panels;
  const n = panels.length;
  const traces = [];
  const layout = { ...baseLayout(), annotations: [], shapes: [], margin: { l: 64, r: 24, t: 36, b: 52 } };
  panels.forEach((panel, k) => {
    const suffix = k === 0 ? "" : String(k + 1);
    const axes = { xaxis: `x${suffix}`, yaxis: `y${suffix}` };
    traces.push(filled(panel.grid, COLORSCALES.RdBu, 0.8, 1.2, 0.025,
                       colorbar("f1 / f1 nominal [-]"), axes, k === 0));
    // thin labelled lines -10 %, -5 %, +5 %, +10 %, bold line: same f1 as the nominal arm
    for (const level of [-0.1, -0.05, 0.05, 0.1]) {
      traces.push(isoline(panel.change, level, { color: "#404040", width: 0.8 }, true, axes, "+.0%"));
    }
    traces.push(isoline(panel.grid, 1.0, { width: 2.5 }, false, axes));
    traces.push({ type: "scatter", mode: "markers+text", x: [1], y: [1], text: ["nominal"],
                  textposition: "top right", marker: { color: "#000", size: 8 }, showlegend: false,
                  hoverinfo: "skip", ...axes });
    if (panel.reading !== null) {
      const bottom = panel.grid.y[0];
      traces.push({ type: "scatter", mode: "lines", x: [panel.mark_x, panel.mark_x], y: [bottom, panel.reading],
                    line: { color: "#000", dash: "dot", width: 1 }, showlegend: false, hoverinfo: "skip", ...axes });
      traces.push({ type: "scatter", mode: "markers", x: [panel.mark_x], y: [panel.reading],
                    marker: { symbol: "square", color: "#000", size: 8 }, showlegend: false, hoverinfo: "skip", ...axes });
      layout.annotations.push({ x: panel.mark_x, y: panel.reading, xref: `x${suffix}`, yref: `y${suffix}`,
        text: `links ×${fmt(panel.mark_x)} → joints ×${panel.reading.toFixed(2)}`, showarrow: false,
        xanchor: "left", yanchor: "top", xshift: 8, yshift: -6, bgcolor: "#FFFFFF", font: { size: 11 } });
    }
    const idx = range(rows.length).filter((i) => rows[i].m_P === panel.m_P);
    traces.push(...points(idx.map((i) => rows[i].mass_factor), idx.map((i) => rows[i].stiffness_factor),
                          idx, data, ctx, {}, axes));
    layout[`xaxis${suffix}`] = axis("link mass factor [-]", { domain: panelAxes(n, k), showgrid: false });
    layout[`yaxis${suffix}`] = axis(k === 0 ? "joint stiffness factor [-]" : "", {
      anchor: `x${suffix}`, showgrid: false, matches: k === 0 ? undefined : "y" });
    layout.annotations.push(panelTitle(panel.title, k, n));
  });
  return { traces, layout };
}

// ---------------------------------------------------------------------------
// F5: plots.workspace(grid, f="f1", arms=arms)
// ---------------------------------------------------------------------------

export function buildF5(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const { grid, shapes } = result.extras;
  const hidden = { showgrid: false, showticklabels: "none", showline: false, startline: false,
                   endline: false, minorgridcount: 0, title: { text: "" } };
  const traces = [
    { type: "carpet", carpet: "ws", a: grid.a, b: grid.b, x: grid.x, y: grid.y, aaxis: hidden, baxis: hidden,
      hoverinfo: "skip" },
    { type: "contourcarpet", carpet: "ws", a: grid.a, b: grid.b, z: grid.z, colorscale: COLORSCALES.viridis,
      ncontours: 21, contours: { coloring: "fill", showlines: false }, line: { width: 0 },
      colorbar: colorbar("f1 [Hz]"), hoverinfo: "skip" },
    { type: "scatter", mode: "markers", x: [0], y: [0], marker: { symbol: "triangle-up", size: 13, color: COLORS.arm },
      showlegend: false, hoverinfo: "skip" },
  ];
  shapes.forEach((shape, k) => {
    traces.push({ type: "scatter", mode: "lines", x: shape.ellipse.map((p) => p[0]), y: shape.ellipse.map((p) => p[1]),
                  fill: "toself", fillcolor: "rgba(255,255,255,0.6)", line: { color: "#000", width: 1 },
                  name: "static compliance (scaled)", legendgroup: "ellipse", showlegend: k === 0, hoverinfo: "skip" });
    traces.push({ type: "scatter", mode: "lines+markers", x: shape.arm.map((p) => p[0]), y: shape.arm.map((p) => p[1]),
                  line: { color: COLORS.arm, width: 2.5 }, marker: { size: 6, color: COLORS.arm },
                  name: "arm", legendgroup: "arm", showlegend: k === 0, hoverinfo: "skip" });
    // double arrow: two halves from the TCP, each with an arrow head at its end
    const tcp = shape.arm[2];
    shape.arrow.forEach((end, h) => {
      traces.push({ type: "scatter", mode: "lines+markers", x: [tcp[0], end[0]], y: [tcp[1], end[1]],
                    line: { color: COLORS.mode, width: 2 }, name: "mode 1 direction at TCP", legendgroup: "arrow",
                    showlegend: k === 0 && h === 0, hoverinfo: "skip",
                    marker: { symbol: "arrow", size: [0, 10], angleref: "previous", color: COLORS.mode } });
    });
  });
  const all = range(rows.length);
  traces.push(...points(all.map((i) => rows[i].x_tcp), all.map((i) => rows[i].y_tcp), all, data, ctx, { size: 7 }));
  return { traces, layout: {
    ...baseLayout(), legend: { x: 0.02, y: 0.02, yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)" },
    xaxis: axis("TCP position x [m]", { showgrid: false, constrain: "domain" }),
    yaxis: axis("TCP position y [m]", { showgrid: false, scaleanchor: "x" }) } };
}

// ---------------------------------------------------------------------------
// G1: plots.colormap(df_g, "q1_deg", "k1", "f1_gravity_ratio", cmap="RdBu", center=1,
//                    vmin=0.5, vmax=1.5, contours=[0.9, 0.99, 1.01, 1.1], logy=True)
// ---------------------------------------------------------------------------

export function buildG1(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const grid = result.extras.grid;
  const traces = [filled(grid, COLORSCALES.RdBu, 0.5, 1.5, 0.05,
                         colorbar("f1 with gravity / f1 without gravity [-]"))];
  for (const level of [0.9, 0.99, 1.01, 1.1]) traces.push(isoline(grid, level, { width: 1.2 }));
  const all = range(rows.length);
  const buckled = all.filter((i) => rows[i].f1_gravity_ratio === null);
  if (buckled.length) {
    traces.push({ type: "scatter", mode: "markers", x: buckled.map((i) => rows[i].q1_deg),
                  y: buckled.map((i) => rows[i].k1), name: "no stable equilibrium (buckling)",
                  marker: { symbol: "x-thin", size: 7, line: { color: "#8C8C8C", width: 1.2 } }, hoverinfo: "skip" });
  }
  traces.push(...points(all.map((i) => rows[i].q1_deg), all.map((i) => rows[i].k1), all, data, ctx));
  return { traces, layout: {
    ...baseLayout(), legend: { x: 0.02, y: 0.98, bgcolor: "rgba(255,255,255,0.85)" },
    xaxis: axis("shoulder angle q1 [deg]", { showgrid: false }),
    yaxis: axis("shoulder stiffness k1 [N m/rad]", { type: "log", showgrid: false, exponentformat: "power" }) } };
}

// ---------------------------------------------------------------------------
// F6a: plots.stiffness_curves(df, by="m_P")
// ---------------------------------------------------------------------------

export function buildF6a(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const ratio = result.extras.ratio;
  const payloads = [...new Set(rows.map((r) => r.m_P))].sort((a, b) => a - b);
  const colors = familyColors(payloads.length);
  const traces = [];
  payloads.forEach((mP, g) => {
    const idx = range(rows.length).filter((i) => rows[i].m_P === mP).sort((a, b) => ratio[a] - ratio[b]);
    const x = idx.map((i) => ratio[i]);
    for (const [col, dash, width] of [["f_sh", "dot", 1.2], ["f_el", "dot", 1.2]]) {
      traces.push({ type: "scatter", mode: "lines", x, y: idx.map((i) => rows[i][col]), hoverinfo: "skip",
                    line: { color: colors[g], dash, width }, showlegend: false, legendgroup: `m${mP}` });
    }
    for (const [col, dash] of [["f1", "solid"], ["f2", "dash"]]) {
      traces.push({ type: "scatter", mode: "lines", x, y: idx.map((i) => rows[i][col]), customdata: idx,
                    line: { color: colors[g], dash, width: 2 }, name: `payload m_P = ${fmt(mP)} kg`,
                    legendgroup: `m${mP}`, showlegend: col === "f1",
                    text: idx.map((i) => hoverText(rows[i], data.varying, `k2 / k1 = ${fmt(ratio[i])}<br>`)),
                    hovertemplate: "%{text}<extra></extra>" });
    }
  });
  traces.push(legendEntry("f1", { mode: "lines", line: { color: COLORS.grey, width: 2 } }));
  traces.push(legendEntry("f2", { mode: "lines", line: { color: COLORS.grey, width: 2, dash: "dash" } }));
  traces.push(legendEntry("one-joint frequencies", { mode: "lines", line: { color: COLORS.grey, width: 1.2, dash: "dot" } }));
  const all = range(rows.length);
  traces.push(...points(all.map((i) => ratio[i]), all.map((i) => rows[i].f1), all, data, ctx).slice(1));
  const f = rows.flatMap((r) => [r.f1, r.f2]);
  return { traces, layout: {
    ...baseLayout(),
    shapes: [{ type: "line", x0: 1, x1: 1, yref: "paper", y0: 0, y1: 1, line: { color: "#999999", width: 0.8 } }],
    xaxis: axis("stiffness ratio k2 / k1 (elbow / shoulder) [-]", { type: "log" }),
    yaxis: axis("natural frequency [Hz]", { type: "log",
      range: [Math.log10(Math.min(...f) / 1.3), Math.log10(Math.max(...f) * 1.3)] }) } };
}

// ---------------------------------------------------------------------------
// F6b: plots.stiffness_map(df, f="f1", nominal=(k1, k2), box=(6e3, 1e5))
// ---------------------------------------------------------------------------

export function buildF6b(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const ex = result.extras;
  const levels = ex.levels;
  const logGrid = ex.grid_log;
  const zmin = Math.min(...logGrid.z.flat().filter((v) => v !== null));
  const zmax = Math.max(...logGrid.z.flat().filter((v) => v !== null));
  const traces = [
    { ...filled(logGrid, COLORSCALES.viridis, zmin, zmax, (zmax - zmin) / 20,
                colorbar("f1 [Hz]", { tickvals: levels.map(Math.log10), ticktext: levels.map(String) })) },
  ];
  for (const level of levels) traces.push(isoline(ex.grid, level, { color: "#FFFFFF", width: 0.8 }, true, {}, ".3g"));
  traces.push({ ...isoline(ex.e11, 0.5, { width: 1.5, dash: "dash" }, false),
                name: "shoulder / elbow boundary (e11 = 0.5)", showlegend: true });
  const [lo, hi] = ex.box;
  traces.push({ type: "scatter", mode: "lines", x: [lo, hi, hi, lo, lo], y: [lo, lo, hi, hi, lo],
                line: { color: COLORS.strain, width: 1.2 }, name: "cobot joint stiffness range", hoverinfo: "skip" });
  traces.push({ type: "scatter", mode: "markers", x: [ex.nominal[0]], y: [ex.nominal[1]], name: "nominal arm",
                marker: { size: 9, color: "#FFFFFF", line: { color: "#000", width: 1.2 } }, hoverinfo: "skip" });
  const all = range(rows.length);
  traces.push(...points(all.map((i) => rows[i].k1), all.map((i) => rows[i].k2), all, data, ctx));
  const k = rows.map((r) => r.k1);
  const span = [Math.log10(Math.min(...k)), Math.log10(Math.max(...k))];
  return { traces, layout: {
    ...baseLayout(), legend: { x: 0.98, y: 0.02, xanchor: "right", yanchor: "bottom", bgcolor: "rgba(255,255,255,0.85)" },
    xaxis: axis("shoulder stiffness k1 [N m/rad]", { type: "log", range: span, showgrid: false, exponentformat: "power",
                                                     constrain: "domain" }),
    yaxis: axis("elbow stiffness k2 [N m/rad]", { type: "log", range: span, showgrid: false, exponentformat: "power",
                                                  scaleanchor: "x" }) } };
}

// ---------------------------------------------------------------------------
// V1: plots.parity(df, [("f1", "f1_fft"), ("f2", "f2_fft")], names=["mode 1", "mode 2"])
// ---------------------------------------------------------------------------

const PARITY = [{ color: "#2e6f9e", symbol: "circle" }, { color: "#c8553d", symbol: "square" }];

export function buildV1(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const pairs = result.extras.pairs;
  const all = range(rows.length);
  const values = pairs.flatMap((p) => [...p.ref, ...p.check]);
  const low = Math.min(...values);
  const high = Math.max(...values);
  const traces = [{ type: "scatter", mode: "lines", x: [low, high], y: [low, high], name: "identity",
                    line: { color: "#808080", width: 1 }, hoverinfo: "skip" }];
  pairs.forEach((pair, k) => {
    const style = { color: PARITY[k].color, symbol: PARITY[k].symbol, size: 7 };
    const common = { type: "scatter", mode: "markers", name: pair.name, legendgroup: pair.name, customdata: all,
                     marker: style,
                     text: all.map((i) => `${pair.name}: path B ${fmt(pair.ref[i])} Hz, path A ${fmt(pair.check[i])} Hz` +
                                          `<br>relative error ${pair.error[i].toExponential(1)}<br>` + hoverText(rows[i], data.varying)),
                     hovertemplate: "%{text}<extra></extra>" };
    traces.push({ ...common, x: pair.ref, y: pair.check });
    traces.push({ ...common, x: pair.ref, y: pair.error, xaxis: "x2", yaxis: "y2", showlegend: false });
  });
  const k = ctx.pinned;
  if (k !== null && rows[k]) {
    traces.push({ type: "scatter", mode: "markers", x: [pairs[0].ref[k]], y: [pairs[0].check[k]], showlegend: false,
                  hoverinfo: "skip", marker: { size: 14, color: "rgba(0,0,0,0)", line: { color: COLORS.accent, width: 2.5 } } });
  }
  return { traces, layout: {
    ...baseLayout(), legend: { x: 0.01, y: 0.99, bgcolor: "rgba(255,255,255,0.8)" },
    xaxis: axis("modal analysis (path B) [Hz]", { domain: [0, 0.44] }),
    yaxis: axis("simulation + FFT (path A) [Hz]", { scaleanchor: "x" }),
    xaxis2: axis("modal analysis (path B) [Hz]", { domain: [0.56, 1] }),
    yaxis2: axis("relative error [-]", { anchor: "x2", type: "log", exponentformat: "power", dtick: 1 }) } };
}

// ---------------------------------------------------------------------------
// V2, V3: plots.validity(df, x, y, by="config", band=..., threshold=0.01)
// ---------------------------------------------------------------------------

const MARKERS = ["circle", "square", "triangle-up", "diamond", "triangle-down", "cross"];

function buildValidity(result, xlabel) {
  const { rows } = prepare(result);
  const ex = result.extras;
  const configs = [...new Set(rows.map((r) => r.config))];                 // order of the table
  const colors = configs.map((_, g) => familyColors(configs.length)[configs.length - 1 - g]); // 0 -> 0.85
  const traces = [];
  if (ex.band) {
    traces.push({ type: "scatter", mode: "lines", x: [ex.band[0], ex.band[1], ex.band[1], ex.band[0], ex.band[0]],
                  y: [1e-12, 1e-12, 1e3, 1e3, 1e-12], fill: "toself", fillcolor: COLORS.band,
                  line: { width: 0 }, name: ex.band_label, hoverinfo: "skip" });
  }
  configs.forEach((config, g) => {
    const idx = range(rows.length).filter((i) => rows[i].config === config).sort((a, b) => rows[a][ex.x] - rows[b][ex.x]);
    traces.push({ type: "scatter", mode: "lines+markers", name: config, x: idx.map((i) => rows[i][ex.x]),
                  y: idx.map((i) => ex.y_plot[i]), line: { color: colors[g], width: 2 },
                  marker: { color: colors[g], symbol: MARKERS[g % MARKERS.length], size: 7 },
                  text: idx.map((i) => `${config}<br>${ex.x} = ${fmt(rows[i][ex.x])}<br>${ex.y} = ${rows[i][ex.y].toExponential(2)}`),
                  hovertemplate: "%{text}<extra></extra>" });
  });
  const xs = [...new Set(rows.map((r) => r[ex.x]))].sort((a, b) => a - b);
  const ys = ex.y_plot;
  traces.push({ type: "scatter", mode: "lines", x: [xs[0] / 1.2, xs[xs.length - 1] * 1.2], y: [ex.threshold, ex.threshold],
                name: `${Math.round(100 * ex.threshold)}% error`, line: { color: COLORS.strain, dash: "dash", width: 1.5 },
                hoverinfo: "skip" });
  const yRange = [Math.log10(Math.min(...ys, ex.threshold) / 2), Math.log10(Math.max(...ys, ex.threshold) * 2)];
  return { traces, layout: {
    ...baseLayout(),
    xaxis: axis(xlabel, { type: "log", tickvals: xs, ticktext: xs.map((v) => fmt(v)),
                          range: [Math.log10(xs[0] / 1.2), Math.log10(xs[xs.length - 1] * 1.2)] }),
    yaxis: axis("relative error of path B [-]", { type: "log", range: yRange, exponentformat: "power", dtick: 1 }) } };
}

export function buildV2(result) {
  return buildValidity(result, "vibration amplitude at the TCP [mm]");
}

export function buildV3(result) {
  return buildValidity(result, "shoulder speed / ω1 [-]");
}

// ---------------------------------------------------------------------------
// C1 custom curve (plots.lines), C2 custom map (plots.colormap)
// ---------------------------------------------------------------------------

export function buildC1(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const ex = result.extras;
  const groups = ex.by ? [...new Set(rows.map((r) => r[ex.by]))].sort((a, b) => a - b) : [null];
  const colors = ex.by ? familyColors(groups.length) : ["#000000"];
  const dashes = ["solid", "dash", "dot", "dashdot"];
  const traces = [];
  groups.forEach((value, g) => {
    const idx = range(rows.length).filter((i) => value === null || rows[i][ex.by] === value)
      .sort((a, b) => rows[a][ex.x] - rows[b][ex.x]);
    ex.y.forEach((col, c) => {
      traces.push({ type: "scatter", mode: "lines", x: idx.map((i) => rows[i][ex.x]), y: idx.map((i) => rows[i][col]),
                    line: { color: colors[g], dash: dashes[c % 4], width: 2 },
                    name: value === null ? col : `${ex.by} = ${fmt(value)}`, legendgroup: `g${g}`,
                    showlegend: value === null || c === 0, customdata: idx,
                    text: idx.map((i) => `${col} = ${fmt(rows[i][col])}<br>` + hoverText(rows[i], data.varying)),
                    hovertemplate: "%{text}<extra></extra>" });
    });
  });
  if (ex.by && ex.y.length > 1) {
    ex.y.forEach((col, c) => traces.push(legendEntry(col, { mode: "lines", line: { color: COLORS.grey, dash: dashes[c % 4], width: 2 } })));
  }
  const all = range(rows.length);
  traces.push(...points(all.map((i) => rows[i][ex.x]), all.map((i) => rows[i][ex.y[0]]), all, data, ctx).slice(1));
  return { traces, layout: { ...baseLayout(), xaxis: axis(ex.x, { type: ex.logx ? "log" : "linear" }),
                             yaxis: axis(ex.y.join(", ")) } };
}

export function buildC2(result, ctx) {
  const data = prepare(result);
  const { rows } = data;
  const ex = result.extras;
  const z = ex.grid.z.flat().filter((v) => v !== null);
  const zmin = Math.min(...z);
  const zmax = Math.max(...z);
  const all = range(rows.length);
  const traces = [
    filled(ex.grid, COLORSCALES.viridis, zmin, zmax, (zmax - zmin) / 20 || 1, colorbar(ex.z)),
    ...points(all.map((i) => rows[i][ex.x]), all.map((i) => rows[i][ex.y]), all, data, ctx),
  ];
  return { traces, layout: { ...baseLayout(),
    xaxis: axis(ex.x, { type: ex.logx ? "log" : "linear", showgrid: false }),
    yaxis: axis(ex.y, { type: ex.logy ? "log" : "linear", showgrid: false }) } };
}
