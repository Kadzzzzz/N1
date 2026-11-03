// Figure library: one entry per figure (id, question, default settings, chart builder).
// Builders receive a table {columns, rows, meta} from api.py and return Plotly traces + layout.
// They only draw: every number comes from n1.
// M1: F1 only (all figures in M2).

// Viridis, 9 stops (matplotlib), used for ordered values such as the payload
const VIRIDIS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c",
                 "#28ae80", "#5ec962", "#addc30", "#fde725"];

// Colour of viridis at t in [0, 1] (linear interpolation between the stops)
export function viridis(t) {
  const x = Math.min(Math.max(t, 0), 1) * (VIRIDIS.length - 1);
  const i = Math.min(Math.floor(x), VIRIDIS.length - 2);
  const a = hexToRgb(VIRIDIS[i]), b = hexToRgb(VIRIDIS[i + 1]);
  const mix = a.map((v, k) => Math.round(v + (b[k] - v) * (x - i)));
  return `rgb(${mix.join(",")})`;
}

function hexToRgb(hex) {
  return [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));
}

// Table -> list of row objects {column: value}
export function rowsOf(table) {
  return table.rows.map((r) => Object.fromEntries(table.columns.map((c, i) => [c, r[i]])));
}

// Shared Plotly layout (section 7.2 of the spec)
export function baseLayout() {
  return {
    font: { family: "Inter, system-ui, sans-serif", size: 12, color: "#1C1C1A" },
    paper_bgcolor: "#FFFFFF",
    plot_bgcolor: "#FFFFFF",
    margin: { l: 60, r: 170, t: 16, b: 48 },
    // hover label: dark text on white (Plotly would otherwise use the trace colour)
    hoverlabel: { bgcolor: "#FFFFFF", bordercolor: "#C9C9C4",
                  font: { family: "Inter, system-ui, sans-serif", size: 12, color: "#1C1C1A" } },
    legend: { x: 1.02, y: 1, xanchor: "left", tracegroupgap: 0 },
  };
}

function axis(title, extra = {}) {
  return { title: { text: title }, gridcolor: "#EEEEEA", zeroline: false,
           linecolor: "#8C8C86", ticks: "outside", tickcolor: "#8C8C86", ...extra };
}

export const FIGURES = {
  F1: {
    id: "F1",
    question: "How do f1 and f2 change with the elbow angle and the payload?",
    path: "B",
    defaults: { q2: { start: -150, stop: 150, num: 61 }, m_P: [0, 4, 8, 12, 16] },

    // Same encoding as plots.lines(df, "q2_deg", ["f1", "f2"], by="m_P"):
    // colour = payload (viridis from 0.85 down to 0), solid f1, dashed f2.
    build(table) {
      const rows = rowsOf(table);
      const payloads = [...new Set(rows.map((r) => r.m_P))].sort((a, b) => a - b);
      const traces = [];
      payloads.forEach((mP, g) => {
        const color = viridis(0.85 - 0.85 * (payloads.length > 1 ? g / (payloads.length - 1) : 0));
        const sub = rows.filter((r) => r.m_P === mP).sort((a, b) => a.q2_deg - b.q2_deg);
        for (const [mode, dash] of [["f1", "solid"], ["f2", "dash"]]) {
          traces.push({
            type: "scatter", mode: "lines",
            x: sub.map((r) => r.q2_deg), y: sub.map((r) => r[mode]),
            line: { color, dash, width: 2 },
            // legend as in plots.lines: one entry per payload (colour), line styles below
            name: `m_P = ${mP} kg`,
            legendgroup: `m${mP}`,
            showlegend: mode === "f1",
            customdata: sub.map((r) => [r.q1_deg, r.k1, r.k2, r.f1, r.f2, r.e11]),
            hovertemplate:
              `<b>${mode}</b> = %{y:.3f} Hz<br>` +
              "q1 = %{customdata[0]:.0f}°, q2 = %{x:.0f}°<br>" +
              `payload = ${mP} kg<br>` +
              "k1 = %{customdata[1]:.3s}, k2 = %{customdata[2]:.3s} N m/rad<br>" +
              "f1 = %{customdata[3]:.3f} Hz, f2 = %{customdata[4]:.3f} Hz<br>" +
              "shoulder share e11 = %{customdata[5]:.2f}<extra></extra>",
          });
        }
      });
      for (const [mode, dash] of [["f1", "solid"], ["f2", "dash"]]) {     // line-style legend
        traces.push({ type: "scatter", mode: "lines", x: [null], y: [null], name: mode,
                      line: { color: "#5A5A55", dash, width: 2 }, hoverinfo: "skip" });
      }
      const layout = {
        ...baseLayout(),
        xaxis: axis("elbow angle q2 [deg]", { dtick: 30 }),
        yaxis: axis("natural frequency [Hz]"),
      };
      return { traces, layout };
    },
  },
};
