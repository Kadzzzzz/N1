"""Tab 'Configuration' (prompt par. 5.5): f1, f2 vs q2 (Campbell-type, optional families),
shoulder energy share vs q2, f-J graph (Thomsen et al. 2021), (f1, f2) plane, Cartesian map of
f1 over the workspace (Bottin et al. 2020), statistics. Specific to the planar 2-joint arm."""
import numpy as np
import pandas as pd
import panel as pn
from bokeh.events import Tap
from bokeh.models import ColorBar, ColumnDataSource, LinearColorMapper
from bokeh.palettes import Viridis256, viridis
from bokeh.plotting import figure
from bokeh.plotting.contour import contour_data

from n1.dynamics import joint_positions

from .. import compute
from ..style import COLORS, Q2_RANGE_DEG
from .base import TabView, cursor, hover

TOOLS = "pan,wheel_zoom,box_zoom,reset,save"
N_LEVELS = 21                      # contour levels of the Cartesian map (F09: 20 filled bands)
FAMILY_Q1_DEG = np.arange(-60.0, 90.1, 30.0)


def _fig(title, x_label, y_label, **kw):
    kw.setdefault("height", 300)
    return figure(title=title, x_axis_label=x_label, y_axis_label=y_label, tools=TOOLS,
                  sizing_mode="stretch_width", toolbar_location="above", **kw)


class ConfigurationTab(TabView):

    def __init__(self, state, **params):
        super().__init__(state, **params)
        self.family = pn.widgets.RadioButtonGroup(options=["no family", "payloads", "q1 values"],
                                                  value="no family", width=300)
        self.family.param.watch(lambda e: self.refresh(force=True), "value")
        self._build_q2_figures()
        self._build_fj()
        self._build_plane()
        self._build_maps()
        self._ws_rows = []
        self.stats = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True,
                                          layout="fit_data_table", sizing_mode="stretch_width")
        self.note = pn.pane.Markdown("", sizing_mode="stretch_width")

    # ------------------------------------------------------------------ figures

    def _build_q2_figures(self):
        self.f_src = ColumnDataSource({"q2": [], "f1": [], "f2": []})
        self.fam_src = ColumnDataSource({"xs": [], "ys": [], "color": [], "label": []})
        self.now_src = ColumnDataSource({"q2": [], "f": [], "color": []})
        f = _fig("Natural frequencies vs elbow angle (click to set q2)", "elbow angle q2 [deg]",
                 "natural frequency [Hz]", x_range=Q2_RANGE_DEG)
        f.multi_line("xs", "ys", source=self.fam_src, color="color", line_alpha=0.45,
                     line_width=1.5, legend_field="label")
        r1 = f.line("q2", "f1", source=self.f_src, color=COLORS["mode1"], line_width=2.5,
                    legend_label="mode 1")
        r2 = f.line("q2", "f2", source=self.f_src, color=COLORS["mode2"], line_width=2.5,
                    legend_label="mode 2")
        f.scatter("q2", "f", source=self.now_src, size=10, color="color", line_color="black")
        hover(f, [r1, r2], [("q2", "@q2{0.0} deg"), ("f1", "@f1{0.000} Hz"), ("f2", "@f2{0.000} Hz")])
        f.legend.location = "top_left"
        f.legend.label_text_font_size = "8pt"
        f.legend.click_policy = "hide"
        f.on_event(Tap, self._on_tap_q2)
        self.fig_f = f
        self.cur_f = cursor(f)

        self.e_src = ColumnDataSource({"q2": [], "e11": [], "e12": []})
        e = _fig("Strain energy in the shoulder gearbox (elbow = 1 − shoulder)", "elbow angle q2 [deg]",
                 "shoulder share [-]", x_range=f.x_range, y_range=(0, 1))
        r1 = e.line("q2", "e11", source=self.e_src, color=COLORS["mode1"], line_width=2.5,
                    legend_label="mode 1")
        r2 = e.line("q2", "e12", source=self.e_src, color=COLORS["mode2"], line_width=2.5,
                    legend_label="mode 2")
        hover(e, [r1, r2], [("q2", "@q2{0.0} deg"), ("mode 1", "@e11{0.000}"), ("mode 2", "@e12{0.000}")])
        e.legend.label_text_font_size = "8pt"
        e.on_event(Tap, self._on_tap_q2)
        self.fig_e = e
        self.cur_e = cursor(e)

    def _build_fj(self):
        self.fj_src = ColumnDataSource({"M11": [], "f1": [], "m_P": [], "q2": []})
        self.lock_src = ColumnDataSource({"M11": [], "f_lock1": []})
        self.fj_now = ColumnDataSource({"M11": [], "f1": []})
        self.fj_mapper = LinearColorMapper(palette=Viridis256, low=0, high=1)
        f = _fig("f–J graph: one law for pose and payload (Thomsen et al. 2021)",
                 "inertia seen by the shoulder M11 [kg·m²]", "f1 [Hz]")
        f.line("M11", "f_lock1", source=self.lock_src, color="black", line_dash="dashed",
               legend_label="elbow locked: √(k1/M11)/2π")
        r = f.scatter("M11", "f1", source=self.fj_src, size=7,
                      color={"field": "m_P", "transform": self.fj_mapper}, line_color=None)
        f.scatter("M11", "f1", source=self.fj_now, marker="star", size=22,
                  color=COLORS["accent"], line_color="black", legend_label="current")
        hover(f, [r], [("M11", "@M11{0.000} kg m²"), ("f1", "@f1{0.000} Hz"),
                       ("m_P", "@m_P{0.0} kg"), ("q2", "@q2{0} deg")])
        f.add_layout(ColorBar(color_mapper=self.fj_mapper, title="payload m_P [kg]", width=12), "right")
        f.legend.label_text_font_size = "8pt"
        self.fig_fj = f
        # loading indicator on a wrapping layout: changing it on a Bokeh pane in a live session fails
        self.fj_pane = pn.Column(pn.pane.Bokeh(f), sizing_mode="stretch_width")

    def _build_plane(self):
        self.pl_src = ColumnDataSource({"f1": [], "f2": [], "q2": []})
        self.pl_diag = ColumnDataSource({"x": [], "y": []})
        self.pl_now = ColumnDataSource({"f1": [], "f2": []})
        self.pl_mapper = LinearColorMapper(palette=Viridis256, low=Q2_RANGE_DEG[0], high=Q2_RANGE_DEG[1])
        f = _fig("(f1, f2) plane travelled by the pose", "f1 [Hz]", "f2 [Hz]")
        f.line("x", "y", source=self.pl_diag, color=COLORS["undeformed"], line_dash="dotted",
               legend_label="f2 = f1")
        f.line("f1", "f2", source=self.pl_src, color=COLORS["undeformed"])
        r = f.scatter("f1", "f2", source=self.pl_src, size=7,
                      color={"field": "q2", "transform": self.pl_mapper}, line_color=None)
        f.scatter("f1", "f2", source=self.pl_now, marker="star", size=22, color=COLORS["accent"],
                  line_color="black", legend_label="current")
        hover(f, [r], [("q2", "@q2{0.0} deg"), ("f1", "@f1{0.000} Hz"), ("f2", "@f2{0.000} Hz")])
        f.add_layout(ColorBar(color_mapper=self.pl_mapper, title="q2 [deg]", width=12), "right")
        f.legend.label_text_font_size = "8pt"
        f.legend.location = "top_left"
        self.fig_plane = f

    def _build_maps(self):
        self.maps, self.map_arm, self.contours = {}, {}, {}
        for branch in ("q2 > 0", "q2 < 0"):
            f = figure(title=f"f1 [Hz] over the workspace, branch {branch}", x_axis_label="x_TCP [m]",
                       y_axis_label="y_TCP [m]", tools=TOOLS, match_aspect=True, height=380,
                       sizing_mode="stretch_width", toolbar_location="above")
            src = ColumnDataSource({"x": [], "y": []})
            f.line("x", "y", source=src, color="black", line_width=3)
            f.scatter("x", "y", source=src, size=8, fill_color="white", line_color="black")
            self.maps[branch], self.map_arm[branch] = f, src
        self.map_pane = pn.Column(pn.Row(*(pn.pane.Bokeh(f) for f in self.maps.values()),
                                         sizing_mode="stretch_width"), sizing_mode="stretch_width")

    # ------------------------------------------------------------------ updates

    def update_live(self):
        s = self.state
        q = compute.key(s.q)
        q2 = float(np.degrees(q[1]))
        self.cur_f.location = self.cur_e.location = q2
        r = compute.row(s.p, q)
        ok = bool(r["stable"])
        self.now_src.data = {"q2": [q2, q2] if ok else [], "f": [r["f1"], r["f2"]] if ok else [],
                             "color": [COLORS["mode1"], COLORS["mode2"]] if ok else []}
        self.fj_now.data = {"M11": [r["M11"]] if ok else [], "f1": [r["f1"]] if ok else []}
        self.pl_now.data = {"f1": [r["f1"]] if ok else [], "f2": [r["f2"]] if ok else []}
        for branch, src in self.map_arm.items():
            pts = joint_positions(np.array(q), s.p)
            src.data = {"x": pts[:, 0], "y": pts[:, 1]}

    def update_heavy(self):
        s = self.state
        q1 = float(s.q[0])
        df = compute.q2_sweep(s.p, q1)
        self.data["f_vs_q2"] = df
        self.f_src.data = {"q2": df["q2_deg"], "f1": df["f1"], "f2": df["f2"]}
        self.e_src.data = {"q2": df["q2_deg"], "e11": df.get("e11", np.nan * df["q2_deg"]),
                           "e12": df.get("e12", np.nan * df["q2_deg"])}
        self.data["energy_vs_q2"] = df[["q2_deg"] + [c for c in ("e11", "e21", "e12", "e22") if c in df]]
        self.pl_src.data = {"f1": df["f1"], "f2": df["f2"], "q2": df["q2_deg"]}
        self.data["f1_f2_plane"] = df[["q1_deg", "q2_deg", "f1", "f2"]]
        lo = np.nanmin(df[["f1", "f2"]].to_numpy()) if df["stable"].any() else 0.0
        hi = np.nanmax(df[["f1", "f2"]].to_numpy()) if df["stable"].any() else 1.0
        self.pl_diag.data = {"x": [lo, hi], "y": [lo, hi]}
        unstable = (~df["stable"]).sum()
        self.note.object = (f"q1 = {np.degrees(q1):.1f}° for the curves vs q2. "
                            + (f"**{unstable} unstable poses** (arm buckles) are left blank."
                               if unstable else ""))
        self._update_stats(df, None)

    def update_committed(self):
        s = self.state
        q1 = float(s.q[0])
        self._update_family(s.p, q1)
        fj = compute.fj_sweep(s.p, q1)
        self.data["f_vs_inertia"] = fj[["q2_deg", "m_P", "M11", "f1", "f_lock1", "e11"]] \
            if "e11" in fj else fj[["q2_deg", "m_P", "M11", "f1", "f_lock1"]]
        self.fj_mapper.update(low=float(fj["m_P"].min()), high=float(max(fj["m_P"].max(), 1e-9)))
        self.fj_src.data = {"M11": fj["M11"], "f1": fj["f1"], "m_P": fj["m_P"], "q2": fj["q2_deg"]}
        lock = fj.sort_values("M11")
        self.lock_src.data = {"M11": lock["M11"], "f_lock1": lock["f_lock1"]}
        ws, grids = compute.workspace_map(s.p)
        self.data["workspace_map"] = ws
        self._update_maps(grids)
        self._update_stats(compute.q2_sweep(s.p, q1), ws)

    def _update_family(self, p, q1):
        xs, ys, colors, labels = [], [], [], []
        if self.family.value == "payloads":
            members = [(p.with_(m_P=m), q1, f"m_P = {m:g} kg") for m in compute.payload_family(p)]
        elif self.family.value == "q1 values":
            members = [(p, float(np.radians(a)), f"q1 = {a:g}°") for a in FAMILY_Q1_DEG]
        else:
            members = []
        rows = []
        for pm, q1m, label in members:
            d = compute.q2_sweep(pm, q1m)
            for col, color in (("f1", COLORS["mode1"]), ("f2", COLORS["mode2"])):
                xs.append(d["q2_deg"].to_numpy())
                ys.append(d[col].to_numpy())
                colors.append(color)
                labels.append(label)
            rows.append(d.assign(family=label))
        self.fam_src.data = {"xs": xs, "ys": ys, "color": colors, "label": labels}
        self.data["f_vs_q2_family"] = pd.concat(rows) if rows else pd.DataFrame()

    def _update_maps(self, grids):
        allf = np.concatenate([g[2][np.isfinite(g[2])] for g in grids.values()])
        if allf.size == 0:
            return
        levels = np.linspace(allf.min(), allf.max(), N_LEVELS)
        palette = viridis(N_LEVELS - 1)
        for branch, (X, Y, F1, _) in grids.items():
            Z = np.ma.masked_invalid(F1)
            if branch not in self.contours:
                r = self.maps[branch].contour(X, Y, Z, levels, fill_color=palette,
                                              line_color="white", line_width=0.5, line_alpha=0.7)
                self.maps[branch].renderers.insert(0, self.maps[branch].renderers.pop())
                bar = r.construct_color_bar(title="f1 [Hz]", width=12)
                self.maps[branch].add_layout(bar, "right")
                self.contours[branch] = (r, bar)
            else:
                r, bar = self.contours[branch]
                r.set_data(contour_data(X, Y, Z, levels))
                r.levels = list(levels)
                bar.levels = list(levels)

    def _update_stats(self, q2df, ws):
        """min / max / mean / std of f1, f2 over the q2 sweep and (when computed) the workspace."""
        def stats(name, f1, f2):
            out = {"sweep": name, "points": int(np.isfinite(np.asarray(f1, float)).sum())}
            for col, x in (("f1", f1), ("f2", f2)):
                x = np.asarray(x, float)
                out.update({f"{col} min": np.nanmin(x), f"{col} max": np.nanmax(x),
                            f"{col} mean": np.nanmean(x), f"{col} std": np.nanstd(x)})
            return out
        if ws is not None:
            self._ws_rows = [stats(f"workspace, {b}", d["f1 [Hz]"], d["f2 [Hz]"])
                             for b, d in ws.groupby("branch", sort=False)
                             if np.isfinite(d["f1 [Hz]"]).any()]
        rows = []
        if q2df["stable"].any():
            rows.append(stats(f"q2 sweep (q1 = {np.degrees(self.state.q[0]):.1f}°)",
                              q2df["f1"], q2df["f2"]))
        df = pd.DataFrame(rows + self._ws_rows).round(3)
        self.data["statistics"] = df
        self.stats.value = df

    def loading_panes(self):
        return [self.map_pane, self.fj_pane]

    def _on_tap_q2(self, event):
        if event.x is None:
            return
        q2 = float(np.clip(event.x, *Q2_RANGE_DEG))
        self.state.set_pose((self.state.q[0], np.radians(q2)))

    # ------------------------------------------------------------------ layout

    def __panel__(self):
        return pn.Column(
            pn.Row(pn.pane.Markdown("**Curves vs q2:**", margin=(8, 10)), self.family, self.note,
                   sizing_mode="stretch_width"),
            pn.Row(pn.pane.Bokeh(self.fig_f), pn.pane.Bokeh(self.fig_e), sizing_mode="stretch_width"),
            pn.Row(self.fj_pane, pn.pane.Bokeh(self.fig_plane), sizing_mode="stretch_width"),
            pn.pane.Markdown("#### Cartesian map (computed when a slider is released)"),
            self.map_pane,
            pn.pane.Markdown("#### Statistics over the swept space [Hz]"), self.stats,
            self.export_card("configuration"), sizing_mode="stretch_width")


def configuration_tab(state):
    return ConfigurationTab(state)
