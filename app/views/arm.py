"""Tab 'Arm & modes' (prompt par. 5.4): arm view to scale, mode table, animated mode shapes
(True / Auto scale, displacement contour), hammer blow (linear replay + exact non-linear
check), probe, side-by-side comparison with a frozen configuration, readout panel.
Specific to the planar 2-joint arm."""
import time

import numpy as np
import pandas as pd
import panel as pn
from bokeh.events import Tap
from bokeh.models import (Arrow, ColorBar, ColumnDataSource, Label, LinearColorMapper,
                          NumberFormatter, PointDrawTool, Range1d, Span, VeeHead)
from bokeh.palettes import Turbo256
from bokeh.plotting import figure

from n1.kinematics import inverse_kinematics
from n1.metrics import tcp_displacement, frf_point, frf_max_singular_value

from .. import animation as anim
from .. import compute
from ..style import COLORS
from .base import DataStore, export_card

MODE_OPTIONS = {"Mode 1": 1, "Mode 2": 2, "Modes 1 + 2": 3, "Hammer replay": 4}
SLOW_MOTION = [1, 2, 5, 10, 20, 50, 100]
MULTIPLIERS = [0.5, 1.0, 2.0, 5.0]
ELLIPSE_SIZE = 0.12      # major axis of the drawn compliance ellipse / reach (as in F08)
GAP_TOL = 1e-12
HEAVY_PERIOD = 0.25      # s: table and hammer plots refresh at most 4x/s while a slider moves
HAMMER_SAMPLES_PER_S = 500
PROBE_FRF = (0.2, 80.0, 1000)    # Hz range and points of the probe FRF (as F07)


# ----------------------------------------------------------------------------- arm figure

class ArmFigure:
    """Bokeh view of one arm: base, undeformed wireframe, commanded rigid pose, coloured
    deformed links, joints, TCP trace, mode arrow, compliance ellipse, hammer arrow, probe."""

    def __init__(self, title, size=520, draggable=False):
        self.fig = figure(title=title, frame_width=size, frame_height=size,
                          x_range=Range1d(-1, 1), y_range=Range1d(-1, 1),
                          tools="pan,wheel_zoom,reset,save", x_axis_label="x [m]",
                          y_axis_label="y [m]", toolbar_location="above")
        f = self.fig
        self.mapper = LinearColorMapper(palette=Turbo256, low=0.0, high=1.0)
        self.base = ColumnDataSource({"l": [0], "r": [0], "b": [0], "t": [0]})
        f.quad(left="l", right="r", bottom="b", top="t", source=self.base, fill_color=None,
               line_color="black", hatch_pattern="/", hatch_color="black", hatch_alpha=0.5)
        self.undeformed = ColumnDataSource({"x": [], "y": []})
        f.line("x", "y", source=self.undeformed, color=COLORS["undeformed"], line_width=2,
               line_dash="solid", alpha=0.8, legend_label="undeformed")
        self.commanded = ColumnDataSource({"x": [], "y": []})
        self.commanded_glyph = f.line("x", "y", source=self.commanded, color="black",
                                      line_dash="dashed", line_width=1.2,
                                      legend_label="commanded θ (sag ×E)")
        self.ellipse = ColumnDataSource({"x": [], "y": [], "w": [], "h": [], "a": []})
        self.ellipse_glyph = f.ellipse("x", "y", width="w", height="h", angle="a",
                                       source=self.ellipse, fill_color=COLORS["mode1"],
                                       fill_alpha=0.2, line_color=COLORS["mode1"],
                                       legend_label="static compliance")
        self.trace = ColumnDataSource({"x": [], "y": []})
        f.line("x", "y", source=self.trace, color=COLORS["accent"], line_width=1.5,
               legend_label="TCP trace")
        self.segs = ColumnDataSource({"x0": [], "y0": [], "x1": [], "y1": [], "mag": []})
        f.segment("x0", "y0", "x1", "y1", source=self.segs, line_width=7, line_cap="round",
                  color={"field": "mag", "transform": self.mapper})
        self.joints = ColumnDataSource({"x": [], "y": []})
        f.scatter("x", "y", source=self.joints, size=11, fill_color="white", line_color="black",
                  line_width=2)
        self.probe = ColumnDataSource({"x": [], "y": []})
        f.scatter("x", "y", source=self.probe, marker="diamond", size=16,
                  fill_color=COLORS["warn"], line_color="black")
        self.mode_arrow = Arrow(end=VeeHead(size=10, fill_color=COLORS["accent"],
                                            line_color=COLORS["accent"]),
                                line_color=COLORS["accent"], line_width=2,
                                x_start=0, y_start=0, x_end=0, y_end=0, visible=False)
        self.hammer_arrow = Arrow(end=VeeHead(size=12, fill_color="black"), line_color="black",
                                  line_width=3, x_start=0, y_start=0, x_end=0, y_end=0,
                                  visible=False)
        f.add_layout(self.mode_arrow)
        f.add_layout(self.hammer_arrow)
        self.max_label = Label(x=0, y=0, text="", text_font_size="10pt",
                               background_fill_color="white", background_fill_alpha=0.8,
                               x_offset=8, y_offset=8)
        f.add_layout(self.max_label)
        self.colorbar = ColorBar(color_mapper=self.mapper, title="|u| [mm]", width=12)
        f.add_layout(self.colorbar, "right")
        self.handle = ColumnDataSource({"x": [], "y": []})
        if draggable:
            r = f.scatter("x", "y", source=self.handle, size=24, fill_color=COLORS["accent"],
                          fill_alpha=0.25, line_color=COLORS["accent"], line_width=2)
            tool = PointDrawTool(renderers=[r], add=False, drag=True,
                                 description="Drag the TCP to choose the pose")
            f.add_tools(tool)
            f.toolbar.active_tap = tool
            f.toolbar.active_drag = tool
        f.legend.location = "top_left"
        f.legend.label_text_font_size = "8pt"
        f.legend.background_fill_alpha = 0.6
        f.legend.click_policy = "hide"
        self.frames = None
        self.probe_index = None
        self.pane = pn.pane.Bokeh(self.fig)

    def set_reach(self, reach):
        span = 1.15 * reach
        self.fig.x_range.update(start=-span, end=span)
        self.fig.y_range.update(start=-span, end=span)
        w = 0.07 * reach
        self.base.data = {"l": [-w], "r": [w], "b": [-0.5 * w], "t": [0.0]}

    def set_frames(self, fr, unit_label):
        self.frames = fr
        self.mapper.high = fr["max"] if fr["max"] > 0 else 1.0
        self.colorbar.title = unit_label
        xy = fr["xy0"][fr["imax"]]
        self.max_label.update(x=float(xy[0]), y=float(xy[1]),
                              text=f"Max {fr['max']:.3g} mm" if "mm" in unit_label else "Max")

    def show(self, k):
        fr = self.frames
        if fr is None:
            return
        k = k % fr["n"]
        self.segs.data = {key: fr[key][k] for key in ("x0", "y0", "x1", "y1", "mag")}
        self.joints.data = {"x": fr["jx"][k], "y": fr["jy"][k]}
        if self.probe_index is not None:
            i = self.probe_index
            self.probe.data = {"x": [fr["pts_x"][k, i]], "y": [fr["pts_y"][k, i]]}
        else:
            self.probe.data = {"x": [], "y": []}

    def clear(self, message):
        self.frames = None
        for src in (self.segs, self.joints, self.trace, self.probe):
            src.data = {k: [] for k in src.data}
        self.max_label.text = message
        self.mode_arrow.visible = False


# ----------------------------------------------------------------------------- tab

class ArmTab(pn.viewable.Viewer):

    def __init__(self, state, shared=None, **params):
        super().__init__(**params)
        self.state = state
        self.elbow = (shared or {}).get("elbow")
        self.k = 0
        self.frozen = None
        self.hammer_data = None
        self._callback = None
        self._dragging = False
        self._moving_handle = False
        self.active = True
        self._dirty = False
        self.data = DataStore()
        self._build_widgets()
        self.arm = ArmFigure("Current configuration", draggable=True)
        self.cmp = ArmFigure("Frozen configuration", size=400)
        self.cmp_box = pn.Column(self.cmp.pane, visible=False)
        self.arm.handle.on_change("data", self._on_drag)
        self.arm.fig.on_event(Tap, self._on_tap)
        self._build_hammer_plots()
        self.table = pn.widgets.Tabulator(pd.DataFrame(), selectable=1, show_index=False,
                                          disabled=True, layout="fit_data_table",
                                          sizing_mode="stretch_width", height=110)
        self.table.param.watch(self._on_table, "selection")
        self.readout = pn.pane.HTML(sizing_mode="stretch_width")
        self.message = pn.pane.Alert("", alert_type="danger", visible=False)
        self._last_heavy = 0.0
        state.param.watch(self.refresh, ["p", "q", "damping_model", "zeta"])
        state.param.watch(lambda e: self.refresh(force=True), "committed")
        self.refresh(force=True)
        pn.state.onload(self._start)

    # ------------------------------------------------------------------ widgets

    def _build_widgets(self):
        w = pn.widgets
        self.mode = w.RadioButtonGroup(options=list(MODE_OPTIONS), value="Mode 1",
                                       sizing_mode="stretch_width")
        self.scale = w.RadioButtonGroup(options=["True scale", "Auto"], value="Auto", width=170,
                                        align="end")
        self.mult = w.Select(options={f"×{m:g}": m for m in MULTIPLIERS}, value=1.0, width=70,
                             align="end")
        self.n_frames = w.IntSlider(label="Frames per cycle", start=10, end=120, step=2,
                                    value=anim.FPS, sizing_mode="stretch_width")
        self.play = w.Toggle(label="▶ / ❚❚  Play / pause", value=True, width=150, align="end")
        self.step = w.Button(label="Step ▸", width=80, align="end")
        self.ratio = w.FloatSlider(label="Mode 2 / mode 1 amplitude", start=0.0, end=2.0,
                                   step=0.05, value=1.0, sizing_mode="stretch_width")
        self.phase = w.FloatSlider(label="Relative phase [deg]", start=0, end=360, step=5,
                                   value=90, sizing_mode="stretch_width")
        self.real_ratio = w.Checkbox(label="Real frequency ratio f2/f1", value=False)
        self.show_ellipse = w.Checkbox(label="Compliance ellipse", value=True)
        self.show_commanded = w.Checkbox(label="Commanded rigid pose θ", value=True)
        self.exaggeration = w.FloatSlider(label="Sag exaggeration E [×]", start=1, end=200,
                                          step=1, value=20, sizing_mode="stretch_width")
        self.hammer_angle = w.FloatSlider(label="Direction [deg from x]", start=-180,
                                          end=180, step=5, value=-90, width=220)
        self.impulse = w.FloatInput(label="Impulse [N·s]", value=1.0, start=0.0, width=105)
        self.t_rec = w.FloatInput(label="Duration [s]", value=2.0, start=0.1, end=30.0, width=105)
        self.slowmo = w.Select(label="Slow motion [×]", options=SLOW_MOTION, value=10, width=105)
        self.hit = w.Button(label="🔨 Hit the TCP", color="primary", width=140)
        self.nonlinear = w.Button(label="Exact non-linear simulation", width=220)
        self.freeze = w.Button(label="❄ Freeze current", width=140)
        self.unfreeze = w.Button(label="Clear frozen", width=110, disabled=True)
        self.clear_probe = w.Button(label="Clear probe", width=110)
        self.info = pn.pane.HTML(sizing_mode="stretch_width")
        self.live = pn.pane.HTML(sizing_mode="stretch_width")
        self.nl_info = pn.pane.HTML(sizing_mode="stretch_width")
        for wid in (self.mode, self.scale, self.mult, self.n_frames, self.ratio, self.phase,
                    self.real_ratio, self.show_ellipse, self.show_commanded, self.exaggeration,
                    self.hammer_angle, self.impulse, self.t_rec, self.slowmo):
            wid.param.watch(lambda e: self.refresh(force=True), "value")
        self.play.param.watch(self._on_play, "value")
        self.step.on_click(self._on_step)
        self.hit.on_click(self._on_hit)
        self.nonlinear.on_click(self._on_nonlinear)
        self.freeze.on_click(self._on_freeze)
        self.unfreeze.on_click(self._on_unfreeze)
        self.clear_probe.on_click(self._on_clear_probe)

    def _build_hammer_plots(self):
        opts = dict(height=190, sizing_mode="stretch_width", tools="pan,wheel_zoom,box_zoom,reset,save",
                    toolbar_location="above")
        self.h_tcp = figure(title="TCP displacement after the blow", y_axis_label="[mm]", **opts)
        self.h_src = ColumnDataSource({"t": [], "x": [], "y": [], "m1": [], "m2": [],
                                       "px": [], "py": []})
        self.h_tcp.line("t", "x", source=self.h_src, color=COLORS["mode1"], legend_label="x linear")
        self.h_tcp.line("t", "y", source=self.h_src, color=COLORS["mode2"], legend_label="y linear")
        self.nl_src = ColumnDataSource({"t": [], "x": [], "y": []})
        self.h_tcp.line("t", "x", source=self.nl_src, color="black", line_dash="dashed",
                        legend_label="x non-linear")
        self.h_tcp.line("t", "y", source=self.nl_src, color="grey", line_dash="dashed",
                        legend_label="y non-linear")
        self.h_modes = figure(title="TCP motion of each mode (along its direction)",
                              y_axis_label="[mm]", x_range=self.h_tcp.x_range, **opts)
        self.h_modes.line("t", "m1", source=self.h_src, color=COLORS["mode1"], legend_label="mode 1")
        self.h_modes.line("t", "m2", source=self.h_src, color=COLORS["mode2"], legend_label="mode 2")
        self.h_probe = figure(title="Probe displacement", y_axis_label="[mm]",
                              x_axis_label="time [s]", x_range=self.h_tcp.x_range, **opts)
        self.h_probe.line("t", "px", source=self.h_src, color=COLORS["mode1"], legend_label="x")
        self.h_probe.line("t", "py", source=self.h_src, color=COLORS["mode2"], legend_label="y")
        self.cursors = []
        for fig in (self.h_tcp, self.h_modes, self.h_probe):
            fig.legend.label_text_font_size = "8pt"
            fig.legend.click_policy = "hide"
            fig.legend.location = "top_right"
            cursor = Span(location=0, dimension="height", line_color=COLORS["accent"], line_width=1.5)
            fig.add_layout(cursor)
            self.cursors.append(cursor)
        self.h_probe.visible = False
        self.h_probe_pane = pn.pane.Bokeh(self.h_probe)
        self.pf_src = ColumnDataSource({"f": [], "sv": []})
        self.h_probe_frf = figure(title="FRF at the probe for a force at the TCP (largest singular value)",
                                  x_axis_label="frequency [Hz]", y_axis_label="[µm/N]",
                                  y_axis_type="log", height=190, sizing_mode="stretch_width",
                                  tools="pan,wheel_zoom,box_zoom,reset,save", toolbar_location="above")
        self.h_probe_frf.line("f", "sv", source=self.pf_src, color="black", line_width=1.5)
        self.h_probe_frf.visible = False
        self.h_probe_frf_pane = pn.pane.Bokeh(self.h_probe_frf)

    # ------------------------------------------------------------------ computation

    def _settings(self):
        mode = MODE_OPTIONS[self.mode.value]
        angle = np.radians(self.hammer_angle.value)
        impulse = (self.impulse.value or 0.0) * np.array([np.cos(angle), np.sin(angle)])
        return mode, tuple(float(x) for x in impulse)

    def _compute_frames(self, p, q, model, zeta):
        """Frames for one configuration; raises RuntimeError if unstable."""
        mode, impulse = self._settings()
        f, phi = compute.modes(p, q)
        zetas = tuple(float(z) for z in compute.zetas(p, q, model, zeta))
        true = self.scale.value == "True scale"
        if mode == 4:
            n = max(int(round((self.t_rec.value or 2.0) * anim.FPS * self.slowmo.value)), 2)
            t_end = (n - 1) / (anim.FPS * self.slowmo.value)
            _, alpha, _ = compute.hammer(p, q, impulse, zetas, t_end, n)
        else:
            eta = anim.mode_eta(self.n_frames.value, mode, self.ratio.value,
                                np.radians(self.phase.value), self.real_ratio.value, f)
            if true:
                eta = compute.true_amplitudes(p, q, impulse, zetas)[:, None] * eta
            alpha = phi @ eta
        geom = anim.shape(p, q, alpha)
        if true:
            scale, unit, label = 1.0, 1e3, "|u| [mm]"
        else:
            scale = anim.auto_scale(alpha, self.mult.value)
            peak = np.linalg.norm(geom["disp"], axis=1).max()
            unit, label = (1.0 / peak if peak > 0 else 1.0), "|u| [normalised]"
        fr = anim.frames(geom, scale, unit)
        return fr, label, scale, f, zetas

    def refresh(self, *_, force=False):
        """Redraw everything for the current state. Table and hammer plots are throttled
        while a slider moves (force=True on release / on any other change)."""
        if not self.active:
            self._dirty = True
            return
        s = self.state
        p, q = s.p, compute.key(s.q)
        self.arm.set_reach(p.l1 + p.l2)
        self._draw_static(self.arm, p, q)
        mode = MODE_OPTIONS[self.mode.value]
        for wid in (self.ratio, self.phase, self.real_ratio):
            wid.visible = mode == 3
        try:
            fr, label, scale, f, zetas = self._compute_frames(p, q, s.damping_model, s.zeta)
        except RuntimeError:
            self.arm.clear("unstable: the arm buckles (K0 not positive definite)")
            self.message.object = ("**Unstable configuration**: K0 = K + dG/dq is not positive "
                                   "definite, the arm buckles. Increase k or change the pose.")
            self.message.visible = True
            self.table.value = pd.DataFrame()
            self.readout.object = ""
            self.info.object = ""
            return
        self.message.visible = False
        self.arm.set_frames(fr, label)
        self._draw_trace(self.arm, fr, mode, p, q, scale)
        self._update_info(mode, scale, f)
        self._update_readout(p, q)
        now = time.perf_counter()
        if force or now - self._last_heavy > HEAVY_PERIOD:
            self._last_heavy = now
            self._update_table(p, q)
            self._update_hammer(p, q, zetas)
        self.arm.show(self.k)
        if self.frozen is not None:
            self._refresh_frozen()

    def _draw_static(self, fig, p, q):
        geom = anim.shape(p, q, None)
        fig.undeformed.data = {"x": geom["xy"][:, 0], "y": geom["xy"][:, 1]}
        sv = compute.static_view(p, q)
        qa = np.array(q)
        q_cmd = qa + self.exaggeration.value * (sv["theta"] - qa)
        g = anim.shape(p, compute.key(q_cmd), None)["xy"]
        fig.commanded.data = {"x": g[:, 0], "y": g[:, 1]}
        fig.commanded_glyph.visible = self.show_commanded.value
        tcp = geom["xy"][-1]
        reach = p.l1 + p.l2
        if sv["ellipse"] is not None:
            cmax, cmin, ang = sv["ellipse"]
            k = ELLIPSE_SIZE * reach / cmax
            fig.ellipse.data = {"x": [tcp[0]], "y": [tcp[1]], "w": [2 * k * cmax],
                                "h": [2 * k * cmin], "a": [ang]}
            self._ellipse_scale = 1e6 * cmax / (ELLIPSE_SIZE * reach) * 0.1   # um/N per 0.1 m
        else:
            fig.ellipse.data = {"x": [], "y": [], "w": [], "h": [], "a": []}
            self._ellipse_scale = np.nan
        fig.ellipse_glyph.visible = self.show_ellipse.value
        _, impulse = self._settings()
        d = np.array(impulse)
        nrm = np.linalg.norm(d)
        if nrm > 0:
            d = 0.15 * reach * d / nrm
            fig.hammer_arrow.update(x_start=tcp[0] - d[0], y_start=tcp[1] - d[1],
                                    x_end=tcp[0], y_end=tcp[1], visible=True)
        else:
            fig.hammer_arrow.visible = False
        if fig is self.arm and not self._dragging:
            self._moving_handle = True
            try:
                fig.handle.data = {"x": [tcp[0]], "y": [tcp[1]]}
            finally:
                self._moving_handle = False

    def _draw_trace(self, fig, fr, mode, p, q, scale):
        tcp_x, tcp_y = fr["pts_x"][:, -1], fr["pts_y"][:, -1]
        fig.trace.data = {"x": np.r_[tcp_x, tcp_x[:1]], "y": np.r_[tcp_y, tcp_y[:1]]}
        U = compute.static_view(p, q)["U"]
        if mode in (1, 2) and U is not None:
            u = U[:, mode - 1]
            tip = fr["xy0"][-1]
            half = max(np.hypot(tcp_x - tip[0], tcp_y - tip[1]).max(), 0.05 * (p.l1 + p.l2))
            d = 1.3 * half * u / np.linalg.norm(u)
            fig.mode_arrow.update(x_start=tip[0], y_start=tip[1], x_end=tip[0] + d[0],
                                  y_end=tip[1] + d[1], visible=True)
        else:
            fig.mode_arrow.visible = False

    def _update_info(self, mode, scale, f):
        n = self.n_frames.value
        f_disp = anim.FPS / n
        if mode == 4:
            sm = self.slowmo.value
            speed = f"replay slowed ×{sm}: mode 1 shown at {f[0] / sm:.2f} Hz, mode 2 at {f[1] / sm:.2f} Hz"
        elif mode == 3:
            speed = (f"real {f[0]:.3f} / {f[1]:.3f} Hz, shown "
                     + (f"at {f_disp:.2f} / {f_disp * f[1] / f[0]:.2f} Hz" if self.real_ratio.value
                        else f"both at {f_disp:.2f} Hz"))
        else:
            speed = (f"mode {mode}: real {f[mode - 1]:.3f} Hz, shown at {f_disp:.2f} Hz "
                     f"(slow motion ×{f[mode - 1] / f_disp:.1f})")
        if self.scale.value == "True scale":
            scale_txt = (f"<b>True scale</b> (×1): amplitude of a {self.impulse.value:g} N·s hammer blow"
                         + (" (per-mode peaks; amplitude ratio slider ignored)" if mode == 3 else ""))
        else:
            scale_txt = (f"<b>Auto ×{self.mult.value:g}</b>: displacement drawn ×{scale:.3g} "
                         f"(largest joint swing {np.degrees(anim.AUTO_SWING * self.mult.value):.1f}°)")
        ell = (f"compliance ellipse: 0.1 m = {self._ellipse_scale:.3g} µm/N"
               if np.isfinite(self._ellipse_scale) else "")
        self.info.object = (f"<div style='font-size:0.9em'>{scale_txt}<br>{speed}<br>{ell}"
                            "<br><i>Drag the green circle to move the TCP; click the arm to "
                            "place a probe.</i></div>")

    def _update_table(self, p, q):
        s = self.state
        t = compute.mode_table(p, q, s.damping_model, s.zeta)
        df = pd.DataFrame({
            "Mode": t["mode"], "f [Hz]": t["f [Hz]"], "ζ [%]": 100 * t["zeta [-]"],
            "f_d [Hz]": t["f_d [Hz]"], "E shoulder [%]": 100 * t["e_shoulder"],
            "E elbow [%]": 100 * t["e_elbow"], "Ux [m/√kg]": t["Ux"], "Uy [m/√kg]": t["Uy"],
            "Γx [√kg]": t["Gamma_x"], "Γy [√kg]": t["Gamma_y"],
            "m_eff/m x [%]": 100 * t["meff_ratio_x"], "m_eff/m y [%]": 100 * t["meff_ratio_y"]})
        if not self.table.formatters:
            fmt = {c: NumberFormatter(format="0.000") for c in df.columns if c != "Mode"}
            for c in ("ζ [%]", "E shoulder [%]", "E elbow [%]", "m_eff/m x [%]", "m_eff/m y [%]"):
                fmt[c] = NumberFormatter(format="0.0")
            self.table.formatters = fmt
        self.table.value = df
        self.data["mode_table"] = t
        mode = MODE_OPTIONS[self.mode.value]
        sel = [mode - 1] if mode in (1, 2) else []
        if self.table.selection != sel:
            self.table.selection = sel

    def _update_readout(self, p, q):
        s = self.state
        t = compute.mode_table(p, q, s.damping_model, s.zeta)
        r = compute.row(p, q)
        cells = []
        for i, c in enumerate((COLORS["mode1"], COLORS["mode2"])):
            m = t.iloc[i]
            es = 100 * m["e_shoulder"]
            bar = (f"<div style='display:flex;height:10px;width:100%;border-radius:3px;"
                   f"overflow:hidden;margin:3px 0'><div style='width:{es:.1f}%;background:{c}'></div>"
                   f"<div style='flex:1;background:{c};opacity:0.35'></div></div>")
            cells.append(
                f"<div style='flex:1;min-width:180px'><b style='color:{c}'>Mode {i + 1}</b>: "
                f"f = {m['f [Hz]']:.3f} Hz, ζ = {100 * m['zeta [-]']:.2f} %, "
                f"f_d = {m['f_d [Hz]']:.3f} Hz<br>φ = ({m['phi1']:.4f}, {m['phi2']:.4f}) rad/√(kg·m²)"
                f"{bar}<span style='font-size:0.85em'>energy: shoulder {es:.0f} % | "
                f"elbow {100 - es:.0f} %</span></div>")
        extra = (f"TCP sag {1e3 * r['tcp_sag']:.3f} mm · Christian estimate "
                 f"{r['f_christian']:.3f} Hz (not a bound) · M11 = {r['M11']:.3f} kg·m² · "
                 f"M22 = {r['M22']:.3f} kg·m²")
        self.readout.object = (f"<div style='display:flex;gap:16px;flex-wrap:wrap'>{''.join(cells)}"
                               f"</div><div style='font-size:0.9em;margin-top:4px'>{extra}</div>")

    def _update_hammer(self, p, q, zetas):
        _, impulse = self._settings()
        t_end = self.t_rec.value or 2.0
        n = int(min(max(t_end * HAMMER_SAMPLES_PER_S, 200), 10000))
        t, alpha, per_mode = compute.hammer(p, q, impulse, zetas, t_end, n)
        geom = anim.shape(p, q, alpha)
        u = geom["disp"][-1]                                     # TCP (2, n)
        U = compute.static_view(p, q)["U"]
        u_modes = tcp_displacement(per_mode, np.array(q), p)     # (2 modes, 2, n)
        # each mode moves the TCP along the fixed line U_r: signed motion along it (as in F12)
        modes_u = [1e3 * (U[:, r] / np.linalg.norm(U[:, r])) @ u_modes[r] for r in range(2)]
        if self.arm.probe_index is not None:
            pr = 1e3 * geom["disp"][self.arm.probe_index]
        else:
            pr = np.full((2, n), np.nan)
        self.hammer_data = pd.DataFrame({"t [s]": t, "tcp_x [mm]": 1e3 * u[0], "tcp_y [mm]": 1e3 * u[1],
                                         "mode1 [mm]": modes_u[0], "mode2 [mm]": modes_u[1],
                                         "probe_x [mm]": pr[0], "probe_y [mm]": pr[1]})
        self.h_src.data = {"t": t, "x": 1e3 * u[0], "y": 1e3 * u[1], "m1": modes_u[0],
                           "m2": modes_u[1], "px": pr[0], "py": pr[1]}
        # toggle the Bokeh figure only: changing the Panel pane visibility in a live session fails
        self.h_probe.visible = self.h_probe_frf.visible = self.arm.probe_index is not None
        self.data["hammer_response"] = self.hammer_data
        if self.arm.probe_index is not None:
            n = anim.N_PER_LINK
            i = self.arm.probe_index
            link, length = (1, p.l1) if i < n else (2, p.l2)
            s_probe = length * (i % n) / (n - 1)
            freqs = np.linspace(*PROBE_FRF)
            sv = frf_max_singular_value(frf_point(np.array(q), p, freqs, np.array(zetas), link, s_probe))
            self.pf_src.data = {"f": freqs, "sv": 1e6 * sv}
            self.data["probe_frf"] = pd.DataFrame({"f [Hz]": freqs, "max_sv [m/N]": sv})
        self.nl_src.data = {"t": [], "x": [], "y": []}
        warn = ""
        if self.state.damping_model == "modal":
            warn = ("<br><span style='color:%s'>Modal damping model: the linear response uses a "
                    "constant ζ, the non-linear simulation the joint dampers.</span>" % COLORS["warn"])
        self.nl_info.object = f"<i>Non-linear check not run for this state.</i>{warn}"
        peak = 1e3 * np.linalg.norm(u, axis=0).max()
        self.live.object = f"Peak TCP displacement (linear): <b>{peak:.3f} mm</b>"

    # ------------------------------------------------------------------ frozen configuration

    def _refresh_frozen(self):
        fz = self.frozen
        self.cmp.set_reach(fz["p"].l1 + fz["p"].l2)
        self._draw_static(self.cmp, fz["p"], fz["q"])
        try:
            fr, label, scale, f, _ = self._compute_frames(fz["p"], fz["q"], fz["model"], fz["zeta"])
        except RuntimeError:
            self.cmp.clear("unstable")
            return
        self.cmp.set_frames(fr, label)
        self._draw_trace(self.cmp, fr, MODE_OPTIONS[self.mode.value], fz["p"], fz["q"], scale)
        self.cmp.fig.title.text = (f"Frozen: q = ({np.degrees(fz['q'][0]):.1f}°, "
                                   f"{np.degrees(fz['q'][1]):.1f}°), f = {f[0]:.3f} / {f[1]:.3f} Hz")
        self.cmp.show(self.k)

    def _on_freeze(self, _):
        s = self.state
        self.frozen = {"p": s.p, "q": compute.key(s.q), "model": s.damping_model, "zeta": s.zeta}
        self.cmp_box.visible = True
        self.unfreeze.disabled = False
        self._refresh_frozen()

    def _on_unfreeze(self, _):
        self.frozen = None
        self.cmp_box.visible = False
        self.unfreeze.disabled = True

    # ------------------------------------------------------------------ interaction

    def _on_table(self, event):
        if event.new and event.new[0] in (0, 1):
            label = f"Mode {event.new[0] + 1}"
            if self.mode.value != label:
                self.mode.value = label

    def _on_drag(self, attr, old, new):
        if self._moving_handle or not new["x"]:
            return
        p = self.state.p
        elbow_up = self.elbow is not None and self.elbow.value == "elbow up"
        q, _ = inverse_kinematics((new["x"][0], new["y"][0]), p, elbow_up=elbow_up)
        self._dragging = True
        try:
            self.state.set_pose(q)
        finally:
            self._dragging = False

    def _on_tap(self, event):
        fr = self.arm.frames
        if fr is None:
            return
        pts = np.c_[fr["pts_x"][self.k % fr["n"]], fr["pts_y"][self.k % fr["n"]]]
        d = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)
        i = int(np.argmin(d))
        p = self.state.p
        if d[i] < 0.06 * (p.l1 + p.l2):
            self.set_probe(i)

    def set_probe(self, i):
        self.arm.probe_index = i
        n = anim.N_PER_LINK
        link, idx = (1, i) if i < n else (2, i - n)
        length = self.state.p.l1 if link == 1 else self.state.p.l2
        self.h_probe.title.text = f"Probe displacement: link {link}, s = {length * idx / (n - 1):.3f} m"
        self.refresh(force=True)

    def _on_clear_probe(self, _):
        self.arm.probe_index = None
        self.refresh(force=True)

    def _on_hit(self, _):
        self.k = 0
        if self.mode.value != "Hammer replay":
            self.mode.value = "Hammer replay"
        if not self.play.value:
            self.play.value = True

    def _on_nonlinear(self, _):
        s = self.state
        p, q = s.p, compute.key(s.q)
        _, impulse = self._settings()
        t_end = self.t_rec.value or 2.0
        self.nonlinear.loading = True
        try:
            t, u = compute.nonlinear_hammer(p, q, impulse, t_end)
        except RuntimeError as e:
            self.nl_info.object = f"<span style='color:{COLORS['bad']}'>Simulation failed: {e}</span>"
            return
        finally:
            self.nonlinear.loading = False
        self.nl_src.data = {"t": t, "x": 1e3 * u[0], "y": 1e3 * u[1]}
        self.data["nonlinear_hammer"] = pd.DataFrame({"t [s]": t, "tcp_x [m]": u[0], "tcp_y [m]": u[1]})
        zetas = tuple(float(z) for z in compute.zetas(p, q, s.damping_model, s.zeta))
        _, alpha, _ = compute.hammer(p, q, impulse, zetas, t[-1], len(t))
        u_lin = anim.shape(p, q, alpha)["disp"][-1]
        gap = np.linalg.norm(u - u_lin, axis=0).max()
        peak = np.linalg.norm(u_lin, axis=0).max()
        rel = gap / peak if peak > GAP_TOL else np.nan
        self.nl_info.object = (f"Max gap non-linear − linear at the TCP: <b>{1e3 * gap:.4f} mm</b> "
                               f"({100 * rel:.2f} % of the peak)")
        if s.damping_model == "modal":
            self.nl_info.object += (f"<br><span style='color:{COLORS['warn']}'>Modal damping "
                                    "model: part of the gap comes from the different damping.</span>")

    def set_active(self, active):
        """Called by the page when the tab is shown / hidden: no computation nor animation
        while hidden."""
        self.active = active
        if self._callback is not None:
            if active and self.play.value:
                self._callback.start()
            elif not active:
                self._callback.stop()
        if active and self._dirty:
            self._dirty = False
            self.refresh(force=True)

    # ------------------------------------------------------------------ animation loop

    def _start(self):
        if self._callback is None:
            self._callback = pn.state.add_periodic_callback(self._tick, period=int(1000 / anim.FPS),
                                                            start=self.play.value)

    def _on_play(self, event):
        if self._callback is None:
            return
        if event.new:
            self._callback.start()
        else:
            self._callback.stop()

    def _on_step(self, _):
        if self.play.value:
            self.play.value = False
        self._tick()

    def _tick(self):
        self.k += 1
        self.arm.show(self.k)
        if self.frozen is not None:
            self.cmp.show(self.k)
        if MODE_OPTIONS[self.mode.value] == 4 and self.arm.frames is not None:
            k = self.k % self.arm.frames["n"]
            t = k / (anim.FPS * self.slowmo.value)
            for c in self.cursors:
                c.location = t
            if k % 3 == 0 and self.hammer_data is not None:
                i = min(np.searchsorted(self.hammer_data["t [s]"].to_numpy(), t),
                        len(self.hammer_data) - 1)
                row = self.hammer_data.iloc[i]
                self.live.object = (f"t = {t:.3f} s · TCP x = <b>{row['tcp_x [mm]']:+.3f} mm</b>, "
                                    f"y = <b>{row['tcp_y [mm]']:+.3f} mm</b>")

    # ------------------------------------------------------------------ layout

    def __panel__(self):
        anim_card = pn.Card(
            self.mode, pn.Row(self.scale, self.mult, self.play, self.step), self.n_frames,
            self.ratio, self.phase, self.real_ratio,
            title="Animation", sizing_mode="stretch_width")
        hammer_card = pn.Card(pn.Row(self.hammer_angle, self.impulse, self.t_rec, self.slowmo),
                              pn.Row(self.hit, self.nonlinear), self.live, self.nl_info,
                              title="Hammer blow", sizing_mode="stretch_width")
        disp_card = pn.Card(pn.Row(self.show_ellipse, self.show_commanded), self.exaggeration,
                            pn.Row(self.freeze, self.unfreeze, self.clear_probe),
                            title="Display, comparison & probe", sizing_mode="stretch_width")
        left = pn.Column(self.message, pn.Row(self.arm.pane, self.cmp_box), self.info,
                         anim_card, hammer_card, disp_card, width=640)
        right = pn.Column(pn.pane.Markdown("#### Modes (click a row to animate it)"), self.table,
                          self.readout, pn.pane.Bokeh(self.h_tcp), pn.pane.Bokeh(self.h_modes),
                          self.h_probe_pane, self.h_probe_frf_pane,
                          export_card(self.data, "arm_modes", self.arm),
                          sizing_mode="stretch_width", min_width=420)
        return pn.Row(left, right, sizing_mode="stretch_width")


def arm_tab(state, shared=None):
    return ArmTab(state, shared)
