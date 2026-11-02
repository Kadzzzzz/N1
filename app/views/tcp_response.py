"""Tab 'TCP response' (prompt par. 5.7): receptance at the TCP as a 2 x 2 Bode grid (amplitude
and phase) plus the largest singular value with annotated peaks, operating deflection shape
animated at a chosen frequency (Ansys 'harmonic response'), overlay of frozen FRFs,
|H|max(f, q2) map, compliance ellipses and largest compliance vs q2."""
import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import (ColorBar, ColumnDataSource, Ellipse, LabelSet, LogColorMapper, Span)
from bokeh.palettes import Category10_10, Viridis256
from bokeh.plotting import figure

from n1.dynamics import joint_positions
from n1.metrics import tcp_displacement

from .. import animation as anim
from .. import compute
from ..style import COLORS, Q2_RANGE_DEG
from .arm import ArmFigure, MULTIPLIERS
from .base import TabView, cursor, hover

TOOLS = "pan,wheel_zoom,box_zoom,reset,save"
FRF_RANGE = (0.2, 80.0)          # Hz, as F07
FRF_POINTS = 2000
MAP_POINTS = 400
ELLIPSE_SIZE = 0.12              # largest drawn ellipse semi-axis / reach (as F08)
ENTRIES = (("xx", 0, 0), ("xy", 0, 1), ("yx", 1, 0), ("yy", 1, 1))
FROZEN_COLORS = [c for c in Category10_10 if c not in (COLORS["mode1"], COLORS["mode2"])]


class TcpResponseTab(TabView):

    def __init__(self, state, **params):
        super().__init__(state, **params)
        self.frozen = []                     # list of {"label", "freqs", "H", "sv"}
        self.k = 0
        self._callback = None
        self._build_widgets()
        self._build_frf()
        self._build_bottom()
        self.arm = ArmFigure("Operating deflection shape", size=420)
        self.arm.fig.legend.visible = False
        self._snap(0)                        # start the ODS at the first natural frequency

    # ------------------------------------------------------------------ widgets & figures

    def _build_widgets(self):
        w = pn.widgets
        self.f_min = w.FloatInput(label="f min [Hz]", value=FRF_RANGE[0], start=0.0, width=100)
        self.f_max = w.FloatInput(label="f max [Hz]", value=FRF_RANGE[1], start=0.1, width=100)
        self.freq = w.FloatSlider(label="ODS frequency [Hz]", start=FRF_RANGE[0], end=FRF_RANGE[1],
                                  step=0.01, value=5.0, sizing_mode="stretch_width")
        self.to_f1 = w.Button(label="f1", width=55)
        self.to_f2 = w.Button(label="f2", width=55)
        self.force_angle = w.FloatSlider(label="Force direction [deg from x]", start=-180, end=180,
                                         step=5, value=-90, width=210)
        self.force = w.FloatInput(label="Force amplitude [N]", value=1.0, start=0.0, width=130)
        self.scale = w.RadioButtonGroup(options=["True scale", "Auto"], value="Auto", width=170,
                                        align="end")
        self.mult = w.Select(options={f"×{m:g}": m for m in MULTIPLIERS}, value=1.0, width=70,
                             align="end")
        self.play = w.Toggle(label="▶ / ❚❚", value=True, width=70, align="end")
        self.freeze = w.Button(label="❄ Freeze FRF", width=120)
        self.clear = w.Button(label="Clear frozen", width=110)
        self.info = pn.pane.HTML(sizing_mode="stretch_width")
        for wid in (self.f_min, self.f_max):
            wid.param.watch(self._on_range, "value")
        for wid in (self.freq, self.force_angle, self.force, self.scale, self.mult):
            wid.param.watch(lambda e: self.refresh(), "value")
        self.to_f1.on_click(lambda e: self._snap(0))
        self.to_f2.on_click(lambda e: self._snap(1))
        self.play.param.watch(self._on_play, "value")
        self.freeze.on_click(self._on_freeze)
        self.clear.on_click(self._on_clear)

    def _build_frf(self):
        self.src = ColumnDataSource({k: [] for k in ["f", "sv"] + [f"a{e}" for e, *_ in ENTRIES]
                                     + [f"p{e}" for e, *_ in ENTRIES]})
        self.frozen_src = ColumnDataSource({"xs": [], "ys": [], "color": [], "label": []})
        self.peak_src = ColumnDataSource({"x": [], "y": [], "text": []})
        sv = figure(title="Largest singular value of H: compliance in the worst force direction",
                    x_axis_label="frequency [Hz]", y_axis_label="max |H| [µm/N]", y_axis_type="log",
                    height=260, tools=TOOLS, sizing_mode="stretch_width", toolbar_location="above")
        sv.multi_line("xs", "ys", source=self.frozen_src, color="color", line_dash="dashed",
                      line_width=1.5, legend_field="label")
        r = sv.line("f", "sv", source=self.src, color="black", line_width=2, legend_label="current")
        sv.scatter("x", "y", source=self.peak_src, size=8, color=COLORS["accent"])
        sv.add_layout(LabelSet(x="x", y="y", text="text", source=self.peak_src, x_offset=8, y_offset=-16,
                               text_font_size="9pt", background_fill_color="white",
                               background_fill_alpha=0.7))
        hover(sv, [r], [("f", "@f{0.000} Hz"), ("max |H|", "@sv{0.000} µm/N")])
        sv.legend.label_text_font_size = "8pt"
        sv.legend.location = "top_right"
        self.fig_sv = sv
        self.cursors = [cursor(sv)]
        self.bode = []
        x_range = sv.x_range
        for e, i, j in ENTRIES:
            a = figure(title=f"|H_{e}| [µm/N]", y_axis_type="log", height=170, tools=TOOLS,
                       x_range=x_range, sizing_mode="stretch_width", toolbar_location=None)
            ra = a.line("f", f"a{e}", source=self.src, color=COLORS["mode1"], line_width=1.8)
            hover(a, [ra], [("f", "@f{0.000} Hz"), (f"|H_{e}|", f"@a{e}{{0.000}} µm/N"),
                            ("phase", f"@p{e}{{0.0}}°")])
            ph = figure(title=f"phase H_{e} [deg]", height=150, tools=TOOLS, x_range=x_range,
                        y_range=(-185, 185), x_axis_label="frequency [Hz]",
                        sizing_mode="stretch_width", toolbar_location=None)
            ph.line("f", f"p{e}", source=self.src, color=COLORS["mode2"], line_width=1.5)
            ph.yaxis.ticker = [-180, 0, 180]
            self.cursors += [cursor(a), cursor(ph)]
            self.bode.append(pn.Column(pn.pane.Bokeh(a), pn.pane.Bokeh(ph), sizing_mode="stretch_width"))

    def _build_bottom(self):
        self.map_mapper = LogColorMapper(palette=Viridis256, low=1, high=10)
        self.map_src = ColumnDataSource({"image": [], "x": [], "y": [], "dw": [], "dh": []})
        m = figure(title="|H|max(f, q2) [µm/N] (on release)",
                   x_axis_label="frequency [Hz]", y_axis_label="elbow angle q2 [deg]", height=360,
                   tools=TOOLS, sizing_mode="stretch_width", toolbar_location="above",
                   y_range=Q2_RANGE_DEG)
        m.image(image="image", x="x", y="y", dw="dw", dh="dh", source=self.map_src,
                color_mapper=self.map_mapper)
        m.add_layout(ColorBar(color_mapper=self.map_mapper, title="µm/N", width=12), "right")
        self.map_q2 = Span(location=0, dimension="width", line_color="white", line_width=1.5,
                           line_dash="dashed")
        m.add_layout(self.map_q2)
        self.map_f = cursor(m, "white")
        self.fig_map = m
        self.map_pane = pn.Column(pn.pane.Bokeh(m), sizing_mode="stretch_width")

        self.ell_src = ColumnDataSource({"x": [], "y": [], "w": [], "h": [], "a": [], "color": [],
                                         "cmax": [], "cmin": [], "pose": []})
        self.ell_arms = ColumnDataSource({"xs": [], "ys": [], "color": [], "width": []})
        e = figure(title="Compliance ellipses", x_axis_label="x [m] (green: current pose)",
                   y_axis_label="y [m]", match_aspect=True, height=360, tools=TOOLS + ",hover",
                   sizing_mode="stretch_width", toolbar_location="above",
                   tooltips=[("pose", "@pose"), ("C max", "@cmax{0.00} µm/N"),
                             ("C min", "@cmin{0.00} µm/N")])
        e.multi_line("xs", "ys", source=self.ell_arms, color="color", line_width="width")
        e.add_glyph(self.ell_src, Ellipse(x="x", y="y", width="w", height="h", angle="a",
                                          fill_color="color", fill_alpha=0.3, line_color="color"))
        self.fig_ell = e

        self.c_src = ColumnDataSource({"q2": [], "cmax": [], "cmin": []})
        c = figure(title="Static compliance at the TCP vs q2", x_axis_label="elbow angle q2 [deg]",
                   y_axis_label="compliance [µm/N]", height=360, tools=TOOLS,
                   sizing_mode="stretch_width", toolbar_location="above", x_range=Q2_RANGE_DEG)
        r1 = c.line("q2", "cmax", source=self.c_src, color=COLORS["mode1"], line_width=2.5,
                    legend_label="C max (most compliant direction)")
        r2 = c.line("q2", "cmin", source=self.c_src, color=COLORS["mode2"], line_width=2,
                    line_dash="dashed", legend_label="C min")
        hover(c, [r1, r2], [("q2", "@q2{0.0} deg"), ("C max", "@cmax{0.00} µm/N"),
                            ("C min", "@cmin{0.00} µm/N")])
        c.legend.label_text_font_size = "8pt"
        c.legend.location = "top_left"
        self.fig_c = c
        self.cur_c = cursor(c)

    # ------------------------------------------------------------------ helpers

    def _range(self):
        lo = float(self.f_min.value or 0.0)
        hi = float(self.f_max.value or FRF_RANGE[1])
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    def _zetas(self, p, q):
        s = self.state
        return tuple(float(z) for z in compute.zetas(p, q, s.damping_model, s.zeta))

    def _force(self):
        a = np.radians(self.force_angle.value)
        return (self.force.value or 0.0) * np.array([np.cos(a), np.sin(a)])

    def _on_range(self, _):
        lo, hi = self._range()
        self.freq.param.update(start=lo, end=hi, value=min(max(self.freq.value, lo), hi))
        self.refresh(force=True)

    def _snap(self, r):
        s = self.state
        f = compute.frequencies_or_nan(s.p, compute.key(s.q))[r]
        if np.isfinite(f):
            lo, hi = self._range()
            self.freq.value = float(min(max(f, lo), hi))

    # ------------------------------------------------------------------ updates

    def update_live(self):
        s = self.state
        p, q = s.p, compute.key(s.q)
        for c in self.cursors + [self.map_f]:
            c.location = self.freq.value
        self.map_q2.location = float(np.degrees(q[1]))
        self.cur_c.location = float(np.degrees(q[1]))
        self.arm.set_reach(p.l1 + p.l2)
        geom0 = anim.shape(p, q, None)
        self.arm.undeformed.data = {"x": geom0["xy"][:, 0], "y": geom0["xy"][:, 1]}
        self.arm.commanded_glyph.visible = self.arm.ellipse_glyph.visible = False
        try:
            zetas = self._zetas(p, q)
        except RuntimeError:
            self.arm.clear("unstable: the arm buckles")
            self.info.object = f"<span style='color:{COLORS['bad']}'>Unstable configuration.</span>"
            return
        force = self._force()
        alpha = compute.ods(p, q, self.freq.value, force, zetas)            # complex (2,)
        u = tcp_displacement(alpha, np.array(q), p)                         # complex (2,) [m]
        n = anim.FPS
        th = 2 * np.pi * np.arange(n) / n
        frames_alpha = np.real(alpha[:, None] * np.exp(1j * th)[None, :])   # Re(alpha e^{i w t})
        geom = anim.shape(p, q, frames_alpha)
        if self.scale.value == "True scale":
            scale, unit, label = 1.0, 1e3, "|u| [mm]"
        else:
            scale = anim.auto_scale(frames_alpha, self.mult.value)
            peak = np.linalg.norm(geom["disp"], axis=1).max()
            unit, label = (1.0 / peak if peak > 0 else 1.0), "|u| [normalised]"
        fr = anim.frames(geom, scale, unit)
        self.arm.set_frames(fr, label)
        tcp = geom0["xy"][-1]
        tx, ty = fr["pts_x"][:, -1], fr["pts_y"][:, -1]
        self.arm.trace.data = {"x": np.r_[tx, tx[:1]], "y": np.r_[ty, ty[:1]]}
        d = force / np.linalg.norm(force) * 0.15 * (p.l1 + p.l2) if np.linalg.norm(force) > 0 else None
        if d is not None:
            self.arm.hammer_arrow.update(x_start=tcp[0] - d[0], y_start=tcp[1] - d[1],
                                         x_end=tcp[0], y_end=tcp[1], visible=True)
        self.arm.show(self.k)
        f = compute.modes(p, q)[0]
        self.data["ods"] = pd.DataFrame({
            "quantity": ["alpha1 [rad]", "alpha2 [rad]", "u_x TCP [m]", "u_y TCP [m]"],
            "real": [alpha[0].real, alpha[1].real, u[0].real, u[1].real],
            "imag": [alpha[0].imag, alpha[1].imag, u[0].imag, u[1].imag],
            "amplitude": np.abs([alpha[0], alpha[1], u[0], u[1]]),
            "phase_deg": np.degrees(np.angle([alpha[0], alpha[1], u[0], u[1]]))})
        scale_txt = ("<b>True scale</b> (×1)" if self.scale.value == "True scale"
                     else f"<b>Auto ×{self.mult.value:g}</b>: drawn ×{scale:.3g}")
        self.info.object = (
            f"<div style='font-size:0.9em'>Harmonic force {self.force.value:g} N at "
            f"{self.force_angle.value:g}° and <b>{self.freq.value:.3f} Hz</b> "
            f"(f1 = {f[0]:.3f}, f2 = {f[1]:.3f} Hz).<br>"
            f"TCP amplitude: x <b>{1e3 * abs(u[0]):.4f} mm</b> ({np.degrees(np.angle(u[0])):.0f}°), "
            f"y <b>{1e3 * abs(u[1]):.4f} mm</b> ({np.degrees(np.angle(u[1])):.0f}°); phases "
            f"relative to the force.<br>{scale_txt}; shown at {anim.FPS / n:.0f} Hz on screen.</div>")

    def update_heavy(self):
        s = self.state
        p, q = s.p, compute.key(s.q)
        lo, hi = self._range()
        try:
            zetas = self._zetas(p, q)
        except RuntimeError:
            self.src.data = {k: [] for k in self.src.data}
            self.peak_src.data = {"x": [], "y": [], "text": []}
            zetas = None
        if zetas is not None:
            freqs, H, sv = compute.frf(p, q, lo, hi, FRF_POINTS, zetas)
            data = {"f": freqs, "sv": 1e6 * sv}
            table = {"f [Hz]": freqs, "max_sv [m/N]": sv}
            for e, i, j in ENTRIES:
                data[f"a{e}"] = 1e6 * np.abs(H[:, i, j])
                data[f"p{e}"] = np.degrees(np.angle(H[:, i, j]))
                table[f"|H_{e}| [m/N]"] = np.abs(H[:, i, j])
                table[f"phase_H_{e} [deg]"] = data[f"p{e}"]
            self.src.data = data
            self.data["frf_tcp"] = pd.DataFrame(table)
            f = compute.modes(p, q)[0]
            peaks = [(fr, np.interp(fr, freqs, data["sv"]), f"mode {r + 1}: {fr:.3f} Hz")
                     for r, fr in enumerate(f) if lo <= fr <= hi]
            self.peak_src.data = {"x": [x for x, _, _ in peaks], "y": [y for _, y, _ in peaks],
                                  "text": [t for _, _, t in peaks]}
        self._update_frozen()
        self._update_ellipses(p, q)
        d = compute.q2_sweep(p, float(q[0]))
        self.c_src.data = {"q2": d["q2_deg"], "cmax": 1e6 * d.get("C_max", np.nan * d["q2_deg"]),
                           "cmin": 1e6 * d.get("C_min", np.nan * d["q2_deg"])}
        self.data["compliance_vs_q2"] = d[["q1_deg", "q2_deg"] + [c for c in ("C_max", "C_min",
                                                                              "C_angle_deg") if c in d]]

    def _update_ellipses(self, p, q):
        poses = tuple(tuple(np.radians(x)) for x in compute.ELLIPSE_POSES_DEG) + (q,)
        df = compute.compliance_ellipses(p, poses)
        self.data["compliance_ellipses"] = df
        cmax = df["C_max [m/N]"].max()
        if not np.isfinite(cmax):
            self.ell_src.data = {k: [] for k in self.ell_src.data}
            return
        k = ELLIPSE_SIZE * (p.l1 + p.l2) / cmax
        colors = [COLORS["mode1"]] * (len(df) - 1) + [COLORS["accent"]]
        self.ell_src.data = {"x": df["x [m]"], "y": df["y [m]"], "w": 2 * k * df["C_max [m/N]"],
                             "h": 2 * k * df["C_min [m/N]"], "a": df["angle [rad]"], "color": colors,
                             "cmax": 1e6 * df["C_max [m/N]"], "cmin": 1e6 * df["C_min [m/N]"],
                             "pose": [f"({a:.0f}°, {b:.0f}°)" for a, b in zip(df.q1_deg, df.q2_deg)]}
        arms = [joint_positions(np.array(x), p) for x in poses]
        self.ell_arms.data = {"xs": [a[:, 0] for a in arms], "ys": [a[:, 1] for a in arms],
                              "color": [COLORS["undeformed"]] * (len(arms) - 1) + ["black"],
                              "width": [1.5] * (len(arms) - 1) + [3]}
        self.fig_ell.title.text = f"Compliance ellipses (0.1 m = {1e6 * 0.1 / k:.1f} µm/N)"

    def _update_frozen(self):
        xs, ys, colors, labels = [], [], [], []
        for i, fz in enumerate(self.frozen):
            xs.append(fz["freqs"])
            ys.append(1e6 * fz["sv"])
            colors.append(FROZEN_COLORS[i % len(FROZEN_COLORS)])
            labels.append(fz["label"])
        self.frozen_src.data = {"xs": xs, "ys": ys, "color": colors, "label": labels}

    def update_committed(self):
        s = self.state
        lo, hi = self._range()
        q2s, freqs, M = compute.frf_map(s.p, float(s.q[0]), lo, hi, MAP_POINTS, s.damping_model, s.zeta)
        finite = M[np.isfinite(M)]
        if finite.size == 0:
            return
        img = 1e6 * M
        self.map_mapper.update(low=float(np.nanmin(img)), high=float(np.nanmax(img)))
        step = q2s[1] - q2s[0]
        self.map_src.data = {"image": [img], "x": [freqs[0]], "y": [q2s[0] - step / 2],
                             "dw": [freqs[-1] - freqs[0]], "dh": [q2s[-1] - q2s[0] + step]}
        self.fig_map.x_range.update(start=freqs[0], end=freqs[-1])
        Q2, F = np.meshgrid(q2s, freqs, indexing="ij")
        self.data["frf_map"] = pd.DataFrame({"q2_deg": Q2.ravel(), "f [Hz]": F.ravel(),
                                             "max_sv [m/N]": M.ravel()})

    def loading_panes(self):
        return [self.map_pane]

    # ------------------------------------------------------------------ frozen FRFs

    def _on_freeze(self, _):
        s = self.state
        p, q = s.p, compute.key(s.q)
        try:
            zetas = self._zetas(p, q)
        except RuntimeError:
            return
        lo, hi = self._range()
        freqs, H, sv = compute.frf(p, q, lo, hi, FRF_POINTS, zetas)
        label = (f"frozen {len(self.frozen) + 1}: q = ({np.degrees(q[0]):.0f}°, "
                 f"{np.degrees(q[1]):.0f}°), m_P = {p.m_P:g} kg")
        self.frozen.append({"label": label, "freqs": freqs, "H": H, "sv": sv})
        self.data["frf_frozen"] = pd.concat(
            [pd.DataFrame({"configuration": fz["label"], "f [Hz]": fz["freqs"],
                           "max_sv [m/N]": fz["sv"]}) for fz in self.frozen])
        self._update_frozen()

    def _on_clear(self, _):
        self.frozen = []
        self.data.pop("frf_frozen", None)
        self._update_frozen()

    # ------------------------------------------------------------------ animation

    def set_active(self, active):
        doc = pn.state.curdoc
        if active and self._callback is None and doc is not None and doc.session_context is not None:
            self._callback = pn.state.add_periodic_callback(self._tick, period=int(1000 / anim.FPS),
                                                            start=False)
        if self._callback is not None:
            if active and self.play.value:
                self._callback.start()
            else:
                self._callback.stop()
        super().set_active(active)

    def _on_play(self, event):
        if self._callback is not None:
            if event.new and self.active:
                self._callback.start()
            else:
                self._callback.stop()

    def _tick(self):
        self.k += 1
        self.arm.show(self.k)

    # ------------------------------------------------------------------ layout

    def __panel__(self):
        controls = pn.Card(
            pn.Row(self.f_min, self.f_max, self.freeze, self.clear),
            pn.Row(self.freq, self.to_f1, self.to_f2),
            pn.Row(self.force_angle, self.force),
            pn.Row(self.scale, self.mult, self.play),
            title="Harmonic response", sizing_mode="stretch_width")
        left = pn.Column(controls, self.arm.pane, self.info,
                         self.export_card("tcp_response", self.arm), width=560)
        right = pn.Column(pn.pane.Bokeh(self.fig_sv),
                          pn.Row(*self.bode[:2], sizing_mode="stretch_width"),
                          pn.Row(*self.bode[2:], sizing_mode="stretch_width"),
                          sizing_mode="stretch_width")
        return pn.Column(
            pn.Row(left, right, sizing_mode="stretch_width"),
            pn.Row(self.map_pane, pn.pane.Bokeh(self.fig_ell), pn.pane.Bokeh(self.fig_c),
                   sizing_mode="stretch_width"),
            sizing_mode="stretch_width")


def tcp_response_tab(state):
    return TcpResponseTab(state)
