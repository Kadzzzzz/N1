"""Tab 'Motion' (prompt par. 5.8): rest-to-rest point-to-point motion with the full non-linear
model (motion.point_to_point): replay of the arm with the deviation from the rigid arm
amplified, TCP deviation, motor and link angles, residual spectrum, modal contributions to the
residual vibration, f along the motion, residual vibration vs T * f1 (F13)."""
import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import BoxAnnotation, ColumnDataSource, Span
from bokeh.plotting import figure

from n1.metrics import modal_coordinates, tcp_displacement
from n1.modal import tcp_mode_shape
from n1.spectrum import amplitude_spectrum

from .. import animation as anim
from .. import compute
from ..style import COLORS
from .arm import ArmFigure
from .base import TabView, cursor, hover, run_chain, run_later

TOOLS = "pan,wheel_zoom,box_zoom,reset,save"
DEFAULT_A_DEG = (0.0, 30.0)        # motion of F13: q2 30 -> 90 deg in 1 s
DEFAULT_B_DEG = (0.0, 90.0)
DEFAULT_T = 1.0
DEFAULT_T_AFTER = 3.0
DEFAULT_BAND_MM = 0.5
DURATIONS = (0.6, 2.4, 19)         # residual_vs_duration grid of F13 (t_after = 1 s)
F_ALONG_SAMPLES = 61
SLOW_MOTION = [1, 2, 5, 10]


def _fig(title, y_label, **kw):
    kw.setdefault("height", 230)
    return figure(title=title, x_axis_label=kw.pop("x_label", "time [s]"), y_axis_label=y_label,
                  tools=TOOLS, sizing_mode="stretch_width", toolbar_location="above", **kw)


class MotionTab(TabView):

    def __init__(self, state, **params):
        super().__init__(state, **params)
        self.result = None
        self.k = 0
        self._callback = None
        self._result_key = None
        self._build_widgets()
        self._build_figures()
        self.arm = ArmFigure("Motion replay (deviation from the rigid arm amplified)", size=440)
        self.arm.commanded_glyph.visible = self.arm.ellipse_glyph.visible = False
        self.arm.fig.legend.visible = False

    # ------------------------------------------------------------------ widgets & figures

    def _build_widgets(self):
        w = pn.widgets
        self.qA = [w.FloatInput(label=f"start q{i + 1} [deg]", value=v, width=105)
                   for i, v in enumerate(DEFAULT_A_DEG)]
        self.qB = [w.FloatInput(label=f"end q{i + 1} [deg]", value=v, width=105)
                   for i, v in enumerate(DEFAULT_B_DEG)]
        self.a_now = w.Button(label="start = current pose", width=170)
        self.b_now = w.Button(label="end = current pose", width=170)
        self.T = w.FloatInput(label="Duration T [s]", value=DEFAULT_T, start=0.05, width=110)
        self.t_after = w.FloatInput(label="Time after T [s]", value=DEFAULT_T_AFTER, start=0.1, width=110)
        self.kind = w.RadioButtonGroup(options=["septic", "quintic"], value="septic", width=170,
                                       align="end")
        self.band = w.FloatInput(label="Settling band [mm]", value=DEFAULT_BAND_MM, start=0.0, width=120)
        self.run = w.Button(label="▶ Run motion", color="primary", width=140)
        self.amplification = w.FloatSlider(label="Deviation amplification [×]", start=1, end=500,
                                           step=1, value=50, sizing_mode="stretch_width")
        self.slowmo = w.Select(label="Slow motion [×]", options=SLOW_MOTION, value=1, width=110)
        self.play = w.Toggle(label="▶ / ❚❚", value=True, width=70, align="end")
        self.results = pn.pane.HTML(sizing_mode="stretch_width")
        self.status = pn.pane.Alert("Press **Run motion** (full non-linear simulation, ~1 s).",
                                    alert_type="info")
        self.t_min = w.FloatInput(label="T min [s]", value=DURATIONS[0], start=0.05, width=95)
        self.t_max = w.FloatInput(label="T max [s]", value=DURATIONS[1], start=0.1, width=95)
        self.n_T = w.IntInput(label="durations", value=DURATIONS[2], start=2, end=200, width=95)
        self.sweep_btn = w.Button(label="Residual vibration vs T·f1", width=220, align="end")
        self.progress = w.Progress(value=0, max=100, visible=False, sizing_mode="stretch_width")
        self.a_now.on_click(lambda e: self._set_pose(self.qA))
        self.b_now.on_click(lambda e: self._set_pose(self.qB))
        self.run.on_click(self._on_run)
        self.sweep_btn.on_click(self._on_sweep)
        self.amplification.param.watch(lambda e: self._build_frames(), "value")
        self.slowmo.param.watch(lambda e: self._build_frames(), "value")
        self.play.param.watch(self._on_play, "value")

    def _build_figures(self):
        self.dev_src = ColumnDataSource({"t": [], "x": [], "y": [], "n": []})
        d = _fig("TCP deviation from the rigid arm", "[mm]")
        r = d.line("t", "n", source=self.dev_src, color="black", line_width=2, legend_label="|dev|")
        d.line("t", "x", source=self.dev_src, color=COLORS["mode1"], legend_label="x")
        d.line("t", "y", source=self.dev_src, color=COLORS["mode2"], legend_label="y")
        hover(d, [r], [("t", "@t{0.000} s"), ("|dev|", "@n{0.0000} mm")])
        self.after_box = BoxAnnotation(left=0, fill_color=COLORS["accent"], fill_alpha=0.08)
        self.band_span = Span(location=0, dimension="width", line_color=COLORS["warn"], line_dash="dashed")
        d.add_layout(self.after_box)
        d.add_layout(self.band_span)
        self.fig_dev = d

        self.ang_src = ColumnDataSource({k: [] for k in ("t", "q1", "q2", "th1", "th2", "r1", "r2")})
        a = _fig("Link angles q, motor angles θ (dashed), reference q_d (dotted)", "[deg]",
                 x_range=d.x_range)
        for i, c in ((1, COLORS["mode1"]), (2, COLORS["mode2"])):
            a.line("t", f"q{i}", source=self.ang_src, color=c, line_width=2, legend_label=f"q{i}")
            a.line("t", f"th{i}", source=self.ang_src, color=c, line_dash="dashed", legend_label=f"θ{i}")
            a.line("t", f"r{i}", source=self.ang_src, color="black", line_dash="dotted", alpha=0.6)
        self.fig_ang = a

        self.spec_src = ColumnDataSource({"f": [], "x": [], "y": []})
        sp = _fig("Residual spectrum (t ≥ T)", "amplitude [mm]",
                  x_label="frequency [Hz]")
        r = sp.line("f", "x", source=self.spec_src, color=COLORS["mode1"], legend_label="dev x")
        sp.line("f", "y", source=self.spec_src, color=COLORS["mode2"], legend_label="dev y")
        hover(sp, [r], [("f", "@f{0.00} Hz"), ("x", "@x{0.0000} mm"), ("y", "@y{0.0000} mm")])
        self.spec_f = [Span(location=0, dimension="height", line_color=c, line_dash="dotted")
                       for c in (COLORS["mode1"], COLORS["mode2"])]
        for s_ in self.spec_f:
            sp.add_layout(s_)
        self.fig_spec = sp

        self.mod_src = ColumnDataSource({"t": [], "m1": [], "m2": []})
        m = _fig("Modal split of the residual (TCP)", "[mm]")
        m.line("t", "m1", source=self.mod_src, color=COLORS["mode1"], legend_label="mode 1")
        m.line("t", "m2", source=self.mod_src, color=COLORS["mode2"], legend_label="mode 2")
        self.fig_mod = m

        self.fal_src = ColumnDataSource({"t": [], "f1": [], "f2": []})
        fa = _fig("Natural frequencies along the reference path", "f [Hz]", x_range=d.x_range)
        fa.line("t", "f1", source=self.fal_src, color=COLORS["mode1"], line_width=2, legend_label="f1")
        fa.line("t", "f2", source=self.fal_src, color=COLORS["mode2"], line_width=2, legend_label="f2")
        self.fig_fal = fa

        self.res_src = ColumnDataSource({"Tf1": [], "res": [], "T": [], "ts": []})
        self.res_now = ColumnDataSource({"Tf1": [], "res": []})
        rs = _fig("Residual vibration vs motion duration (F13)", "residual [mm]",
                  x_label="T · f1(end pose) [-]", y_axis_type="log", height=280)
        rs.line("Tf1", "res", source=self.res_src, color=COLORS["mode2"])
        r = rs.scatter("Tf1", "res", source=self.res_src, size=7, color=COLORS["mode2"])
        rs.scatter("Tf1", "res", source=self.res_now, marker="star", size=20, color=COLORS["accent"],
                   line_color="black", legend_label="last run")
        hover(rs, [r], [("T", "@T{0.000} s"), ("T·f1", "@Tf1{0.000}"), ("residual", "@res{0.0000} mm"),
                        ("settling", "@ts{0.000} s")])
        self.fig_res = rs
        self.cursors = [cursor(f) for f in (d, a, m, fa)]
        for f in (d, a, sp, m, fa):
            f.legend.label_text_font_size = "8pt"
            f.legend.click_policy = "hide"
            f.legend.location = "top_right"

    # ------------------------------------------------------------------ helpers

    def _set_pose(self, inputs):
        for w, x in zip(inputs, self.state.q):
            w.value = round(float(np.degrees(x)), 2)

    def _inputs(self):
        qA = compute.key(np.radians([w.value or 0.0 for w in self.qA]))
        qB = compute.key(np.radians([w.value or 0.0 for w in self.qB]))
        return (qA, qB, float(self.T.value or DEFAULT_T), float(self.t_after.value or DEFAULT_T_AFTER),
                self.kind.value, 1e-3 * float(self.band.value or 0.0))

    # ------------------------------------------------------------------ run

    def _on_run(self, _=None):
        self.run.loading = True
        self.status.object, self.status.alert_type = "Running the non-linear simulation…", "info"

        def job():
            try:
                self._compute()
            finally:
                self.run.loading = False
        run_later(job)

    def _compute(self):
        s = self.state
        p = s.p
        qA, qB, T, t_after, kind, band = self._inputs()
        try:
            r = compute.motion(p, qA, qB, T, t_after, kind, band)
            fB, phiB = compute.modes(p, qB)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            self.result = None
            self.status.object = f"**Motion failed**: {e}. Check that both poses are stable."
            self.status.alert_type = "danger"
            return
        self.result = r
        self._result_key = (p, qA, qB, T, t_after, kind, band)
        t = r.t
        dev = 1e3 * r.deviation
        nrm = np.linalg.norm(dev, axis=0)
        self.dev_src.data = {"t": t, "x": dev[0], "y": dev[1], "n": nrm}
        self.after_box.left = T
        self.band_span.location = 1e3 * band
        self.ang_src.data = {"t": t, "q1": np.degrees(r.q[0]), "q2": np.degrees(r.q[1]),
                             "th1": np.degrees(r.theta[0]), "th2": np.degrees(r.theta[1]),
                             "r1": np.degrees(r.q_ref[0]), "r2": np.degrees(r.q_ref[1])}
        self.data["motion_time_history"] = r.to_frame()
        after = t >= T
        fs = 1.0 / (t[1] - t[0])
        if after.sum() > 8:
            f_sp, ax = amplitude_spectrum(dev[0, after], fs)
            _, ay = amplitude_spectrum(dev[1, after], fs)
            keep = f_sp <= 5 * fB[1]
            self.spec_src.data = {"f": f_sp[keep], "x": ax[keep], "y": ay[keep]}
            self.data["residual_spectrum"] = pd.DataFrame({"f [Hz]": f_sp[keep], "dev_x [mm]": ax[keep],
                                                           "dev_y [mm]": ay[keep]})
            # residual vibration about the end pose, split on the modes of the end pose
            alpha = r.q[:, after] - np.array(qB)[:, None]
            eta = modal_coordinates(alpha, np.array(qB), p)
            U = tcp_mode_shape(np.array(qB), phiB, p)
            m = [1e3 * (U[:, i] / np.linalg.norm(U[:, i]))
                 @ tcp_displacement(phiB[:, i:i + 1] @ eta[i:i + 1], np.array(qB), p) for i in range(2)]
            self.mod_src.data = {"t": t[after], "m1": m[0], "m2": m[1]}
            self.data["residual_modal"] = pd.DataFrame({"t [s]": t[after], "eta1": eta[0], "eta2": eta[1],
                                                        "mode1_tcp [mm]": m[0], "mode2_tcp [mm]": m[1]})
        for sp, f in zip(self.spec_f, fB):
            sp.location = f
        idx = np.linspace(0, len(t) - 1, F_ALONG_SAMPLES).astype(int)
        fal = np.array([compute.frequencies_or_nan(p, compute.key(r.q_ref[:, i])) for i in idx])
        self.fal_src.data = {"t": t[idx], "f1": fal[:, 0], "f2": fal[:, 1]}
        self.data["f_along_motion"] = pd.DataFrame({"t [s]": t[idx], "f1 [Hz]": fal[:, 0],
                                                    "f2 [Hz]": fal[:, 1]})
        self.res_now.data = {"Tf1": [T * r.f1_end], "res": [1e3 * r.residual]}
        ts = "never (within the record)" if not np.isfinite(r.settling_time) else f"{r.settling_time:.3f} s"
        self.results.object = (
            f"<div style='font-size:0.95em'>Residual vibration (max |dev| for t ≥ T): "
            f"<b>{1e3 * r.residual:.4f} mm</b><br>Settling time to {1e3 * band:g} mm after T: "
            f"<b>{ts}</b><br>f1(end pose) = {r.f1_end:.3f} Hz, <b>T·f1 = {T * r.f1_end:.3f}</b><br>"
            f"Peak |dev| during the motion: {nrm.max():.4f} mm</div>")
        self.status.object = ("Done. Motor command = quasi-static gravity compensation along the path "
                              "(`motion_command`); damping = joint dampers of the current parameters.")
        self.status.alert_type = "success"
        if s.damping_model == "manual" and p.d1 == 0 and p.d2 == 0:
            self.status.object += " **No damping (d = 0): the residual vibration never decays.**"
            self.status.alert_type = "warning"
        self._build_frames()

    def _build_frames(self):
        r = self.result
        if r is None:
            return
        p = self.state.p if self._result_key is None else self._result_key[0]
        step = max(int(round(1.0 / ((r.t[1] - r.t[0]) * anim.FPS * self.slowmo.value))), 1)
        idx = np.arange(0, len(r.t), step)
        q_ref = r.q_ref[:, idx]
        fr = anim.moving_frames(p, q_ref, r.q[:, idx] - q_ref, self.amplification.value)
        fr["t"] = r.t[idx]
        self.arm.set_reach(p.l1 + p.l2)
        self.arm.set_frames(fr, "|dev| [mm]")
        tx, ty = fr["pts_x"][:, -1], fr["pts_y"][:, -1]
        self.arm.trace.data = {"x": tx, "y": ty}
        self.k = 0
        self._show()

    def _show(self):
        fr = self.arm.frames
        if fr is None:
            return
        k = self.k % fr["n"]
        self.arm.show(k)
        self.arm.undeformed.data = {"x": fr["ref_x"][k], "y": fr["ref_y"][k]}
        for c in self.cursors:
            c.location = float(fr["t"][k])

    # ------------------------------------------------------------------ residual vs duration

    def _on_sweep(self, _):
        s = self.state
        p = s.p
        qA, qB, _, _, kind, band = self._inputs()
        lo, hi = float(self.t_min.value or DURATIONS[0]), float(self.t_max.value or DURATIONS[1])
        durations = np.linspace(lo, max(hi, lo + 1e-3), int(self.n_T.value or DURATIONS[2]))
        rows = []
        self.sweep_btn.disabled = True

        def step(i):
            try:
                rows.append(compute.residual_row(p, qA, qB, float(durations[i]), 1.0, kind, band))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                pass
            if rows:
                df = pd.concat(rows, ignore_index=True)
                self.res_src.data = {"Tf1": df["T*f1 [-]"], "res": 1e3 * df["residual [m]"],
                                     "T": df["T [s]"], "ts": df["settling_time [s]"]}
                self.data["residual_vs_duration"] = df

        def done():
            self.sweep_btn.disabled = False
        run_chain(len(durations), step, self.progress, done)

    # ------------------------------------------------------------------ state changes / animation

    def update_live(self):
        if self.result is not None and self._result_key is not None and self._result_key[0] != self.state.p:
            self.status.object = "Parameters changed since the last run: press **Run motion** again."
            self.status.alert_type = "warning"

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
        if self.arm.frames is None:
            return
        self.k += 1
        self._show()

    # ------------------------------------------------------------------ layout

    def __panel__(self):
        setup = pn.Card(
            pn.Row(*self.qA, self.a_now), pn.Row(*self.qB, self.b_now),
            pn.Row(self.T, self.t_after, self.band), pn.Row(self.kind, self.run),
            title="Point-to-point motion", sizing_mode="stretch_width")
        replay = pn.Card(self.amplification, pn.Row(self.slowmo, self.play),
                         title="Replay", sizing_mode="stretch_width")
        sweep = pn.Card(pn.Row(self.t_min, self.t_max, self.n_T, self.sweep_btn), self.progress,
                        pn.pane.Bokeh(self.fig_res), title="Residual vibration vs T·f1",
                        sizing_mode="stretch_width")
        note = pn.pane.Markdown("Grey: rigid arm at the reference q_d(t); coloured: real arm, "
                                "deviation × amplification, colour = true |dev| [mm]; green: TCP path.",
                                styles={"font-size": "0.85em"})
        left = pn.Column(setup, self.status, self.results, self.arm.pane, note, replay,
                         self.export_card("motion", self.arm), width=560)
        right = pn.Column(pn.pane.Bokeh(self.fig_dev), pn.pane.Bokeh(self.fig_ang),
                          pn.Row(pn.pane.Bokeh(self.fig_spec), pn.pane.Bokeh(self.fig_mod),
                                 sizing_mode="stretch_width"),
                          pn.pane.Bokeh(self.fig_fal), sizing_mode="stretch_width")
        return pn.Column(pn.Row(left, right, sizing_mode="stretch_width"), sweep,
                         sizing_mode="stretch_width")


def motion_tab(state):
    return MotionTab(state)
