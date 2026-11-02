"""Tab 'Verification' (prompt par. 5.9): the verification task of the thesis made visible.
Path A (non-linear simulation + FFT) vs path B (linearised modal analysis) at the current pose,
frequency gap vs blow amplitude (slope 2 expected), energy conservation (D = 0), limit cases
k -> infinity vs closed forms, damped poles vs modal damping, MAC between two configurations.
Every computation runs on a button."""
import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, LabelSet, LinearColorMapper
from bokeh.palettes import Blues256
from bokeh.plotting import figure

from n1.metrics import damped_poles, frf_tcp, mac, modal_damping
from n1.modal import locked_joint_frequencies
from n1.spectrum import frf_from_impulse

from .. import compute
from ..style import COLORS
from .base import TabView, hover, run_chain, run_later

TOOLS = "pan,wheel_zoom,box_zoom,reset,save"
BLOW = (0.0, -1.0)                          # 1 N s downwards, as F01 / F12
T_FREQ = 5.0                                # s, record of the FFT check (F01)
T_FRF = 10.0                                # s, record of the path-A FRF (damped)
FRF_F_MAX = 40.0                            # Hz, plotted range of the FRF comparison
IMPULSES = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0)   # N s; below ~5 N s the FFT accuracy (~1e-6) dominates
FIT_FROM = 5.0
K_FACTORS = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6)


def _fig(title, x_label, y_label, **kw):
    kw.setdefault("height", 260)
    return figure(title=title, x_axis_label=x_label, y_axis_label=y_label, tools=TOOLS,
                  sizing_mode="stretch_width", toolbar_location="above", **kw)


def _table(**kw):
    return pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True,
                                layout="fit_data_table", sizing_mode="stretch_width", **kw)


class VerificationTab(TabView):

    def __init__(self, state, **params):
        super().__init__(state, **params)
        self.mac_configs = {}
        w = pn.widgets
        self.btn_ab = w.Button(label="▶ Path A vs path B (current pose)", color="primary", width=280)
        self.btn_amp = w.Button(label="▶ Gap vs blow amplitude", width=220)
        self.btn_energy = w.Button(label="▶ Energy conservation (D = 0)", width=240)
        self.btn_limits = w.Button(label="▶ Limit cases k → ∞", width=200)
        self.btn_a = w.Button(label="Configuration A = current", width=200)
        self.btn_b = w.Button(label="Configuration B = current", width=200)
        self.progress = w.Progress(value=0, max=100, visible=False, sizing_mode="stretch_width")
        self.btn_ab.on_click(self._run_ab)
        self.btn_amp.on_click(self._run_amplitude)
        self.btn_energy.on_click(self._run_energy)
        self.btn_limits.on_click(self._run_limits)
        self.btn_a.on_click(lambda e: self._set_mac("A"))
        self.btn_b.on_click(lambda e: self._set_mac("B"))
        self.ab_table, self.amp_table = _table(), _table()
        self.lim_table, self.pole_table = _table(), _table()
        self.ab_info = pn.pane.HTML(sizing_mode="stretch_width")
        self.amp_info = pn.pane.HTML(sizing_mode="stretch_width")
        self.energy_info = pn.pane.HTML(sizing_mode="stretch_width")
        self.mac_info = pn.pane.HTML(sizing_mode="stretch_width")
        self._build_figures()

    def _build_figures(self):
        self.frf_src = ColumnDataSource({"f": [], "ax": [], "ay": [], "bx": [], "by": []})
        f = _fig("FRF at the TCP for the blow direction: path A (FFT of the non-linear response) "
                 "vs path B (modal)", "frequency [Hz]", "|H| [µm/N]", y_axis_type="log")
        r = f.line("f", "ax", source=self.frf_src, color=COLORS["mode1"], line_width=3, alpha=0.5,
                   legend_label="x, path A")
        f.line("f", "ay", source=self.frf_src, color=COLORS["mode2"], line_width=3, alpha=0.5,
               legend_label="y, path A")
        f.line("f", "bx", source=self.frf_src, color="black", line_dash="dashed", legend_label="x, path B")
        f.line("f", "by", source=self.frf_src, color="grey", line_dash="dashed", legend_label="y, path B")
        hover(f, [r], [("f", "@f{0.00} Hz"), ("A x", "@ax{0.000}"), ("B x", "@bx{0.000}"),
                       ("A y", "@ay{0.000}"), ("B y", "@by{0.000}")])
        self.fig_frf = f

        self.amp_src = ColumnDataSource({"I": [], "g1": [], "g2": [], "guide": []})
        a = _fig("Relative frequency gap path A / path B vs blow amplitude", "impulse [N·s]",
                 "|f_A / f_B − 1| [-]", x_axis_type="log", y_axis_type="log")
        a.line("I", "g1", source=self.amp_src, color=COLORS["mode1"], legend_label="mode 1")
        a.scatter("I", "g1", source=self.amp_src, color=COLORS["mode1"], size=7)
        a.line("I", "g2", source=self.amp_src, color=COLORS["mode2"], legend_label="mode 2")
        a.scatter("I", "g2", source=self.amp_src, color=COLORS["mode2"], size=7)
        a.line("I", "guide", source=self.amp_src, color="black", line_dash="dotted",
               legend_label="slope 2 guide")
        self.fig_amp = a

        self.en_src = ColumnDataSource({"t": [], "drift": []})
        e = _fig("Energy conservation without damping: (H(t) − H(0)) / H(0)", "time [s]", "relative drift [-]")
        e.line("t", "drift", source=self.en_src, color=COLORS["mode1"])
        self.fig_energy = e

        self.lim_src = ColumnDataSource({"factor": [], "g_sh": [], "g_el": []})
        lf = _fig("Limit cases: gap to the closed form vs stiffness factor", "k_i / k_i nominal",
                  "|f1 / f_closed − 1| [-]", x_axis_type="log", y_axis_type="log")
        lf.line("factor", "g_sh", source=self.lim_src, color=COLORS["mode1"], legend_label="k1 → ∞")
        lf.scatter("factor", "g_sh", source=self.lim_src, color=COLORS["mode1"], size=7)
        lf.line("factor", "g_el", source=self.lim_src, color=COLORS["mode2"], legend_label="k2 → ∞")
        lf.scatter("factor", "g_el", source=self.lim_src, color=COLORS["mode2"], size=7)
        self.fig_limits = lf

        self.mac_src = ColumnDataSource({"a": [], "b": [], "v": [], "txt": []})
        self.mac_mapper = LinearColorMapper(palette=Blues256[::-1], low=0, high=1)
        m = figure(title="MAC matrix (A rows, B columns)", x_range=["B mode 1", "B mode 2"],
                   y_range=["A mode 2", "A mode 1"], height=300, width=340, tools="save",
                   toolbar_location="above")
        m.rect("b", "a", 1, 1, source=self.mac_src, fill_color={"field": "v", "transform": self.mac_mapper},
               line_color="white")
        m.add_layout(LabelSet(x="b", y="a", text="txt", source=self.mac_src, text_align="center",
                              text_baseline="middle", text_font_size="14pt"))
        self.fig_mac = m
        for fig in (f, a, lf):
            fig.legend.label_text_font_size = "8pt"
            fig.legend.click_policy = "hide"

    # ------------------------------------------------------------------ helpers

    def _pq(self):
        return self.state.p, compute.key(self.state.q)

    def _busy(self, button, job):
        button.loading = True

        def wrapped():
            try:
                job()
            finally:
                button.loading = False
        run_later(wrapped)

    def _error(self, pane, e):
        pane.object = f"<span style='color:{COLORS['bad']}'>Failed: {e}</span>"

    # ------------------------------------------------------------------ path A vs B

    def _run_ab(self, _=None):
        self._busy(self.btn_ab, self._compute_ab)

    def _compute_ab(self):
        p, q = self._pq()
        try:
            f_b, phi = compute.modes(p, q)
            f_a = compute.fft_frequencies(p, q, BLOW, T_FREQ)
        except (RuntimeError, ValueError) as e:
            self._error(self.ab_info, e)
            return
        df = pd.DataFrame({"mode": [1, 2], "f path B (modal) [Hz]": f_b,
                           "f path A (sim. + FFT) [Hz]": f_a, "relative gap [-]": f_a / f_b - 1})
        self.ab_table.value = df
        self.data["path_A_vs_B"] = df
        txt = (f"Undamped model, blow {abs(BLOW[1]):g} N·s downwards, record {T_FREQ:g} s: "
               f"max relative gap <b>{np.abs(df['relative gap [-]']).max():.2e}</b>.")
        if p.d1 == 0 and p.d2 == 0:
            self.ab_info.object = txt + " FRF comparison skipped: no damping (d1 = d2 = 0)."
            return
        t, u = compute.nonlinear_hammer(p, q, BLOW, T_FRF)
        freqs, H_a = frf_from_impulse(t, u, abs(BLOW[1]))
        keep = (freqs > 0.2) & (freqs <= FRF_F_MAX)
        e_dir = np.array(BLOW) / np.linalg.norm(BLOW)
        z = modal_damping(f_b, phi, p, "joint")              # the simulation uses the joint dampers
        H_b = frf_tcp(np.array(q), p, freqs[keep], z) @ e_dir
        A, B = 1e6 * np.abs(H_a[:, keep]), 1e6 * np.abs(H_b.T)
        self.frf_src.data = {"f": freqs[keep], "ax": A[0], "ay": A[1], "bx": B[0], "by": B[1]}
        self.data["frf_path_A_vs_B"] = pd.DataFrame({"f [Hz]": freqs[keep], "|H_A x| [m/N]": A[0] / 1e6,
                                                     "|H_A y| [m/N]": A[1] / 1e6, "|H_B x| [m/N]": B[0] / 1e6,
                                                     "|H_B y| [m/N]": B[1] / 1e6})
        peak = np.argmax(B[1])
        self.ab_info.object = (txt + f"<br>FRF (damped, joint dampers, record {T_FRF:g} s): at the "
                               f"mode-1 peak path A / path B = {A[1][peak] / B[1][peak]:.4f}."
                               + (f"<br><span style='color:{COLORS['warn']}'>Damping model 'modal': "
                                  "path B uses the joint-damper ζ here, as the simulation.</span>"
                                  if self.state.damping_model == "modal" else ""))

    # ------------------------------------------------------------------ amplitude

    def _run_amplitude(self, _=None):
        p, q = self._pq()
        try:
            f_b = compute.modes(p, q)[0]
        except RuntimeError as e:
            self._error(self.amp_info, e)
            return
        rows = []
        self.btn_amp.disabled = True

        def step(i):
            I = IMPULSES[i]
            try:
                f_a = compute.fft_frequencies(p, q, (0.0, -I), T_FREQ)
                rows.append({"impulse [N s]": I, "gap mode 1 [-]": abs(f_a[0] / f_b[0] - 1),
                             "gap mode 2 [-]": abs(f_a[1] / f_b[1] - 1)})
            except (RuntimeError, ValueError, IndexError):
                pass

        def done():
            self.btn_amp.disabled = False
            if not rows:
                return
            df = pd.DataFrame(rows)
            big = df["impulse [N s]"] >= FIT_FROM
            slopes = [np.polyfit(np.log(df.loc[big, "impulse [N s]"]), np.log(df.loc[big, c]), 1)[0]
                      if big.sum() >= 2 else np.nan for c in ("gap mode 1 [-]", "gap mode 2 [-]")]
            ref = df.iloc[-1]
            guide = ref["gap mode 1 [-]"] * (df["impulse [N s]"] / ref["impulse [N s]"]) ** 2
            self.amp_src.data = {"I": df["impulse [N s]"], "g1": df["gap mode 1 [-]"],
                                 "g2": df["gap mode 2 [-]"], "guide": guide}
            self.amp_table.value = df
            self.data["gap_vs_amplitude"] = df
            self.amp_info.object = (f"Log-log slope for impulses ≥ {FIT_FROM:g} N·s: mode 1 "
                                    f"<b>{slopes[0]:.2f}</b>, mode 2 <b>{slopes[1]:.2f}</b> (2 expected: "
                                    "the frequency shift of the non-linear model grows with the "
                                    "amplitude squared). Below, the FFT accuracy (~1e-6) dominates.")
        run_chain(len(IMPULSES), step, self.progress, done)

    # ------------------------------------------------------------------ energy

    def _run_energy(self, _=None):
        self._busy(self.btn_energy, self._compute_energy)

    def _compute_energy(self):
        p, q = self._pq()
        try:
            t, E = compute.energy_check(p, q, BLOW, T_FREQ)
        except (RuntimeError, ValueError) as e:
            self._error(self.energy_info, e)
            return
        drift = (E - E[0]) / E[0]
        self.en_src.data = {"t": t, "drift": drift}
        self.data["energy_conservation"] = pd.DataFrame({"t [s]": t, "vibration energy [J]": E,
                                                         "relative drift [-]": drift})
        self.energy_info.object = (f"Undamped model (d1 = d2 = 0), blow {abs(BLOW[1]):g} N·s: initial "
                                   f"vibration energy {E[0]:.4e} J, max relative drift "
                                   f"<b>{np.abs(drift).max():.2e}</b> over {t[-1]:.1f} s (DOP853, "
                                   "rtol 1e-10).")

    # ------------------------------------------------------------------ limits

    def _run_limits(self, _=None):
        p, q = self._pq()
        f_sh, f_el = locked_joint_frequencies(np.array(q), p)
        rows = []
        for c in K_FACTORS:
            f1_sh = compute.frequencies_or_nan(p.with_(k1=c * p.k1), q)[0]
            f1_el = compute.frequencies_or_nan(p.with_(k2=c * p.k2), q)[0]
            rows.append({"factor": c, "f1 (k1 × factor) [Hz]": f1_sh, "closed form k1 → ∞ [Hz]": f_sh,
                         "gap k1 [-]": abs(f1_sh / f_sh - 1), "f1 (k2 × factor) [Hz]": f1_el,
                         "closed form k2 → ∞ [Hz]": f_el, "gap k2 [-]": abs(f1_el / f_el - 1)})
        df = pd.DataFrame(rows)
        self.lim_table.value = df
        self.data["limit_cases"] = df
        self.lim_src.data = {"factor": df["factor"], "g_sh": df["gap k1 [-]"], "g_el": df["gap k2 [-]"]}

    # ------------------------------------------------------------------ poles (live)

    def update_heavy(self):
        p, q = self._pq()
        try:
            f, phi = compute.modes(p, q)
        except RuntimeError:
            self.pole_table.value = pd.DataFrame()
            return
        fn, zp, fd = damped_poles(np.array(q), p)
        zm = modal_damping(f, phi, p, "joint")
        df = pd.DataFrame({"mode": [1, 2], "f_n poles [Hz]": fn, "f modal [Hz]": f,
                           "ζ poles [-]": zp, "ζ modal_damping [-]": zm,
                           "f_d poles [Hz]": fd, "ζ relative gap [-]": zm / zp - 1 if np.all(zp > 0)
                           else np.nan})
        self.pole_table.value = df
        self.data["damped_poles"] = df

    # ------------------------------------------------------------------ MAC

    def _set_mac(self, which):
        p, q = self._pq()
        try:
            _, phi = compute.modes(p, q)
        except RuntimeError as e:
            self._error(self.mac_info, e)
            return
        self.mac_configs[which] = {"phi": phi, "label": f"q = ({np.degrees(q[0]):.0f}°, "
                                   f"{np.degrees(q[1]):.0f}°), m_P = {p.m_P:g} kg, k = "
                                   f"({p.k1:.3g}, {p.k2:.3g})"}
        lines = [f"<b>{k}</b>: {v['label']}" for k, v in sorted(self.mac_configs.items())]
        if len(self.mac_configs) == 2:
            M = mac(self.mac_configs["A"]["phi"], self.mac_configs["B"]["phi"])
            a, b, v = [], [], []
            for i in range(2):
                for j in range(2):
                    a.append(f"A mode {i + 1}")
                    b.append(f"B mode {j + 1}")
                    v.append(M[i, j])
            self.mac_src.data = {"a": a, "b": b, "v": v, "txt": [f"{x:.3f}" for x in v]}
            self.data["mac"] = pd.DataFrame(M, index=["A mode 1", "A mode 2"],
                                            columns=["B mode 1", "B mode 2"]).reset_index()
        self.mac_info.object = "<br>".join(lines) + "<br><i>MAC with the identity metric (n1.metrics.mac).</i>"

    # ------------------------------------------------------------------ layout

    def __panel__(self):
        card = lambda title, *items: pn.Card(*items, title=title, sizing_mode="stretch_width")
        return pn.Column(
            pn.pane.Markdown("Path A = full non-linear model integrated in time (DOP853), "
                             "path B = linearised modal analysis. All checks at the current "
                             "parameters and pose; each runs on its button."),
            self.progress,
            card("1. Path A vs path B", self.btn_ab, self.ab_info, self.ab_table, pn.pane.Bokeh(self.fig_frf)),
            pn.Row(card("2. Gap vs blow amplitude", self.btn_amp, self.amp_info, pn.pane.Bokeh(self.fig_amp),
                        self.amp_table),
                   card("3. Energy conservation", self.btn_energy, self.energy_info,
                        pn.pane.Bokeh(self.fig_energy)), sizing_mode="stretch_width"),
            pn.Row(card("4. Limit cases k → ∞ (n1.modal.locked_joint_frequencies)", self.btn_limits,
                        pn.pane.Bokeh(self.fig_limits), self.lim_table),
                   card("5. Damped poles vs modal_damping (joint dampers, live)", self.pole_table),
                   sizing_mode="stretch_width"),
            card("6. MAC between two configurations", pn.Row(self.btn_a, self.btn_b), self.mac_info,
                 pn.pane.Bokeh(self.fig_mac)),
            self.export_card("verification"), sizing_mode="stretch_width")


def verification_tab(state):
    return VerificationTab(state)
