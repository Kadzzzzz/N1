"""Tab 'Stiffness & mass' (prompt par. 5.6): f vs a factor on (k1, k2) (log-log, slope 1/2
guide), f vs k2 alone with the shoulder energy share, map f1(k1, k2), f vs link mass factor
(published lightweighting factors) and vs payload, tornado chart, normalised sensitivities."""
import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, FactorRange, Label, NumberFormatter, Span
from bokeh.palettes import viridis
from bokeh.plotting import figure
from bokeh.plotting.contour import contour_data

from n1.params import ArmParams

from .. import compute
from ..style import COLORS, FIELDS, LINK_MASS_MARKERS, LINK_MASS_RANGE
from .base import TabView, cursor, hover

TOOLS = "pan,wheel_zoom,box_zoom,reset,save"
N_LEVELS = 21
TORNADO_DEFAULT = ["k1", "k2", "m1", "m2", "lc1", "lc2", "Ic1", "Ic2", "l1", "l2", "m_P"]   # F11
# parameters that change the undamped frequencies (dampers do not)
INFLUENCE_FIELDS = [f for f in ArmParams.field_names() if f not in ("name", "d1", "d2")]


def _fig(title, x_label, y_label, **kw):
    kw.setdefault("height", 280)
    return figure(title=title, x_axis_label=x_label, y_axis_label=y_label, tools=TOOLS,
                  sizing_mode="stretch_width", toolbar_location="above", **kw)


def _two_modes(fig, src, x):
    r1 = fig.line(x, "f1", source=src, color=COLORS["mode1"], line_width=2.5, legend_label="mode 1")
    r2 = fig.line(x, "f2", source=src, color=COLORS["mode2"], line_width=2.5, legend_label="mode 2")
    fig.legend.label_text_font_size = "8pt"
    fig.legend.click_policy = "hide"
    return r1, r2


class StiffnessMassTab(TabView):

    def __init__(self, state, **params):
        super().__init__(state, **params)
        self._build_stiffness()
        self._build_map()
        self._build_mass()
        self._build_tornado()

    # ------------------------------------------------------------------ figures

    def _build_stiffness(self):
        self.ks_src = ColumnDataSource({"lam": [], "f1": [], "f2": [], "guide": []})
        f = _fig("f ∝ √k: both stiffnesses × factor", "k / k_current (both joints)", "f [Hz]",
                 x_axis_type="log", y_axis_type="log")
        r1, r2 = _two_modes(f, self.ks_src, "lam")
        f.line("lam", "guide", source=self.ks_src, color="black", line_dash="dotted",
               legend_label="slope ½ guide")
        hover(f, [r1, r2], [("factor", "@lam{0.000}"), ("f1", "@f1{0.000} Hz"), ("f2", "@f2{0.000} Hz")])
        f.legend.location = "top_left"
        self.fig_ks = f
        self.cur_ks = cursor(f)
        self.cur_ks.location = 1.0

        self.k2_src = ColumnDataSource({"k2": [], "f1": [], "f2": [], "e11": [], "e12": []})
        g = _fig("Elbow stiffness alone (k1 fixed)", "k2 [N·m/rad]", "f [Hz]", x_axis_type="log")
        r1, r2 = _two_modes(g, self.k2_src, "k2")
        hover(g, [r1, r2], [("k2", "@k2{0.0a} N m/rad"), ("f1", "@f1{0.000} Hz"), ("f2", "@f2{0.000} Hz")])
        g.legend.location = "top_left"
        h = _fig("Mode 1 changes nature: shoulder share of the strain energy", "k2 [N·m/rad]",
                 "shoulder share [-]", x_axis_type="log", x_range=g.x_range, y_range=(0, 1), height=200)
        h.line("k2", "e11", source=self.k2_src, color=COLORS["mode1"], line_width=2.5, legend_label="mode 1")
        h.line("k2", "e12", source=self.k2_src, color=COLORS["mode2"], line_width=2.5, legend_label="mode 2")
        h.legend.label_text_font_size = "8pt"
        self.fig_k2, self.fig_e = g, h
        self.cur_k2 = [cursor(g), cursor(h)]

    def _build_map(self):
        self.map_now = ColumnDataSource({"k1": [], "k2": []})
        f = figure(title="f1 [Hz] over (k1, k2) — computed when a slider is released",
                   x_axis_label="k1 shoulder [N·m/rad]", y_axis_label="k2 elbow [N·m/rad]",
                   x_axis_type="log", y_axis_type="log", tools=TOOLS, height=420,
                   sizing_mode="stretch_width", toolbar_location="above")
        f.scatter("k1", "k2", source=self.map_now, marker="star", size=22, color=COLORS["accent"],
                  line_color="black", legend_label="current")
        f.legend.label_text_font_size = "8pt"
        self.fig_map = f
        # loading indicator on a wrapping layout: changing it on a Bokeh pane in a live session fails
        self.map_pane = pn.Column(pn.pane.Bokeh(f), sizing_mode="stretch_width")
        self.contour = None

    def _build_mass(self):
        self.lm_src = ColumnDataSource({"lam": [], "f1": [], "f2": []})
        f = _fig("Lighter links at fixed joint stiffness", "link mass factor (same geometry, k fixed)",
                 "f [Hz]", x_range=(LINK_MASS_RANGE[0] - 0.02, LINK_MASS_RANGE[1] + 0.02))
        r1, r2 = _two_modes(f, self.lm_src, "lam")
        hover(f, [r1, r2], [("factor", "@lam{0.00}"), ("f1", "@f1{0.000} Hz"), ("f2", "@f2{0.000} Hz")])
        for x, name in LINK_MASS_MARKERS:
            f.add_layout(Span(location=x, dimension="height", line_color=COLORS["undeformed"],
                              line_dash="dotted"))
            f.add_layout(Label(x=x, y=5, y_units="screen", text=name, angle=np.pi / 2,
                               text_font_size="7pt", text_color="#666666", x_offset=-3))
        f.legend.location = "top_right"
        self.fig_lm = f
        self.cur_lm = cursor(f)

        self.mp_src = ColumnDataSource({"m_P": [], "f1": [], "f2": []})
        g = _fig("Payload", "payload m_P [kg]", "f [Hz]")
        r1, r2 = _two_modes(g, self.mp_src, "m_P")
        hover(g, [r1, r2], [("m_P", "@m_P{0.0} kg"), ("f1", "@f1{0.000} Hz"), ("f2", "@f2{0.000} Hz")])
        g.legend.location = "top_right"
        self.fig_mp = g
        self.cur_mp = cursor(g)

    def _build_tornado(self):
        # explicit labels: 'Ic1' and 'lc1' look alike in sans-serif fonts
        self.t_names = pn.widgets.CheckBoxGroup(options={FIELDS[n].label: n for n in INFLUENCE_FIELDS},
                                                value=TORNADO_DEFAULT, inline=False, width=190)
        self.t_spread = pn.widgets.FloatInput(label="Spread [± %]", value=20.0, start=1.0, end=90.0,
                                              width=110)
        self.t_mode = pn.widgets.RadioButtonGroup(options=["f1", "f2"], value="f1", width=110,
                                                  align="end")
        for w in (self.t_names, self.t_spread, self.t_mode):
            w.param.watch(lambda e: self.refresh(force=True), "value")
        self.t_src = ColumnDataSource({"name": [], "low": [], "high": [], "f_low": [], "f_high": []})
        f = figure(title="Which parameter matters?", y_range=FactorRange(), height=380,
                   x_axis_label="change of f [%]", tools="save,hover", sizing_mode="stretch_width",
                   toolbar_location="above",
                   tooltips=[("parameter", "@name"), ("−", "@low{0.00} % (@f_low{0.000} Hz)"),
                             ("+", "@high{0.00} % (@f_high{0.000} Hz)")])
        f.hbar(y="name", left=0, right="low", height=0.7, source=self.t_src, color=COLORS["mode2"],
               alpha=0.75, legend_label="−spread")
        f.hbar(y="name", left=0, right="high", height=0.7, source=self.t_src, color=COLORS["mode1"],
               alpha=0.75, legend_label="+spread")
        f.add_layout(Span(location=0, dimension="height", line_color="black", line_width=1))
        f.legend.label_text_font_size = "8pt"
        f.legend.location = "bottom_right"
        self.fig_t = f
        self.sens = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True,
                                         layout="fit_data_table", height=380,
                                         formatters={"S_f1 [-]": NumberFormatter(format="0.0000"),
                                                     "S_f2 [-]": NumberFormatter(format="0.0000")})

    # ------------------------------------------------------------------ updates

    def update_live(self):
        s = self.state
        p = s.p
        self.cur_k2[0].location = self.cur_k2[1].location = p.k2
        self.cur_lm.location = s.link_mass_factor
        self.cur_mp.location = p.m_P
        self.map_now.data = {"k1": [p.k1], "k2": [p.k2]}

    def update_heavy(self):
        s = self.state
        p, q = s.p, compute.key(s.q)
        ks = compute.stiffness_scale_curve(p, q)
        f_nom = compute.frequencies_or_nan(p, q)[0]
        guide = f_nom * np.sqrt(ks["k_factor [-]"].to_numpy())      # display guide of slope 1/2
        self.ks_src.data = {"lam": ks["k_factor [-]"], "f1": ks["f1 [Hz]"], "f2": ks["f2 [Hz]"],
                            "guide": guide}
        self.data["f_vs_k_factor"] = ks
        k2 = compute.k2_curve(p, q)
        self.k2_src.data = {"k2": k2["k2 [N m/rad]"], "f1": k2["f1 [Hz]"], "f2": k2["f2 [Hz]"],
                            "e11": k2["e11 [-]"], "e12": k2["e12 [-]"]}
        self.data["f_vs_k2"] = k2
        lm = compute.link_mass_curve(s.base, q)       # base = parameters before scale_link_mass
        self.lm_src.data = {"lam": lm["link_mass_factor [-]"], "f1": lm["f1 [Hz]"], "f2": lm["f2 [Hz]"]}
        self.data["f_vs_link_mass"] = lm
        mp = compute.payload_curve(p, q)
        self.mp_src.data = {"m_P": mp["m_P [kg]"], "f1": mp["f1 [Hz]"], "f2": mp["f2 [Hz]"]}
        self.data["f_vs_payload"] = mp
        self._update_tornado(p, q)
        sens = compute.sensitivity_table(p, q, tuple(INFLUENCE_FIELDS))
        self.sens.value = sens.assign(parameter=[FIELDS[n].label for n in sens["parameter"]])
        self.data["sensitivities"] = sens

    def _update_tornado(self, p, q):
        names = tuple(n for n in INFLUENCE_FIELDS if n in self.t_names.value)
        mode = 1 if self.t_mode.value == "f1" else 2
        spread = (self.t_spread.value or 20.0) / 100
        if not names or not np.isfinite(compute.frequencies_or_nan(p, q)[0]):
            self.t_src.data = {k: [] for k in self.t_src.data}
            return
        t = compute.tornado_table(p, q, names, spread, mode)
        self.data["tornado"] = t
        order = t["parameter"].tolist()[::-1]                     # largest effect on top
        labels = [FIELDS[n].label for n in order]
        self.fig_t.y_range.factors = labels
        d = t.set_index("parameter").loc[order]
        self.t_src.data = {"name": labels, "low": 100 * d["rel_low"], "high": 100 * d["rel_high"],
                           "f_low": d["f_low"], "f_high": d["f_high"]}
        self.fig_t.title.text = (f"Which parameter matters for f{mode}? (± {100 * spread:g} %, "
                                 f"f{mode} = {t['f_nominal'].iloc[0]:.3f} Hz)")

    def update_committed(self):
        s = self.state
        k, F, df = compute.stiffness_map(s.p, compute.key(s.q))
        self.data["map_f1_k1_k2"] = df
        if not np.isfinite(F).any():
            return
        levels = np.geomspace(np.nanmin(F), np.nanmax(F), N_LEVELS)    # f ~ sqrt(k): log spacing
        K1, K2 = np.meshgrid(k, k)
        Z = np.ma.masked_invalid(F)
        if self.contour is None:
            r = self.fig_map.contour(K1, K2, Z, levels, fill_color=viridis(N_LEVELS - 1),
                                     line_color="white", line_width=0.5, line_alpha=0.7)
            self.fig_map.renderers.insert(0, self.fig_map.renderers.pop())
            bar = r.construct_color_bar(title="f1 [Hz]", width=12)
            self.fig_map.add_layout(bar, "right")
            self.contour = (r, bar)
        else:
            r, bar = self.contour
            r.set_data(contour_data(K1, K2, Z, levels))
            r.levels = list(levels)
            bar.levels = list(levels)

    def loading_panes(self):
        return [self.map_pane]

    # ------------------------------------------------------------------ layout

    def __panel__(self):
        return pn.Column(
            pn.Row(pn.pane.Bokeh(self.fig_ks), pn.Column(pn.pane.Bokeh(self.fig_k2), pn.pane.Bokeh(self.fig_e),
                                                         sizing_mode="stretch_width"),
                   sizing_mode="stretch_width"),
            pn.Row(self.map_pane, pn.Column(pn.pane.Bokeh(self.fig_lm), pn.pane.Bokeh(self.fig_mp),
                                            sizing_mode="stretch_width"),
                   sizing_mode="stretch_width"),
            pn.pane.Markdown("#### Parameter influence"),
            pn.Row(pn.Column(self.t_spread, self.t_mode, self.t_names, width=200),
                   pn.pane.Bokeh(self.fig_t, sizing_mode="stretch_width"),
                   pn.Column(pn.pane.Markdown("Normalised sensitivities (x/f)·∂f/∂x "
                                              "(NaN: parameter equal to zero)"), self.sens),
                   sizing_mode="stretch_width"),
            self.export_card("stiffness_mass"), sizing_mode="stretch_width")


def stiffness_mass_tab(state):
    return StiffnessMassTab(state)
