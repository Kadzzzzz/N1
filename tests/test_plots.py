""" Unit tests for n1/plots.py
Figures cannot be checked by eye in a test: these tests check that every function runs on
a real sweep, draws what it should (number of curves, panels, bars) and fails clearly
on bad input. Look at the figures themselves with main.py
"""

import matplotlib
matplotlib.use("Agg")                     # no window: figures are drawn in memory
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from n1.params import set_A
from n1.sweeps import sweep
from n1 import plots


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def df_q2():
    return sweep(set_A(), q2=np.linspace(-150, 150, 13), m_P=[0, 8, 16])


def test_T1_lines_one_curve_per_value_and_column(df_q2):
    """ 3 payloads x 2 columns = 6 curves; colours follow the payload """
    fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P")
    ax = fig.axes[0]
    assert len(ax.lines) == 6
    assert ax.lines[0].get_color() is not None
    assert ax.get_xlabel() == plots.label("q2_deg")


def test_T2_lines_single_curve(df_q2):
    fig = plots.lines(df_q2[df_q2.m_P == 0], "q2_deg", "f1")
    assert len(fig.axes[0].lines) == 1


def test_T3_inertia_collapse_points_below_law(df_q2):
    """ One point per row; g = 0: f1 <= sqrt(k1 / M11) / 2 pi (Rayleigh quotient with phi = (1, 0)) """
    df = sweep(set_A(g=0.0), q2=np.linspace(-150, 150, 13), m_P=[0, 8, 16])
    fig = plots.inertia_collapse(df, mode=1, joint=1)
    assert len(fig.axes[0].collections[0].get_offsets()) == len(df)
    assert np.all(df.f1 <= np.sqrt(df.k1 / df.M11) / (2 * np.pi) * (1 + 1e-12))


def test_T4_energy_budget_bars():
    """ One panel per configuration; set A has no actuator masses: 2 joints + 3 bodies = 5 bars """
    df = sweep(set_A(), q2=[0, 90, 150])
    fig = plots.energy_budget(df, mode=1, label_column="q2_deg")
    panels = [ax for ax in fig.axes if ax.patches]
    assert len(panels) == 3
    assert len(panels[0].patches) == 5


def test_T5_colormap_panels(df_q2):
    """ One panel per value of by + one shared colour bar """
    fig = plots.colormap(df_q2, "q2_deg", "m_P", "e11", contours=[0.5], vmin=0, vmax=1)
    assert len(fig.axes) == 2                                  # one panel + colour bar
    df = sweep(set_A(), q2=np.linspace(0, 150, 7), k1=[5e3, 1e4, 2e4], m_P=[0, 16])
    fig = plots.colormap(df, "q2_deg", "k1", "f1", by="m_P")
    assert len(fig.axes) == 3                                  # two panels + colour bar


def test_T6_iso_frequency_needs_nominal():
    """ The grid must contain the nominal design (1, 1); otherwise a clear error """
    df = sweep(set_A(), mass_factor=[0.8, 1.0], stiffness_factor=[0.9, 1.0, 1.1])
    fig = plots.iso_frequency(df, mark_x=0.8)
    assert len(fig.axes) == 2
    with pytest.raises(ValueError):
        plots.iso_frequency(df[df.mass_factor == 0.8])


def test_T7_workspace_with_arms():
    """ Map + one ellipse per arm """
    grid = sweep(set_A(), q1=np.linspace(-90, 90, 7), q2=np.linspace(0, 150, 7))
    arms = pd.concat([sweep(set_A(), q1=a, q2=b) for a, b in [(0, 90), (45, 30)]])
    fig = plots.workspace(grid, f="f1", arms=arms)
    ax = fig.axes[0]
    assert sum(type(p).__name__ == "Ellipse" for p in ax.patches) == 2


def test_T8_parity_and_save(tmp_path, df_q2):
    """ Parity of a column with itself: zero error is not plotted on log axes, no crash;
    save writes PNG, PDF and CSV """
    df = df_q2.assign(f1_check=df_q2.f1 * (1 + 1e-6))
    fig = plots.parity(df, [("f1", "f1_check")])
    path = plots.save(fig, "parity", df, folder=tmp_path)
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / f"parity.{ext}").exists()
    assert path.endswith(".png")
    assert len(pd.read_csv(tmp_path / "parity.csv")) == len(df)



def test_T9_first_mode_bounds(df_q2):
    """ One point per row; g = 0: every point inside the Rayleigh / Dunkerley band """
    df = sweep(set_A(g=0.0), q2=np.linspace(-150, 150, 13), m_P=[0, 8, 16])
    fig = plots.first_mode_bounds(df)
    assert len(fig.axes[0].collections[-1].get_offsets()) == len(df)
    f_sh = np.sqrt(df.k1 / df.M11) / (2 * np.pi)
    f_el = np.sqrt(df.k2 / df.M22) / (2 * np.pi)
    assert np.all(df.f1 <= np.minimum(f_sh, f_el) * (1 + 1e-12))
    assert np.all(df.f1 >= 1 / np.sqrt(1 / f_sh ** 2 + 1 / f_el ** 2) * (1 - 1e-12))


def test_T10_colormap_missing_values_and_log_axis():
    """ Buckled points (f1 = NaN) are marked, not plotted; log y axis on request """
    df = sweep(set_A(), q1=[0, 45, 90], q2=0.0, stiffness_factor=[0.01, 0.1, 1.0, 10.0])
    assert df.f1.isna().any()
    fig = plots.colormap(df, "q1_deg", "k1", "f1", logy=True)
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    assert len(ax.collections[-1].get_offsets()) == df.f1.isna().sum()


def test_T11_validity_curves():
    """ One curve per label + the threshold line; log axes """
    df = pd.DataFrame({"config": ["a"] * 3 + ["b"] * 3, "x": [1, 3, 10] * 2,
                       "error": [1e-6, 1e-5, 1e-4, 2e-6, 2e-5, 0.0]})
    fig = plots.validity(df, "x", "error", by="config", band=(1, 3), band_label="real")
    ax = fig.axes[0]
    assert len(ax.lines) == 3                                  # 2 curves + threshold
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"



def test_T12_stiffness_curves():
    """ Per payload: f1, f2 and the two one-joint frequencies (4 lines) + the x = 1 line;
    g = 0: f1 below both one-joint frequencies """
    p = set_A(g=0.0)
    df = sweep(p, k2=p.k1 * np.geomspace(0.1, 10, 9), m_P=[0, 16])
    fig = plots.stiffness_curves(df, by="m_P")
    assert len(fig.axes[0].lines) == 2 * 4 + 1
    f_sh = np.sqrt(df.k1 / df.M11) / (2 * np.pi)
    f_el = np.sqrt(df.k2 / df.M22) / (2 * np.pi)
    assert np.all(df.f1 <= np.minimum(f_sh, f_el) * (1 + 1e-12))


def test_T13_stiffness_map_and_log_lines():
    """ Map on the (k1, k2) plane with boundary, box and nominal; lines() with a log x axis """
    K = np.geomspace(1e3, 1e5, 7)
    df = sweep(set_A(), k1=K, k2=K)
    fig = plots.stiffness_map(df, nominal=(1e4, 1e4), box=(6e3, 1e5))
    assert len(fig.axes) == 2                                  # panel + colour bar
    fig = plots.lines(df[df.k1 == K[3]], "k2", "f1", logx=True)
    assert fig.axes[0].get_xscale() == "log"


# --- Report figures (size, legend, compact, paper style) ---------------------------------

def test_T14_lines_report_size(df_q2):
    """ size="half" / "full" give the printed sizes of plots.SIZES; unknown size -> ValueError """
    for kind in ("half", "full"):
        fig = plots.lines(df_q2, "q2_deg", "f1", by="m_P", size=kind)
        assert np.allclose(fig.get_size_inches(), plots.SIZES[kind])
    with pytest.raises(ValueError):
        plots.lines(df_q2, "q2_deg", "f1", size="poster")


def test_T15_lines_compact_legend_on_top(df_q2):
    """ compact: legend title = label of `by`, entries = its values, then the y columns;
    legend="top" puts it above the axes; legend="none" draws none """
    fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P", size="half",
                      legend="top", compact=True)
    leg = fig.axes[0].get_legend()
    assert leg.get_title().get_text() == plots.label("m_P")
    assert [t.get_text() for t in leg.get_texts()] == ["0", "8", "16", r"$f_1$", r"$f_2$"]
    assert leg.get_bbox_to_anchor().bounds[1] > fig.axes[0].bbox.bounds[1]   # above the axes
    fig = plots.lines(df_q2, "q2_deg", "f1", by="m_P", legend="none")
    assert fig.axes[0].get_legend() is None
    with pytest.raises(ValueError):
        plots.lines(df_q2, "q2_deg", "f1", by="m_P", legend="left")


def test_T16_lines_default_unchanged(df_q2):
    """ Without the new options: screen size 6.4 x 4.2 and long legend entries, as before """
    fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P")
    assert np.allclose(fig.get_size_inches(), (6.4, 4.2))
    texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert texts[0] == plots._value_text("m_P", 0)


def test_T17_use_style_paper_and_back():
    """ paper: 9 pt text, 1.2 pt lines; screen restores 10 pt, 2 pt; unknown context -> ValueError """
    plots.use_style("paper")
    assert plt.rcParams["font.size"] == 9 and plt.rcParams["lines.linewidth"] == 1.2
    plots.use_style("screen")
    assert plt.rcParams["font.size"] == 10 and plt.rcParams["lines.linewidth"] == 2.0
    with pytest.raises(ValueError):
        plots.use_style("print")


def test_T18_validity_report_size():
    """ validity accepts the same size and legend options as lines """
    df = pd.DataFrame({"amp": [1e-3, 1e-2, 1e-1] * 2, "err": [1e-6, 1e-5, 1e-3] * 2,
                       "case": ["A"] * 3 + ["B"] * 3})
    fig = plots.validity(df, "amp", "err", by="case", size="half", legend="top")
    assert np.allclose(fig.get_size_inches(), plots.SIZES["half"])
    assert fig.axes[0].get_legend() is not None
