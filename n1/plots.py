"""Figures of the N1 study: last module of the chain params -> model -> modal -> simulate ->
sweeps -> plots, called by main.py and verification.py.

Design principle: every function takes a pandas DataFrame (one row per computed point,
columns named as in sweeps.evaluate) and column names, never a model object. The same
functions will therefore plot the N2 / N3 results, as long as they use the same column names.
Each function returns the matplotlib Figure; save() writes it (PNG + PDF) with its data (CSV).
Angles are read from the *_deg columns (degrees); other units as in sweeps.evaluate.

    F1  lines            f1, f2 vs elbow angle, one curve per payload
    F2  inertia_collapse f vs inertia seen by a joint, against f = sqrt(k / J) / 2 pi
        first_mode_bounds f1 between its Dunkerley (lower) and Rayleigh (upper) bounds
    F3  energy_budget    where each mode stores its strain (joints) and kinetic (bodies) energy
        colormap         any quantity over two parameters (e.g. dominant joint over q2 x payload,
                         gravity effect over q1 x stiffness)
    F4  iso_frequency    mass / stiffness exchange: which stiffness keeps f1 when links get lighter
    F6  stiffness_curves f1, f2 vs k2 / k1, between the shoulder-only and elbow-only frequencies
        stiffness_map    f over the (k1, k2) plane: which joint limits the frequency
    F5  workspace        f1 map over the TCP positions + arm, compliance ellipses, mode direction
    V1  parity           two computations of the same quantity (path A vs B, later N1 vs N2)
    V2-3 validity        error of path B vs a dimensionless amplitude or speed, with a threshold
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.tri import Triangulation

from n1.modal import one_joint_frequency, dunkerley_bound
from n1.sweeps import relative_to


# =============================================================================
# 0. Style, labels, helpers
# =============================================================================

LABELS = {                                  # column -> axis label (with unit)
    "q1_deg": r"shoulder angle $q_1$ [deg]",
    "q2_deg": r"elbow angle $q_2$ [deg]",
    "m_P": r"payload $m_P$ [kg]",
    "k1": r"shoulder stiffness $k_1$ [N m/rad]",
    "k2": r"elbow stiffness $k_2$ [N m/rad]",
    "f1": r"$f_1$ [Hz]",
    "f2": r"$f_2$ [Hz]",
    "M11": r"inertia seen by the shoulder $M_{11}$ [kg m$^2$]",
    "M22": r"inertia seen by the elbow $M_{22}$ [kg m$^2$]",
    "mass_factor": "link mass factor [-]",
    "stiffness_factor": "joint stiffness factor [-]",
    "x_tcp": "TCP position x [m]",
    "y_tcp": "TCP position y [m]",
    "e11": r"shoulder share of strain energy, mode 1, $e_{11}$ [-]",
    "e21": r"elbow share of strain energy, mode 1, $e_{21}$ [-]",
    "C_max": "largest static compliance [m/N]",
}

JOINT_NAMES = {1: "shoulder", 2: "elbow"}
BODY_NAMES = {"link1": "link 1", "elbow": "elbow actuator", "link2": "link 2",
              "wrist": "wrist actuators", "payload": "payload"}
STRAIN_COLOR = "#c8553d"                    # joints (where the mode is deformed)
KINETIC_COLOR = "#2e6f9e"                   # bodies (where the mode moves)
ARM_COLOR = "0.15"


SIZES = {                                   # figure sizes [inch] for the report (LaTeX)
    "full": (5.3, 3.3),                     # \figfull = 0.85 \textwidth, about 134 mm
    "half": (3.0, 2.3),                     # \fighalf = 0.49 \textwidth, about 77 mm
}


def use_style(context="screen"):
    """Sober style for thesis figures: light grid, no top/right frame.
    context="screen": 10 pt text, 2 pt lines (figures looked at on a screen).
    context="paper": 9 pt text, 8 pt ticks and legend, 1.2 pt lines, for figures made at
    their final printed size (SIZES) and included at 100 % in the report.
    Changes the global matplotlib rcParams; call once at the start of a script."""
    if context not in ("screen", "paper"):
        raise ValueError(f"context must be 'screen' or 'paper', not {context!r}")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 10,
        "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False,
    })
    if context == "paper":
        plt.rcParams.update({
            "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
            "xtick.labelsize": 8, "ytick.labelsize": 8,
            "legend.fontsize": 8, "legend.title_fontsize": 8,
            "lines.linewidth": 1.2, "axes.linewidth": 0.6,
            "xtick.major.width": 0.6, "ytick.major.width": 0.6,
            "legend.handlelength": 1.4, "legend.columnspacing": 0.8,
            "legend.handletextpad": 0.4,
            "pdf.fonttype": 42,             # text kept as text in the PDF (selectable)
        })


def _figsize(size, default):
    """Figure size [inch]: SIZES[size] if size is given, else default."""
    if size is None:
        return default
    if size not in SIZES:
        raise ValueError(f"size must be one of {list(SIZES)} or None, not {size!r}")
    return SIZES[size]


def _place_legend(ax, handles, where, title=None):
    """Legend of ax at `where`:
    "outside": right of the axes (screen figures, long labels);
    "top": above the axes, entries in columns (narrow report figures);
    "inside": best place inside the axes; "none": no legend."""
    if not handles or where == "none":
        return
    if where == "outside":
        ax.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    elif where == "top":
        n = len(handles)
        ncol = n if n <= 5 else -(-n // 2)              # one row up to 5 entries, else two
        ax.legend(handles=handles, title=title, loc="lower center", ncol=ncol,
                  bbox_to_anchor=(0.5, 1.02), borderaxespad=0.0)
    elif where == "inside":
        ax.legend(handles=handles, title=title, loc="best")
    else:
        raise ValueError(f"legend must be 'outside', 'top', 'inside' or 'none', not {where!r}")


def label(column):
    """Axis label of a column (the column name itself if it is not in LABELS)."""
    return LABELS.get(column, column)


def _short(column):
    """Label without its unit: 'payload $m_P$ [kg]' -> 'payload $m_P$'."""
    return label(column).split(" [")[0]


def _value_text(column, value):
    """'payload $m_P$ = 16 kg', 'elbow angle $q_2$ = 90 deg' (unit taken from LABELS)."""
    text = label(column)
    unit = text.split("[")[1].rstrip("]") if "[" in text else ""
    unit = "" if unit in ("-", "") else " " + unit
    return f"{_short(column)} = {value:g}{unit}"


def _extend(values, vmin, vmax):
    """Colour bar arrows only on the sides where the data go beyond [vmin, vmax]."""
    low, high = np.nanmin(values) < vmin, np.nanmax(values) > vmax
    return {(False, False): "neither", (True, False): "min",
            (False, True): "max", (True, True): "both"}[(low, high)]


def _panels(df, by, width=4.6, height=3.6):
    """One subplot per value of the column `by` (small multiples, shared axes),
    or a single subplot if by is None. Returns fig and a list of (title, sub-DataFrame, ax)."""
    groups = [(None, df)] if by is None else list(df.groupby(by))
    fig, axes = plt.subplots(1, len(groups), figsize=(width * len(groups), height),
                             sharex=True, sharey=True, squeeze=False)
    panels = []
    for (value, sub), ax in zip(groups, axes[0]):
        title = None if by is None else _value_text(by, value)
        panels.append((title, sub, ax))
    return fig, panels


def _triangulation(x, y):
    """Triangulation of scattered points (x, y). The Delaunay triangles are computed on
    coordinates scaled to [0, 1], so that two axes with different units are treated alike."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xs = (x - x.min()) / np.ptp(x)
    ys = (y - y.min()) / np.ptp(y)
    return Triangulation(x, y, Triangulation(xs, ys).triangles)


# =============================================================================
# 1. Curves (F1)
# =============================================================================

def lines(df, x, y, by=None, ax=None, ylabel=None, title=None, logx=False,
          size=None, legend="outside", compact=False, xlabel=None, ylabels=None):
    """y (one column or a list) vs x, one curve per value of `by`.
    Colour = value of `by` (ordered colormap, light = small), line style = column of y.
    logx: logarithmic x axis (e.g. for a stiffness).
    Example: lines(df, "q2_deg", ["f1", "f2"], by="m_P").

    Parameters
    ----------
    df : DataFrame;  x : str;  y : str or list of str (at most 4, one line style each)
    by : str, optional
        Column whose values give one curve each.
    ax : matplotlib Axes, optional
        Draw into it instead of a new figure.
    ylabel, title, xlabel : str, optional
    size : "full", "half" or None
        Printed size of the figure (SIZES); None: screen size 6.4 x 4.2 inch.
    legend : "outside", "top", "inside" or "none"
        Where the legend goes (see _place_legend).
    compact : bool
        Short legend: the column `by` becomes the legend title and each entry is its value
        alone ("0", "4", ... under "payload $m_P$ [kg]"), with no blank line.
    ylabels : list of str, optional
        Legend names of the y columns (default: their label without unit).

    Returns
    -------
    matplotlib.figure.Figure
    """
    ys = [y] if isinstance(y, str) else list(y)
    if ax is None:
        fig, ax = plt.subplots(figsize=_figsize(size, (6.4, 4.2)))
    else:
        fig = ax.figure
    groups = [(None, df)] if by is None else list(df.groupby(by))
    colors = plt.cm.viridis(np.linspace(0.85, 0.0, len(groups))) if by else ["k"]
    styles = ["-", "--", ":", "-."]
    for (value, sub), color in zip(groups, colors):
        sub = sub.sort_values(x)
        for column, style in zip(ys, styles):
            ax.plot(sub[x], sub[column], linestyle=style, color=color)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or label(x))
    ax.set_ylabel(ylabel or label(ys[0]))
    if title:
        ax.set_title(title)
    # legend: colours = values of by, then line styles = columns of y
    names = ylabels or [_short(c) for c in ys]
    handles, legend_title = [], None
    if by is not None:
        if compact:
            legend_title = label(by)
            handles += [Line2D([], [], color=c, label=f"{v:g}" if not isinstance(v, str) else v)
                        for (v, _), c in zip(groups, colors)]
        else:
            handles += [Line2D([], [], color=c, label=_value_text(by, v))
                        for (v, _), c in zip(groups, colors)]
    if len(ys) > 1:
        if handles and not compact:
            handles.append(Line2D([], [], color="none", label=" "))       # blank line
        handles += [Line2D([], [], color="0.3", linestyle=s, label=n)
                    for n, s in zip(names, styles)]
    _place_legend(ax, handles, legend, title=legend_title)
    fig.tight_layout()
    return fig


# =============================================================================
# 2. Frequency vs inertia (F2)
# =============================================================================

def inertia_collapse(df, mode=1, joint=1, ax=None, colorbar=True):
    """f_mode vs the inertia M_jj seen by joint j (log-log), coloured by the share of the
    strain energy of the mode stored in that joint (e_j,mode). Dashed line: one-joint law
    f = sqrt(k_j / M_jj) / 2 pi (other joint rigid). Points with e close to 1 sit on it;
    the distance to the line measures the coupling between the two joints (Thomsen et al.
    2021, Fig. 21-25, for measured frequencies vs joint inertia).
    Reads the columns f{mode}, M{joint}{joint}, e{joint}{mode}, k{joint} (one dashed line per
    distinct k). mode, joint: 1 or 2. Returns the Figure."""
    f = df[f"f{mode}"].to_numpy()
    J = df[f"M{joint}{joint}"].to_numpy()
    e = df[f"e{joint}{mode}"].to_numpy()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
    else:
        fig = ax.figure
    J_line = np.geomspace(J.min() / 1.1, J.max() * 1.1, 200)
    for k in np.unique(df[f"k{joint}"]):
        ax.plot(J_line, one_joint_frequency(k, J_line), "--", color="0.35", lw=1.5,
                label=rf"$\sqrt{{k_{joint}/M_{{{joint}{joint}}}}}\,/\,2\pi$, $k_{joint}$ = {k:g}")
    points = ax.scatter(J, f, c=e, cmap="viridis", vmin=0.0, vmax=1.0, s=22,
                        edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = FuncFormatter(lambda v, _: f"{v:g}")      # 4, 6, 10 instead of 4x10^0
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)
    ax.set_xlabel(label(f"M{joint}{joint}"))
    ax.set_ylabel(label(f"f{mode}"))
    ax.set_title(f"Mode {mode} vs inertia seen by the {JOINT_NAMES[joint]}")
    if colorbar:
        bar = fig.colorbar(points, ax=ax)
        bar.set_label(f"{JOINT_NAMES[joint]} share of the strain energy of mode {mode} [-]")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def first_mode_bounds(df, ax=None):
    """f1 against the two one-joint frequencies f_sh = sqrt(k1 / M11) / 2 pi (elbow rigid) and
    f_el = sqrt(k2 / M22) / 2 pi (shoulder rigid). x = f_el / f_sh (log), y = f1 / min(f_sh, f_el).
    Two classical bounds, exact for g = 0, close every point in:
      Rayleigh (trial shapes (1, 0) and (0, 1)):  f1 <= min(f_sh, f_el)            -> y <= 1
      Dunkerley (trace of K^-1 M):  1 / f1^2 <= 1 / f_sh^2 + 1 / f_el^2
                                    -> y >= 1 / sqrt(1 + min(x, 1/x)^2)
    The band is narrowest when one joint is much softer than the other (one-joint law exact)
    and widest when both one-joint frequencies are equal (x = 1): the joints are coupled.
    Reads the columns f1, f_sh, f_el, e11 (colour). Returns the Figure."""
    f_sh, f_el = df["f_sh"], df["f_el"]                  # columns of sweeps.evaluate
    x = (f_el / f_sh).to_numpy()
    y = (df["f1"] / np.minimum(f_sh, f_el)).to_numpy()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
    else:
        fig = ax.figure
    x_line = np.geomspace(min(x.min(), 0.5) / 1.2, max(x.max(), 2.0) * 1.2, 300)
    lower = dunkerley_bound(x_line)
    ax.fill_between(x_line, lower, 1.0, color="0.92", zorder=0, label="admissible band")
    ax.plot(x_line, np.ones_like(x_line), "--", color="0.35", lw=1.5, label="Rayleigh (upper)")
    ax.plot(x_line, lower, ":", color="0.35", lw=1.5, label="Dunkerley (lower)")
    points = ax.scatter(x, y, c=df["e11"], cmap="viridis", vmin=0.0, vmax=1.0, s=22,
                        edgecolors="white", linewidths=0.4, zorder=3)
    ax.axvline(1.0, color="0.6", lw=0.8)
    ax.text(1.03, 0.715, "equal one-joint\nfrequencies", fontsize=8, color="0.35", va="bottom")
    ax.set_xscale("log")
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_formatter(plain)
    ax.set_ylim(0.68, 1.03)
    ax.set_xlabel(r"$f_{el}/f_{sh}$ (elbow-only over shoulder-only frequency) [-]")
    ax.set_ylabel(r"$f_1 / \min(f_{sh}, f_{el})$ [-]")
    ax.set_title("First mode between its two classical bounds")
    bar = fig.colorbar(points, ax=ax)
    bar.set_label("shoulder share of the strain energy of mode 1 [-]")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


# =============================================================================
# 3. Energy budget (F3) and maps over two parameters
# =============================================================================

def energy_budget(df, mode=1, label_column=None):
    """One panel per row of df (a few representative configurations). Bars to the right:
    share of the strain energy of the mode in each joint (where to add stiffness).
    Bars to the left: share of its kinetic energy in each body (where to remove mass).
    Each side sums to 1. With g = 0 these shares are the sensitivities of the frequency:
    d ln f / d ln k_i = +e_i / 2 and d ln f / d ln m_b = -t_b / 2.
    Bodies with zero share in every row (absent masses) are not drawn.
    Reads e{i}{mode}, kin_{body}_{mode}, f{mode}; label_column: column shown in each panel
    title (e.g. "q2_deg"). Returns the Figure."""
    strain = [(f"e{i}{mode}", f"{JOINT_NAMES[i]} joint") for i in (1, 2)]
    kinetic = [(f"kin_{b}_{mode}", name) for b, name in BODY_NAMES.items()
               if f"kin_{b}_{mode}" in df and df[f"kin_{b}_{mode}"].abs().max() > 1e-6]
    items = strain + kinetic
    y = np.arange(len(items))[::-1]                     # first item on top
    fig, axes = plt.subplots(1, len(df), figsize=(3.3 * len(df) + 1.2, 0.45 * len(items) + 1.6),
                             sharey=True, squeeze=False)
    for ax, (_, row) in zip(axes[0], df.iterrows()):
        values = [row[c] for c, _ in strain] + [-row[c] for c, _ in kinetic]
        colors = [STRAIN_COLOR] * len(strain) + [KINETIC_COLOR] * len(kinetic)
        ax.barh(y, values, color=colors, height=0.6)
        ax.axvline(0.0, color="0.3", lw=0.8)
        for yi, v in zip(y, values):                    # value printed only if visible
            if abs(v) >= 0.05:
                ax.text(v + np.sign(v) * 0.03, yi, f"{abs(v):.0%}", va="center",
                        ha="left" if v > 0 else "right", fontsize=8)
        ax.set_xlim(-1.25, 1.25)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["100%", "50%", "0", "50%", "100%"])
        ax.grid(axis="y", visible=False)
        name = _value_text(label_column, row[label_column]) + "\n" if label_column else ""
        ax.set_title(f"{name}$f_{mode}$ = {row[f'f{mode}']:.2f} Hz")
        ax.set_xlabel("kinetic  |  strain")
    axes[0, 0].set_yticks(y, [n for _, n in items])
    fig.legend(handles=[Patch(color=STRAIN_COLOR, label="strain energy (joints)"),
                        Patch(color=KINETIC_COLOR, label="kinetic energy (bodies)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Energy budget of mode {mode}")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def colormap(df, x, y, z, by=None, levels=21, contours=None, cmap="viridis",
             vmin=None, vmax=None, zlabel=None, center=None, logy=False):
    """Filled colour map of z over the (x, y) plane, one panel per value of `by`, with one
    shared colour scale. contours: list of z values drawn as labelled black lines
    (e.g. [0.5] for the boundary between shoulder- and elbow-dominated zones).
    center: value at the middle of a diverging colormap (e.g. 1.0 for a ratio).
    logy: logarithmic y axis (e.g. for a stiffness). Points where z is NaN (e.g. buckling,
    no modes) are left blank and marked with grey crosses.
    x, y, z: column names; levels: number of colour levels; vmin, vmax: colour range
    (default: data range); zlabel: colour bar label. Returns the Figure."""
    vmin = df[z].min() if vmin is None else vmin
    vmax = df[z].max() if vmax is None else vmax
    norm = None if center is None else TwoSlopeNorm(vcenter=center, vmin=vmin, vmax=vmax)
    fig, panels = _panels(df, by)
    for title, sub, ax in panels:
        missing = sub[z].isna()
        valid = sub[~missing]
        tri = _triangulation(valid[x], valid[y])
        filled = ax.tricontourf(tri, valid[z], levels=np.linspace(vmin, vmax, levels),
                                cmap=cmap, norm=norm, extend=_extend(valid[z], vmin, vmax))
        if contours is not None:
            drawn = ax.tricontour(tri, valid[z], levels=contours, colors="k", linewidths=1.2)
            ax.clabel(drawn, fmt="%g", fontsize=8)
        if missing.any():
            ax.scatter(sub.loc[missing, x], sub.loc[missing, y], marker="x", s=12,
                       color="0.55", linewidths=0.8, label="no stable equilibrium (buckling)")
            ax.legend(loc="upper left", fontsize=8, frameon=True)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(label(x))
        ax.set_title(title)
        ax.grid(False)
    panels[0][2].set_ylabel(label(y))
    bar = fig.colorbar(filled, ax=[ax for _, _, ax in panels])
    bar.set_label(zlabel or label(z))
    return fig


# =============================================================================
# 4. Mass / stiffness exchange (F4)
# =============================================================================

def iso_frequency(df, x="mass_factor", y="stiffness_factor", f="f1", by=None,
                  ref=(1.0, 1.0), mark_x=None):
    """f relative to the nominal design (x, y) = ref, over the plane (link mass factor,
    joint stiffness factor). Black line: designs with the same f as the nominal one.
    mark_x (e.g. 0.8 for -20 % link mass): reads on that line the stiffness factor that
    keeps f, i.e. how much stiffness the mass reduction 'pays for'.
    df must contain the nominal row ref in each panel (by), otherwise ValueError
    (sweeps.relative_to). Colour range fixed to f / f_nominal in [0.8, 1.2]. Returns the Figure."""
    # f / f nominal, one nominal row per panel (ValueError if the grid misses it)
    relative = relative_to(df, f, {x: ref[0], y: ref[1]}, by=by)
    fig, panels = _panels(df, by)
    for title, sub, ax in panels:
        ratio = relative.loc[sub.index].to_numpy()
        tri = _triangulation(sub[x], sub[y])
        filled = ax.tricontourf(tri, ratio, levels=np.linspace(0.8, 1.2, 17), cmap="RdBu",
                                norm=TwoSlopeNorm(vcenter=1.0, vmin=0.8, vmax=1.2),
                                extend=_extend(ratio, 0.8, 1.2))
        thin = ax.tricontour(tri, ratio, levels=[0.9, 0.95, 1.05, 1.1], colors="0.25",
                             linewidths=0.8)
        ax.clabel(thin, fmt=lambda v: f"{v - 1:+.0%}", fontsize=8)
        ax.tricontour(tri, ratio, levels=[1.0], colors="k", linewidths=2.0)
        ax.plot(*ref, "ko", ms=6)
        ax.annotate("nominal", ref, xytext=(6, 6), textcoords="offset points", fontsize=8)
        if mark_x is not None:
            line = sub[np.isclose(sub[x], mark_x)].sort_values(y)
            r = relative.loc[line.index].to_numpy()
            y_same = np.interp(1.0, r, line[y].to_numpy())  # r increases with stiffness
            bottom = sub[y].min()
            ax.plot([mark_x, mark_x], [bottom, y_same], ":", color="k", lw=1)
            ax.plot(mark_x, y_same, "ks", ms=6)
            near_bottom = y_same - bottom < 0.15 * np.ptp(sub[y])
            ax.annotate(f"links x{mark_x:g} -> joints x{y_same:.2f}", (mark_x, y_same),
                        xytext=(8, 8 if near_bottom else -16), textcoords="offset points",
                        fontsize=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
        ax.set_xlabel(label(x))
        ax.set_title(title)
        ax.grid(False)
    panels[0][2].set_ylabel(label(y))
    bar = fig.colorbar(filled, ax=[ax for _, _, ax in panels])
    bar.set_label(f"{f} / {f} nominal [-]")
    return fig


# =============================================================================
# 4b. Joint stiffness (F6)
# =============================================================================

def _log_ticks(ax, axis):
    """Ticks of a log10 coordinate written as 1e3, 1e4... (axis = 'x' or 'y')."""
    target = ax.xaxis if axis == "x" else ax.yaxis
    low, high = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    ticks = np.arange(np.ceil(low), np.floor(high) + 1)
    getattr(ax, f"set_{axis}ticks")(ticks)
    target.set_major_formatter(FuncFormatter(lambda v, _: f"1e{v:.0f}"))


def stiffness_curves(df, by="m_P", ax=None):
    """f1 (solid) and f2 (dashed) vs the stiffness ratio k2 / k1, k1 fixed, one colour per
    value of `by`. Dotted lines: the two one-joint frequencies, f_sh = sqrt(k1 / M11) / 2 pi
    (elbow rigid, horizontal) and f_el = sqrt(k2 / M22) / 2 pi (shoulder rigid, rising).
    f1 stays below both (Rayleigh) and follows the smaller one: the softer joint limits f1,
    and stiffening the other one stops paying once f1 has reached its plateau.
    With g = 0, f / sqrt(k1) depends only on k2 / k1: this figure holds the whole joint
    stiffness dependence, up to the common scale sqrt(k1) shown by F4.
    Reads k1, k2, f1, f2, f_sh, f_el; the title shows the k1 of the first row. Returns the Figure."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
    else:
        fig = ax.figure
    groups = [(None, df)] if by is None else list(df.groupby(by))
    colors = plt.cm.viridis(np.linspace(0.85, 0.0, len(groups))) if by else ["k"]
    for (value, sub), color in zip(groups, colors):
        sub = sub.assign(ratio=sub["k2"] / sub["k1"]).sort_values("ratio")
        f_sh, f_el = sub["f_sh"], sub["f_el"]             # columns of sweeps.evaluate
        ax.plot(sub["ratio"], f_sh, ":", color=color, lw=1.2)
        ax.plot(sub["ratio"], f_el, ":", color=color, lw=1.2)
        ax.plot(sub["ratio"], sub["f1"], "-", color=color)
        ax.plot(sub["ratio"], sub["f2"], "--", color=color)
    ax.axvline(1.0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(NullFormatter())
    f_all = np.concatenate([df["f1"], df["f2"]])
    ax.set_ylim(f_all.min() / 1.3, f_all.max() * 1.3)
    ax.set_xlabel(r"stiffness ratio $k_2 / k_1$ (elbow / shoulder) [-]")
    ax.set_ylabel("natural frequency [Hz]")
    k1 = df["k1"].iloc[0]
    ax.set_title(f"Effect of the elbow stiffness, $k_1$ = {k1:g} N m/rad")
    handles = []
    if by is not None:
        handles += [Line2D([], [], color=c, label=_value_text(by, v))
                    for (v, _), c in zip(groups, colors)]
        handles.append(Line2D([], [], color="none", label=" "))
    handles += [Line2D([], [], color="0.3", ls="-", label=r"$f_1$"),
                Line2D([], [], color="0.3", ls="--", label=r"$f_2$"),
                Line2D([], [], color="0.3", ls=":", lw=1.2, label="one-joint frequencies")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    fig.tight_layout()
    return fig


def stiffness_map(df, f="f1", by=None, nominal=None, box=None, levels=None):
    """f over the (k1, k2) plane in log-log, one panel per value of `by`. Labelled iso-f lines
    are L-shaped: vertical where the shoulder limits f (only k1 matters), horizontal where the
    elbow limits it. Dashed line: e11 = 0.5, the boundary between the two zones (needs the
    e11 column). nominal = (k1, k2): marked point. box = (k_min, k_max): square of the joint
    stiffnesses reported for cobots, drawn on both axes.
    Computed on log10(k) so that the interpolation is even in the log plane; logarithmic
    colour scale, since f varies like sqrt(k). levels: values of the iso-f lines [Hz]
    (default: round values 1, 1.5, 2, 3, 5, 7, 10... inside the data range).
    nominal, box in N m/rad. Returns the Figure."""
    fig, panels = _panels(df, by, width=5.0, height=4.4)
    vmin, vmax = df[f].min(), df[f].max()
    if levels is None:
        nice = [1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]
        levels = [v for v in nice if vmin < v < vmax]
    for title, sub, ax in panels:
        x, y = np.log10(sub["k1"].to_numpy()), np.log10(sub["k2"].to_numpy())
        tri = _triangulation(x, y)
        filled = ax.tricontourf(tri, sub[f], levels=np.geomspace(vmin, vmax, 21), cmap="viridis",
                                norm=LogNorm(vmin=vmin, vmax=vmax))
        lines_ = ax.tricontour(tri, sub[f], levels=levels, colors="white", linewidths=0.8)
        ax.clabel(lines_, fmt=lambda v: f"{v:g} Hz", fontsize=7)
        if "e11" in sub:
            ax.tricontour(tri, sub["e11"], levels=[0.5], colors="k", linewidths=1.5,
                          linestyles="--")
        if box is not None:
            lo, hi = np.log10(box)
            ax.plot([lo, hi, hi, lo, lo], [lo, lo, hi, hi, lo], color="#c8553d", lw=1.2)
        if nominal is not None:
            ax.plot(*np.log10(nominal), "o", color="white", mec="k", ms=7, zorder=5)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
        _log_ticks(ax, "x")
        _log_ticks(ax, "y")
        ax.set_aspect("equal")
        ax.set_xlabel(label("k1"))
        ax.set_title(title)
        ax.grid(False)
    panels[0][2].set_ylabel(label("k2"))
    handles = [Line2D([], [], color="k", ls="--", label="shoulder / elbow boundary (e11 = 0.5)")]
    if box is not None:
        handles.append(Line2D([], [], color="#c8553d", label="cobot joint stiffness range"))
    if nominal is not None:
        handles.append(Line2D([], [], marker="o", color="white", mec="k", ls="none", label="nominal arm"))
    panels[0][2].legend(handles=handles, loc="lower right", fontsize=7, frameon=True)
    bar = fig.colorbar(filled, ax=[ax for _, _, ax in panels], ticks=levels)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    bar.ax.yaxis.set_minor_formatter(NullFormatter())
    bar.set_label(label(f))
    return fig


# =============================================================================
# 5. Workspace view (F5)
# =============================================================================

def workspace(df, f="f1", arms=None, cmap="viridis"):
    """Map of f over the TCP positions, with a few arms drawn on top.
    df: a grid over (q1, q2) on ONE elbow branch (e.g. q2 in [0, 150] deg), so that each TCP
    position appears once. The triangles are built in the (q1, q2) plane and carried to the
    TCP plane, which avoids triangles across unreachable areas.
    arms: rows (same columns) of the poses to draw: arm (base, elbow, TCP), static compliance
    ellipse at the TCP (axes = largest / smallest displacement under a unit force, all arms
    on the same scale) and the direction of the TCP motion in mode 1 (double arrow).
    Reads q1_deg, q2_deg, x_tcp, y_tcp, f; arms also x_elbow, y_elbow, C_max, C_min,
    C_angle_deg, Ux1, Uy1. Returns the Figure."""
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    tri_joint = _triangulation(df["q1_deg"], df["q2_deg"])
    tri = Triangulation(df["x_tcp"], df["y_tcp"], tri_joint.triangles)
    filled = ax.tricontourf(tri, df[f], levels=21, cmap=cmap)
    bar = fig.colorbar(filled, ax=ax)
    bar.set_label(label(f))
    ax.plot(0, 0, marker="^", color=ARM_COLOR, ms=10, zorder=5)
    if arms is not None and len(arms):
        reach = np.hypot(df["x_tcp"], df["y_tcp"]).max()
        scale = 0.12 * reach / arms["C_max"].max()       # biggest ellipse = 12 % of the reach
        for _, row in arms.iterrows():
            ax.plot([0, row.x_elbow, row.x_tcp], [0, row.y_elbow, row.y_tcp], "-o",
                    color=ARM_COLOR, lw=2.5, ms=5, zorder=4)
            ax.add_patch(Ellipse((row.x_tcp, row.y_tcp), 2 * scale * row.C_max,
                                 2 * scale * row.C_min, angle=row.C_angle_deg,
                                 facecolor=(1, 1, 1, 0.6), edgecolor="k", lw=1.0, zorder=5))
            u = np.array([row.Ux1, row.Uy1]) / np.hypot(row.Ux1, row.Uy1)
            half = 0.07 * reach * u
            ax.annotate("", xy=(row.x_tcp + half[0], row.y_tcp + half[1]),
                        xytext=(row.x_tcp - half[0], row.y_tcp - half[1]),
                        arrowprops=dict(arrowstyle="<->", color="#e4572e", lw=1.8), zorder=6)
        ax.legend(handles=[Line2D([], [], color=ARM_COLOR, marker="o", label="arm"),
                           Patch(facecolor=(1, 1, 1, 0.6), edgecolor="k",
                                 label="static compliance (scaled)"),
                           Line2D([], [], color="#e4572e", label="mode 1 direction at TCP")],
                  loc="lower left", fontsize=8, frameon=True)
    ax.set_aspect("equal")
    ax.set_xlabel(label("x_tcp"))
    ax.set_ylabel(label("y_tcp"))
    ax.grid(False)
    ax.set_title(f"{label(f).split(' [')[0]} over the workspace")
    fig.tight_layout()
    return fig


# =============================================================================
# 6. Verification (V1)
# =============================================================================

def parity(df, pairs, xlabel="reference [Hz]", ylabel="check [Hz]", names=None):
    """Two computations of the same quantities. pairs: list of (reference column, checked
    column), e.g. [("f1", "f1_fft"), ("f2", "f2_fft")]. Left: checked vs reference with the
    identity line (Palmieri et al. 2014, Fig. 11). Right: relative error vs reference (log).
    At most 3 pairs (one colour / marker each); names: legend labels (default: reference
    columns). Returns the Figure."""
    names = names or [ref for ref, _ in pairs]
    colors, markers = ["#2e6f9e", "#c8553d", "#3b8b5a"], ["o", "s", "^"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    low = min(df[c].min() for pair in pairs for c in pair)
    high = max(df[c].max() for pair in pairs for c in pair)
    left.plot([low, high], [low, high], color="0.5", lw=1, label="identity")
    for (ref, chk), name, color, marker in zip(pairs, names, colors, markers):
        left.scatter(df[ref], df[chk], color=color, marker=marker, s=30, label=name, zorder=3)
        error = np.abs(df[chk] - df[ref]) / np.abs(df[ref])
        right.scatter(df[ref], error, color=color, marker=marker, s=30, label=name, zorder=3)
    left.set_xlabel(xlabel)
    left.set_ylabel(ylabel)
    left.legend()
    left.set_aspect("equal")
    right.set_yscale("log")
    right.set_xlabel(xlabel)
    right.set_ylabel("relative error [-]")
    right.legend()
    fig.tight_layout()
    return fig


def validity(df, x, y, by, threshold=0.01, band=None, band_label=None,
             xlabel=None, ylabel="relative error of path B [-]", title=None,
             size=None, legend="outside"):
    """Error of the linearised model (path B) against path A, as a function of a quantity
    that measures how far one is from its assumptions (vibration amplitude, speed ratio...).
    Log-log, one curve per value of `by` (numbers or text labels), a dashed line at the
    accepted error `threshold`, and optionally a grey band `band = (x_min, x_max)` showing
    the range met in practice (e.g. the speeds a real cobot reaches).
    y values below 1e-9 are clipped to 1e-9 so that an exact match stays visible on the log
    axis. size ("full", "half" or None) and legend ("outside", "top", "inside", "none"):
    as in lines(). Returns the Figure."""
    fig, ax = plt.subplots(figsize=_figsize(size, (6.8, 4.4)))
    if band is not None:
        ax.axvspan(*band, color="0.92", zorder=0, label=band_label)
    groups = list(df.groupby(by, sort=False))
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(groups)))
    markers = ["o", "s", "^", "D", "v", "P"]
    for i, ((value, sub), color) in enumerate(zip(groups, colors)):
        sub = sub.sort_values(x)
        name = value if isinstance(value, str) else _value_text(by, value)
        ax.plot(sub[x], np.clip(sub[y], 1e-9, None), marker=markers[i % len(markers)],
                color=color, ms=5, label=name)
    ax.axhline(threshold, color="#c8553d", ls="--", lw=1.5, label=f"{threshold:.0%} error")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(np.unique(df[x]))                    # ticks at the computed values only
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlabel or label(x))
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    handles, _ = ax.get_legend_handles_labels()
    _place_legend(ax, handles, legend)
    fig.tight_layout()
    return fig


# =============================================================================
# 7. Saving
# =============================================================================

def save(fig, name, df=None, folder="results"):
    """Write folder/name.png, folder/name.pdf and, if df is given, folder/name.csv (the data
    behind the figure, so that it can be re-plotted or compared later). Returns the PNG path.
    folder is relative to the working directory and created if needed."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    fig.savefig(path + ".png", bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    if df is not None:
        df.to_csv(path + ".csv", index=False)
    return path + ".png"
