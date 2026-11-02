"""Exports: CSV of the plotted data, publication figures (matplotlib, PNG / SVG / PDF),
animations (GIF with Pillow; MP4 when ffmpeg is installed), Python snippet of the state.

REGISTRY maps a view name (key of a tab's `data`) to a function df -> matplotlib Figure.
These first versions adapt scripts/first_figures.py; when n1/plots.py exists, point the
entries to its functions (same DataFrames). Views listed in TABLES are exported as CSV only.
Everything is written to memory (io.BytesIO): no file on disk (Pyodide-compatible), except
the MP4 which ffmpeg needs as a temporary file.
"""
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse

from .style import COLORS, LINK_MASS_MARKERS

C1, C2, ACCENT, GREY = COLORS["mode1"], COLORS["mode2"], COLORS["accent"], "0.6"
STYLE = {"figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.3,
         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False}   # as first_figures
FORMATS = {"PNG": "png", "SVG": "svg", "PDF": "pdf"}
TABLES = {"mode_table", "statistics", "sensitivities", "ods", "path_A_vs_B", "damped_poles",
          "current_row", "current_mode_table", "sweep"}
HAS_FFMPEG = shutil.which("ffmpeg") is not None


# ----------------------------------------------------------------------------- data

def csv_bytes(df):
    bio = io.BytesIO()
    df.to_csv(bio, index=False)
    bio.seek(0)
    return bio


# ----------------------------------------------------------------------------- figures

def _two_modes(ax, x, f1, f2, **kw):
    ax.plot(x, f1, color=C1, label="mode 1", **kw)
    ax.plot(x, f2, color=C2, label="mode 2", **kw)
    ax.legend(fontsize=8)


def _f_vs_q2(df):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    _two_modes(ax, df.q2_deg, df.f1, df.f2)
    ax.set(xlabel="elbow angle q2 [deg]", ylabel="natural frequency [Hz]",
           title="Natural frequencies vs configuration")
    return fig


def _f_vs_q2_family(df):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for i, (name, d) in enumerate(df.groupby("family", sort=False)):
        ax.plot(d.q2_deg, d.f1, color=C1, alpha=0.4 + 0.6 * i / max(df.family.nunique() - 1, 1))
        ax.plot(d.q2_deg, d.f2, color=C2, alpha=0.4 + 0.6 * i / max(df.family.nunique() - 1, 1),
                label=name)
    ax.set(xlabel="elbow angle q2 [deg]", ylabel="natural frequency [Hz]", title="Families of f vs q2")
    ax.legend(fontsize=7)
    return fig


def _energy(df):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    _two_modes(ax, df.q2_deg, df.e11, df.e12)
    ax.set(xlabel="elbow angle q2 [deg]", ylabel="share in shoulder gearbox [-]", ylim=(0, 1),
           title="Which gearbox does each mode load? (elbow = 1 - shoulder)")
    return fig


def _f_vs_inertia(df):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sc = ax.scatter(df.M11, df.f1, c=df.m_P, cmap="viridis", s=14)
    d = df.sort_values("M11")
    ax.plot(d.M11, d.f_lock1, "k--", lw=1, label="elbow locked: sqrt(k1 / M11) / 2pi")
    fig.colorbar(sc, label="payload m_P [kg]")
    ax.set(xlabel="inertia seen by the shoulder M11 [kg m^2]", ylabel="f1 [Hz]",
           title="One law for pose and payload: f1 vs shoulder inertia")
    ax.legend(fontsize=8)
    return fig


def _plane(df):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot(df.f1, df.f2, color=GREY, lw=1)
    sc = ax.scatter(df.f1, df.f2, c=df.q2_deg, cmap="viridis", s=14)
    lim = [np.nanmin(df[["f1", "f2"]].to_numpy()), np.nanmax(df[["f1", "f2"]].to_numpy())]
    ax.plot(lim, lim, ":", color=GREY, label="f2 = f1")
    fig.colorbar(sc, label="q2 [deg]")
    ax.set(xlabel="f1 [Hz]", ylabel="f2 [Hz]", title="(f1, f2) plane travelled by the pose")
    ax.legend(fontsize=8)
    return fig


def _workspace(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    d = df.dropna(subset=["f1 [Hz]"])
    levels = np.linspace(d["f1 [Hz]"].min(), d["f1 [Hz]"].max(), 21)
    for ax, branch in zip(axes, ("q2 > 0", "q2 < 0")):
        b = d[d.branch == branch]
        tc = ax.tricontourf(b["x [m]"], b["y [m]"], b["f1 [Hz]"], levels=levels, cmap="viridis")
        ax.tricontour(b["x [m]"], b["y [m]"], b["f1 [Hz]"], levels=10, colors="w", linewidths=0.4)
        ax.set_aspect("equal")
        ax.set(xlabel="x_TCP [m]", title=f"f1 [Hz], branch {branch}")
    axes[0].set_ylabel("y_TCP [m]")
    fig.colorbar(tc, ax=axes, label="f1 [Hz]")
    return fig


def _k_factor(df):
    fig, ax = plt.subplots(figsize=(5, 3.8))
    x = df["k_factor [-]"]
    ax.loglog(x, df["f1 [Hz]"], color=C1, label="mode 1")
    ax.loglog(x, df["f2 [Hz]"], color=C2, label="mode 2")
    i = int(np.argmin(np.abs(np.log(x))))
    ax.loglog(x, df["f1 [Hz]"].iloc[i] * np.sqrt(x / x.iloc[i]), "k:", lw=1, label="slope 1/2")
    ax.set(xlabel="k / k_current (both joints)", ylabel="f [Hz]", title="f ~ sqrt(k)")
    ax.legend(fontsize=8)
    return fig


def _k2(df):
    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    x = df["k2 [N m/rad]"]
    axes[0].semilogx(x, df["f1 [Hz]"], color=C1, label="mode 1")
    axes[0].semilogx(x, df["f2 [Hz]"], color=C2, label="mode 2")
    axes[0].set(ylabel="f [Hz]", title="Elbow stiffness alone (k1 fixed)")
    axes[0].legend(fontsize=8)
    axes[1].semilogx(x, df["e11 [-]"], color=C1)
    axes[1].semilogx(x, df["e12 [-]"], color=C2)
    axes[1].set(xlabel="k2 [N m/rad]", ylabel="shoulder share [-]", ylim=(0, 1))
    fig.tight_layout()
    return fig


def _k_map(df):
    k1 = np.sort(df["k1 [N m/rad]"].unique())
    k2 = np.sort(df["k2 [N m/rad]"].unique())
    F = df.pivot(index="k2 [N m/rad]", columns="k1 [N m/rad]", values="f1 [Hz]").loc[k2, k1].to_numpy()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cs = ax.contourf(k1, k2, F, levels=20, cmap="viridis")
    ax.contour(k1, k2, F, levels=10, colors="w", linewidths=0.5)
    ax.set(xscale="log", yscale="log", xlabel="k1 shoulder [N m/rad]", ylabel="k2 elbow [N m/rad]",
           title="f1 [Hz] over (k1, k2)")
    fig.colorbar(cs, label="f1 [Hz]")
    return fig


def _link_mass(df):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    _two_modes(ax, df["link_mass_factor [-]"], df["f1 [Hz]"], df["f2 [Hz]"])
    for x, lab in LINK_MASS_MARKERS:
        ax.axvline(x, color=GREY, lw=0.8, ls=":")
        ax.text(x, 0.03, lab, rotation=90, va="bottom", ha="right", fontsize=7,
                transform=ax.get_xaxis_transform())
    ax.set(xlabel="link mass factor (same geometry, k fixed)", ylabel="f [Hz]",
           title="Lighter links at fixed joint stiffness")
    return fig


def _payload(df):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    _two_modes(ax, df["m_P [kg]"], df["f1 [Hz]"], df["f2 [Hz]"])
    ax.set(xlabel="payload m_P [kg]", ylabel="f [Hz]", title="Payload")
    return fig


def _tornado(df):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(df))[::-1]
    ax.barh(y, 100 * df.rel_low, color=C2, alpha=0.7, label="-spread")
    ax.barh(y, 100 * df.rel_high, color=C1, alpha=0.7, label="+spread")
    ax.set_yticks(y, df.parameter)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="change of f [%]", title="Which parameter matters?")
    ax.legend(fontsize=8)
    return fig


def _frf(df):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    f = df["f [Hz]"]
    for ax, e in zip(axes.ravel(), ("xx", "xy", "yx", "yy")):
        ax.semilogy(f, 1e6 * df[f"|H_{e}| [m/N]"], color=C1)
        ax.set(title=f"|H_{e}| [um/N]")
    for ax in axes[1]:
        ax.set_xlabel("frequency [Hz]")
    fig.suptitle("TCP receptance (modal superposition)")
    fig.tight_layout()
    return fig


def _sv(df, col="max_sv [m/N]", group=None, title="TCP receptance, worst force direction"):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    if group:
        for name, d in df.groupby(group, sort=False):
            ax.semilogy(d["f [Hz]"], 1e6 * d[col], label=name)
        ax.legend(fontsize=7)
    else:
        ax.semilogy(df["f [Hz]"], 1e6 * df[col], color="k")
    ax.set(xlabel="frequency [Hz]", ylabel="max |H| at TCP [um/N]", title=title)
    return fig


def _frf_map(df):
    q2 = np.sort(df.q2_deg.unique())
    f = np.sort(df["f [Hz]"].unique())
    M = 1e6 * df.pivot(index="q2_deg", columns="f [Hz]", values="max_sv [m/N]").loc[q2, f].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pc = ax.pcolormesh(f, q2, M, norm=matplotlib.colors.LogNorm(), cmap="viridis", shading="auto")
    fig.colorbar(pc, label="max |H| [um/N]")
    ax.set(xlabel="frequency [Hz]", ylabel="elbow angle q2 [deg]", title="|H|max(f, q2)")
    return fig


def _ellipses(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    d = df.dropna()
    scale = 0.12 * np.hypot(d["x [m]"], d["y [m]"]).max() / d["C_max [m/N]"].max()
    for _, r in d.iterrows():
        ax.add_patch(Ellipse((r["x [m]"], r["y [m]"]), 2 * scale * r["C_max [m/N]"],
                             2 * scale * r["C_min [m/N]"], angle=np.degrees(r["angle [rad]"]),
                             fc=C1, alpha=0.35, ec=C1))
        ax.plot(r["x [m]"], r["y [m]"], "k.", ms=4)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set(xlabel="x [m]", ylabel="y [m]",
           title=f"Static compliance ellipses at the TCP (scale: {1e6 / scale * 0.1:.0f} um/N per 0.1 m)")
    return fig


def _compliance_q2(df):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(df.q2_deg, 1e6 * df.C_max, color=C1, label="C max")
    ax.plot(df.q2_deg, 1e6 * df.C_min, color=C2, ls="--", label="C min")
    ax.set(xlabel="elbow angle q2 [deg]", ylabel="compliance [um/N]", title="Static compliance at the TCP")
    ax.legend(fontsize=8)
    return fig


def _hammer(df):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5), sharex=True)
    axes[0].plot(df["t [s]"], df["tcp_x [mm]"], label="x")
    axes[0].plot(df["t [s]"], df["tcp_y [mm]"], label="y")
    axes[0].set(ylabel="TCP displacement [mm]", title="Hammer blow at the TCP (linear response)")
    axes[0].legend(fontsize=8)
    axes[1].plot(df["t [s]"], df["mode1 [mm]"], color=C1, label="mode 1")
    axes[1].plot(df["t [s]"], df["mode2 [mm]"], color=C2, label="mode 2")
    axes[1].set(xlabel="time [s]", ylabel="TCP motion of each mode [mm]")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def _motion(df):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(df["t [s]"], 1e3 * df["dev_norm [m]"], color=C1)
    ax.set(xlabel="time [s]", ylabel="|TCP - rigid TCP| [mm]", title="Point-to-point motion")
    return fig


def _residual_vs_T(df):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.semilogy(df["T*f1 [-]"], 1e3 * df["residual [m]"], "o-", color=C2)
    ax.set(xlabel="T * f1(end pose) [-]", ylabel="residual vibration [mm]",
           title="Residual vibration vs motion duration")
    return fig


def _gap_amplitude(df):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.loglog(df["impulse [N s]"], df["gap mode 1 [-]"], "o-", color=C1, label="mode 1")
    ax.loglog(df["impulse [N s]"], df["gap mode 2 [-]"], "o-", color=C2, label="mode 2")
    ax.set(xlabel="impulse [N s]", ylabel="|f_A / f_B - 1|", title="Path A / path B gap vs blow amplitude")
    ax.legend(fontsize=8)
    return fig


def _limits(df):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ax.loglog(df.factor, df["gap k1 [-]"], "o-", color=C1, label="k1 -> inf")
    ax.loglog(df.factor, df["gap k2 [-]"], "o-", color=C2, label="k2 -> inf")
    ax.set(xlabel="k_i / k_i nominal", ylabel="|f1 / f_closed - 1|", title="Limit cases k -> infinity")
    ax.legend(fontsize=8)
    return fig


def _mac(df):
    M = df.drop(columns=df.columns[0]).to_numpy()
    fig, ax = plt.subplots(figsize=(4, 3.4))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                    color="white" if M[i, j] > 0.5 else "black")
    ax.set_xticks(range(M.shape[1]), df.columns[1:])
    ax.set_yticks(range(M.shape[0]), df.iloc[:, 0])
    ax.grid(False)
    fig.colorbar(im)
    ax.set_title("MAC")
    return fig


def _generic(df):
    """Fallback: every numeric column against the first one."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    x = df.columns[0]
    for c in df.columns[1:]:
        if pd.api.types.is_numeric_dtype(df[c]):
            ax.plot(df[x], df[c], label=c)
    ax.set_xlabel(x)
    ax.legend(fontsize=7)
    return fig


REGISTRY = {
    "f_vs_q2": _f_vs_q2, "f_vs_q2_family": _f_vs_q2_family, "energy_vs_q2": _energy,
    "f_vs_inertia": _f_vs_inertia, "f1_f2_plane": _plane, "workspace_map": _workspace,
    "f_vs_k_factor": _k_factor, "f_vs_k2": _k2, "map_f1_k1_k2": _k_map,
    "f_vs_link_mass": _link_mass, "f_vs_payload": _payload, "tornado": _tornado,
    "frf_tcp": _frf, "frf_frozen": lambda df: _sv(df, group="configuration"),
    "frf_map": _frf_map, "compliance_ellipses": _ellipses, "compliance_vs_q2": _compliance_q2,
    "hammer_response": _hammer, "motion_time_history": _motion,
    "residual_vs_duration": _residual_vs_T, "gap_vs_amplitude": _gap_amplitude,
    "limit_cases": _limits, "mac": _mac,
}


def figure_bytes(name, df, fmt="PNG"):
    """Matplotlib figure of view `name` from its DataFrame, as bytes (None for a table)."""
    if name in TABLES:
        return None
    with plt.rc_context(STYLE):
        fig = REGISTRY.get(name, _generic)(df)
        bio = io.BytesIO()
        fig.savefig(bio, format=FORMATS[fmt], bbox_inches="tight")
        plt.close(fig)
    bio.seek(0)
    return bio


# ----------------------------------------------------------------------------- animations

MAX_GIF_FRAMES = 150


def _animation_figure(frames, reach, title):
    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    span = 1.15 * reach
    ax.set(xlim=(-span, span), ylim=(-span, span), xlabel="x [m]", ylabel="y [m]", title=title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    if "ref_x" not in frames:
        xy = frames["xy0"] if frames["xy0"].ndim == 2 else None
        if xy is not None:
            ax.plot(xy[:, 0], xy[:, 1], color=GREY, lw=2)
    ref, = ax.plot([], [], color=GREY, lw=2)
    lc = LineCollection([], cmap="turbo", linewidths=6, capstyle="round")
    lc.set_clim(0, frames["max"] if frames["max"] > 0 else 1)
    ax.add_collection(lc)
    joints, = ax.plot([], [], "o", mfc="white", mec="black", ms=7)
    return fig, ax, ref, lc, joints


def _frame_indices(n):
    return np.linspace(0, n - 1, min(n, MAX_GIF_FRAMES)).astype(int)


def _draw(frames, k, ref, lc, joints):
    seg = np.stack([np.c_[frames["x0"][k], frames["y0"][k]], np.c_[frames["x1"][k], frames["y1"][k]]], axis=1)
    lc.set_segments(seg)
    lc.set_array(frames["mag"][k])
    joints.set_data(frames["jx"][k], frames["jy"][k])
    if "ref_x" in frames:
        ref.set_data(frames["ref_x"][k], frames["ref_y"][k])


def animation_gif(frames, reach, title="", fps=30):
    """GIF of an ArmFigure animation (frames from app.animation) as bytes (Pillow)."""
    from PIL import Image
    fig, ax, ref, lc, joints = _animation_figure(frames, reach, title)
    images = []
    for k in _frame_indices(frames["n"]):
        _draw(frames, k, ref, lc, joints)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    step = frames["n"] / len(images)
    bio = io.BytesIO()
    images[0].save(bio, format="GIF", save_all=True, append_images=images[1:],
                   duration=int(1000 * step / fps), loop=0)
    bio.seek(0)
    return bio


def animation_mp4(frames, reach, title="", fps=30):
    """MP4 of an ArmFigure animation (needs ffmpeg; temporary file)."""
    from matplotlib.animation import FFMpegWriter
    fig, ax, ref, lc, joints = _animation_figure(frames, reach, title)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "animation.mp4"
        writer = FFMpegWriter(fps=fps)
        with writer.saving(fig, str(path), dpi=100):
            for k in range(frames["n"]):
                _draw(frames, k, ref, lc, joints)
                writer.grab_frame()
        plt.close(fig)
        return io.BytesIO(path.read_bytes())


# ----------------------------------------------------------------------------- code snippet

def python_snippet(state):
    """Python code reproducing the current state with n1 only."""
    base = {k: v for k, v in state.base.to_dict().items()}
    p = {k: v for k, v in state.p.to_dict().items()}
    q = np.degrees(state.q)
    lines = ['"""N1 explorer state, reproduced with the n1 package."""',
             "import numpy as np", "",
             "from n1.params import ArmParams",
             "from n1.sweeps import scale_link_mass, evaluate",
             "from n1.metrics import with_joint_damping, mode_table", "",
             f"base = ArmParams(**{base!r})"]
    if state.link_mass_factor != 1.0:
        lines.append(f"p = scale_link_mass(base, {state.link_mass_factor!r})")
    else:
        lines.append("p = base")
    if state.damping_model != "manual":
        qr = np.degrees(state.q_ref)
        lines.append(f"p = with_joint_damping(p, {state.zeta!r}, np.radians([{qr[0]!r}, {qr[1]!r}]))")
    lines += [f"# effective parameters: {p!r}",
              f"q = np.radians([{q[0]!r}, {q[1]!r}])", "",
              "print(evaluate(p, q))"]
    if state.damping_model == "modal":
        lines.append(f'print(mode_table(q, p, "modal", {state.zeta!r}))')
    else:
        lines.append('print(mode_table(q, p, "joint"))')
    return "\n".join(lines) + "\n"
