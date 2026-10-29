"""First results of the N1 model for one parameter set: summary in the terminal, figures (PNG)
and the data behind each figure (CSV).

    python scripts/first_figures.py                 # set A, everything (about 1 min)
    python scripts/first_figures.py --preset B
    python scripts/first_figures.py --quick         # skip the slow path-A parts
    python scripts/first_figures.py --out results/first_figures

Each figure F.. names the graph of the N1 guideline it corresponds to (G..). This script is a
first, self-contained version: the thesis figures will later move to n1/plots.py (same data).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from anywhere

from n1.presets import get
from n1.dynamics import joint_positions, tcp_position
from n1.statics import motor_angles_for_equilibrium_pose
from n1.modal import modal_analysis, strain_energy_share, tcp_mode_shape
from n1.simulate import free_vibration, hammer_velocity
from n1.spectrum import response_frequencies
from n1.sweeps import sweep, scale_link_mass
from n1.metrics import (static_compliance, compliance_ellipse, with_joint_damping,
                        modal_damping, frf_tcp, frf_max_singular_value,
                        hammer_response_linear, effective_inertias, mode_table, tornado,
                        christian_estimate)
from n1.motion import point_to_point, residual_vs_duration

C1, C2, ACCENT, GREY = "#1f77b4", "#d62728", "#2ca02c", "0.6"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
deg = np.radians


class Output:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def save(self, fig, data, name):
        fig.savefig(self.folder / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        if data is not None:
            data.to_csv(self.folder / f"{name}.csv", index=False)
        print(f"  saved {name}.png" + (" + .csv" if data is not None else ""))


def draw_arm(ax, q, p, **kw):
    pts = joint_positions(q, p)
    kw.setdefault("ls", "-")
    ax.plot(pts[:, 0], pts[:, 1], marker="o", ms=4, **kw)
    return pts


# ----------------------------------------------------------------------------- figures

def f01_frequencies_vs_q2(p, out, quick):
    """G1: f1, f2 vs elbow angle, without / with payload; path-A FFT points (verification)."""
    q2s = np.arange(-150, 151, 5)
    poses = [deg([0.0, b]) for b in q2s]
    df = sweep(p, poses, m_P=[0.0, p.m_P])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for mp, ls in ((0.0, "--"), (p.m_P, "-")):
        d = df[df.m_P == mp]
        ax.plot(d.q2_deg, d.f1, ls, color=C1, label=f"mode 1, m_P = {mp:g} kg")
        ax.plot(d.q2_deg, d.f2, ls, color=C2, label=f"mode 2, m_P = {mp:g} kg")
    if not quick:
        rows = []
        for b in np.arange(-150, 151, 30):
            q = deg([0.0, b])
            t, qq, _, _ = free_vibration(q, p, qd0=hammer_velocity(q, p, [0.0, -1.0]), t_end=5.0)
            f_fft = response_frequencies(t, qq)
            rows.append({"q2_deg": float(b), "f1_fft": f_fft[0], "f2_fft": f_fft[1]})
        fft = pd.DataFrame(rows)
        ax.plot(fft.q2_deg, fft.f1_fft, "o", mfc="none", color=C1, label="non-linear sim. + FFT")
        ax.plot(fft.q2_deg, fft.f2_fft, "o", mfc="none", color=C2)
        df = df.merge(fft.assign(m_P=p.m_P), on=["q2_deg", "m_P"], how="left")
    ax.set(xlabel="elbow angle q2 [deg]", ylabel="natural frequency [Hz]",
           title=f"Natural frequencies vs configuration (q1 = 0, g = {p.g:g})")
    ax.legend(fontsize=8, ncol=2)
    out.save(fig, df, "F01_frequencies_vs_q2")
    return df


def f02_mode_shapes(p, out):
    """G7: mode shapes at three poses (amplified), TCP motion arrow, energy share."""
    poses = [0.0, 90.0, 150.0]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    rows = []
    for j, b in enumerate(poses):
        q = deg([0.0, b])
        f, phi = modal_analysis(q, p)
        e = strain_energy_share(phi, p)
        U = tcp_mode_shape(q, phi, p)
        reach = p.l1 + p.l2
        for r in range(2):
            ax = axes[r, j]
            scale = 0.2 / np.max(np.abs(phi[:, r]))             # display: largest joint swing 0.2 rad
            draw_arm(ax, q, p, color=GREY)
            for sgn, ls in ((1, "-"), (-1, ":")):
                draw_arm(ax, q + sgn * scale * phi[:, r], p, color=(C1, C2)[r], ls=ls)
            c = tcp_position(q, p)
            ax.annotate("", c + scale * U[:, r], c,
                        arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
            ax.set_title(f"q2 = {b:g} deg, mode {r + 1}: {f[r]:.2f} Hz\n"
                         f"shoulder {100 * e[0, r]:.0f} % / elbow {100 * e[1, r]:.0f} % of energy",
                         fontsize=8.5)
            ax.set_aspect("equal")
            ax.set_xlim(-0.25 * reach, 1.15 * reach)
            ax.set_ylim(-0.45 * reach, 1.15 * reach)
            ax.tick_params(labelsize=7)
            rows.append({"q2_deg": b, "mode": r + 1, "f": f[r], "phi1": phi[0, r],
                         "phi2": phi[1, r], "e_shoulder": e[0, r], "e_elbow": e[1, r],
                         "Ux": U[0, r], "Uy": U[1, r]})
    fig.suptitle("Mode shapes (grey: equilibrium, solid/dotted: +/- amplified mode, arrow: TCP)",
                 fontsize=10)
    fig.tight_layout()
    out.save(fig, pd.DataFrame(rows), "F02_mode_shapes")


def f03_energy_share(df_f01, p, out):
    """G8: share of strain energy in the shoulder gearbox for each mode vs q2."""
    d = df_f01[df_f01.m_P == p.m_P]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(d.q2_deg, d.e11, color=C1, label="mode 1")
    ax.plot(d.q2_deg, d.e12, color=C2, label="mode 2")
    ax.set(xlabel="elbow angle q2 [deg]", ylabel="share in shoulder gearbox [-]", ylim=(0, 1),
           title=f"Which gearbox does each mode load? (m_P = {p.m_P:g} kg; elbow = 1 - shoulder)")
    ax.legend()
    out.save(fig, d[["q2_deg", "e11", "e21", "e12", "e22"]], "F03_energy_share_vs_q2")


def f04_frequency_vs_inertia(p, out):
    """f-J graph (Thomsen et al. 2021, Fig. 21-25): poses and payloads collapse onto f ~ 1/sqrt(J)."""
    poses = [deg([0.0, b]) for b in range(-150, 151, 10)]
    payloads = np.linspace(0, max(p.m_P, 1.0), 5)
    df = sweep(p, poses, m_P=list(payloads))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    sc = ax.scatter(df.M11, df.f1, c=df.m_P, cmap="viridis", s=14)
    J = np.linspace(df.M11.min(), df.M11.max(), 200)
    ax.plot(J, np.sqrt(p.k1 / J) / (2 * np.pi), "k--", lw=1,
            label="elbow locked: sqrt(k1 / M11) / 2pi")
    fig.colorbar(sc, label="payload m_P [kg]")
    ax.set(xlabel="inertia seen by the shoulder M11 [kg m^2]", ylabel="f1 [Hz]",
           title="One law for pose and payload: f1 vs shoulder inertia")
    ax.legend(fontsize=8)
    out.save(fig, df[["q2_deg", "m_P", "M11", "f1", "f_lock1", "e11"]], "F04_f1_vs_inertia")


def f05_stiffness(p, out, q):
    """G3: (a) both stiffnesses scaled, (b) elbow stiffness alone with shoulder energy share."""
    lam = np.logspace(-1, 1, 41)
    rows = [dict(lam=l, **dict(zip(("f1", "f2"), modal_analysis(q, p.with_(k1=l * p.k1, k2=l * p.k2))[0])))
            for l in lam]
    a = pd.DataFrame(rows)
    rows = []
    for l in lam:
        pk = p.with_(k2=l * p.k2)
        f, phi = modal_analysis(q, pk)
        rows.append({"k2_ratio": l, "f1": f[0], "f2": f[1], "e11": strain_energy_share(phi, pk)[0, 0]})
    b = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    axes[0].loglog(a.lam, a.f1, color=C1, label="mode 1")
    axes[0].loglog(a.lam, a.f2, color=C2, label="mode 2")
    axes[0].loglog(lam, a.f1.iloc[20] * np.sqrt(lam), "k:", lw=1, label="slope 1/2")
    axes[0].set(xlabel="k / k_nominal (both joints)", ylabel="f [Hz]", title="f ~ sqrt(k)")
    axes[0].legend(fontsize=8)
    axes[1].semilogx(b.k2_ratio, b.f1, color=C1, label="mode 1")
    axes[1].semilogx(b.k2_ratio, b.f2, color=C2, label="mode 2")
    axes[1].set(xlabel="k2 / k2_nominal (k1 fixed)", ylabel="f [Hz]", title="Elbow stiffness alone")
    axes[1].legend(fontsize=8)
    axes[2].semilogx(b.k2_ratio, b.e11, color=C1)
    axes[2].set(xlabel="k2 / k2_nominal", ylabel="shoulder share of mode-1 energy", ylim=(0, 1),
                title="Mode 1 changes nature")
    fig.suptitle(f"Joint stiffness (pose q2 = {np.degrees(q[1]):g} deg, m_P = {p.m_P:g} kg)", fontsize=10)
    fig.tight_layout()
    out.save(fig, a.merge(b, left_on="lam", right_on="k2_ratio", suffixes=("_both", "_k2")),
             "F05_stiffness")


def f06_stiffness_map(p, out, q):
    """G4: map f1(k1, k2) with iso-lines."""
    k = np.logspace(3, 5, 31)
    F = np.array([[modal_analysis(q, p.with_(k1=a, k2=b))[0][0] for a in k] for b in k])
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    cs = ax.contourf(k, k, F, levels=20, cmap="viridis")
    ax.contour(k, k, F, levels=10, colors="w", linewidths=0.5)
    ax.plot(p.k1, p.k2, "r*", ms=12, label="nominal")
    ax.set(xscale="log", yscale="log", xlabel="k1 shoulder [N m/rad]", ylabel="k2 elbow [N m/rad]",
           title=f"f1 [Hz] (q2 = {np.degrees(q[1]):g} deg, m_P = {p.m_P:g} kg)")
    fig.colorbar(cs, label="f1 [Hz]")
    ax.legend(fontsize=8)
    K1, K2 = np.meshgrid(k, k)
    out.save(fig, pd.DataFrame({"k1": K1.ravel(), "k2": K2.ravel(), "f1": F.ravel()}), "F06_map_f1_k1_k2")


def f07_frf(p, out, zeta=0.02):
    """G10: TCP receptance (largest singular value) for three poses, modal damping zeta."""
    freqs = np.linspace(0.2, 80, 3000)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    data = {"f [Hz]": freqs}
    for b, c in ((0.0, C1), (90.0, ACCENT), (150.0, C2)):
        sv = frf_max_singular_value(frf_tcp(deg([0.0, b]), p, freqs, zeta))
        ax.semilogy(freqs, sv * 1e6, color=c, label=f"q2 = {b:g} deg")
        data[f"max_sv_q2_{b:g} [um/N]"] = sv * 1e6
    ax.set(xlabel="frequency [Hz]", ylabel="max |H| at TCP [um/N]",
           title=f"TCP receptance, worst force direction (zeta = {zeta:g} modal, assumed)")
    ax.legend()
    out.save(fig, pd.DataFrame(data), "F07_frf_tcp")


def f08_compliance_ellipses(p, out):
    """G11: static compliance ellipses at the TCP for several poses."""
    fig, ax = plt.subplots(figsize=(6, 5))
    rows = []
    cmax_all = []
    poses = [deg([q1, q2]) for q1, q2 in ((0, 0), (30, 60), (60, 100), (0, 90), (-20, 140), (45, 30))]
    for q in poses:
        cmax_all.append(compliance_ellipse(static_compliance(q, p))[0])
    scale = 0.12 * (p.l1 + p.l2) / max(cmax_all)
    for q in poses:
        cmax, cmin, ang = compliance_ellipse(static_compliance(q, p))
        draw_arm(ax, q, p, color=GREY, lw=1)
        c = tcp_position(q, p)
        ax.add_patch(Ellipse(c, 2 * scale * cmax, 2 * scale * cmin, angle=np.degrees(ang),
                             fc=C1, alpha=0.35, ec=C1))
        rows.append({"q1_deg": np.degrees(q[0]), "q2_deg": np.degrees(q[1]), "x": c[0], "y": c[1],
                     "C_max [um/N]": cmax * 1e6, "C_min [um/N]": cmin * 1e6, "angle_deg": np.degrees(ang)})
    ax.set_aspect("equal")
    ax.set(xlabel="x [m]", ylabel="y [m]",
           title=f"Static compliance ellipses at the TCP (scale: {1e6 / scale * 0.1:.0f} um/N per 0.1 m)")
    out.save(fig, pd.DataFrame(rows), "F08_compliance_ellipses")


def f09_cartesian_map(p, out):
    """Bottin et al. 2020 Fig. 14-16 style: f1 over the TCP plane, both elbow branches."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    rows = []
    for ax, sign, name in ((axes[0], 1, "q2 > 0"), (axes[1], -1, "q2 < 0")):
        pts, fs = [], []
        for q1 in np.arange(-60, 91, 3):
            for q2 in np.arange(5, 151, 3):
                q = deg([q1, sign * q2])
                try:
                    f = modal_analysis(q, p)[0][0]
                except RuntimeError:
                    continue
                pts.append(tcp_position(q, p))
                fs.append(f)
                rows.append({"branch": name, "q1_deg": q1, "q2_deg": sign * q2,
                             "x": pts[-1][0], "y": pts[-1][1], "f1": f})
        pts = np.array(pts)
        tc = ax.tricontourf(pts[:, 0], pts[:, 1], fs, levels=20, cmap="viridis")
        ax.tricontour(pts[:, 0], pts[:, 1], fs, levels=10, colors="w", linewidths=0.4)
        draw_arm(ax, deg([30.0, sign * 60.0]), p, color="k", lw=2)
        ax.set_aspect("equal")
        ax.set(xlabel="x_TCP [m]", title=f"f1 [Hz], branch {name}")
    axes[0].set_ylabel("y_TCP [m]")
    fig.colorbar(tc, ax=axes, label="f1 [Hz]")
    fig.suptitle(f"First natural frequency over the workspace (m_P = {p.m_P:g} kg, q1 in [-60, 90] deg)",
                 fontsize=10)
    out.save(fig, pd.DataFrame(rows), "F09_cartesian_map_f1")


def f10_mass(p, out, q):
    """G5: payload and link mass (published lightweighting factors marked)."""
    mp = np.linspace(0, max(p.m_P, 1.0), 21)
    a = pd.DataFrame([dict(m_P=m, **dict(zip(("f1", "f2"), modal_analysis(q, p.with_(m_P=m))[0])))
                      for m in mp])
    lam = np.linspace(0.15, 1.0, 35)
    b = pd.DataFrame([dict(link_mass_factor=l, **dict(zip(("f1", "f2"),
                      modal_analysis(q, scale_link_mass(p, l))[0]))) for l in lam])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(a.m_P, a.f1, color=C1, label="mode 1")
    axes[0].plot(a.m_P, a.f2, color=C2, label="mode 2")
    axes[0].set(xlabel="payload m_P [kg]", ylabel="f [Hz]", title="Payload")
    axes[0].legend(fontsize=8)
    axes[1].plot(b.link_mass_factor, b.f1, color=C1, label="mode 1")
    axes[1].plot(b.link_mass_factor, b.f2, color=C2, label="mode 2")
    for x, lab in ((0.17, "Hubert 2025b"), (0.71, "Alshihabi"), (0.8, "SureROB -20 %"), (0.84, "Sathuluri")):
        axes[1].axvline(x, color=GREY, lw=0.8, ls=":")
        axes[1].text(x, 0.03, lab, rotation=90, va="bottom", ha="right", fontsize=7,
                     transform=axes[1].get_xaxis_transform())
    axes[1].set(xlabel="link mass factor (same geometry, k fixed)", ylabel="f [Hz]",
                title="Lighter links at fixed joint stiffness: f rises")
    fig.suptitle(f"Mass (pose q2 = {np.degrees(q[1]):g} deg)", fontsize=10)
    fig.tight_layout()
    out.save(fig, pd.concat([a.assign(sweep="payload"), b.assign(sweep="link_mass")]), "F10_mass")


def f11_tornado(p, out, q):
    """G6: effect of +/- 20 % on each parameter on f1."""
    names = ["k1", "k2", "m1", "m2", "lc1", "lc2", "Ic1", "Ic2", "l1", "l2", "m_P"]
    df = tornado(p, q, names, spread=0.2)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(df))[::-1]
    ax.barh(y, 100 * df.rel_low, color=C2, alpha=0.7, label="-20 %")
    ax.barh(y, 100 * df.rel_high, color=C1, alpha=0.7, label="+20 %")
    labels = {"lc1": "lc1 (CoM 1)", "lc2": "lc2 (CoM 2)", "Ic1": "Ic1 (inertia 1)",
              "Ic2": "Ic2 (inertia 2)"}
    ax.set_yticks(y, [labels.get(n, n) for n in df.parameter])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="change of f1 [%]",
           title=f"Which parameter matters for f1? (q2 = {np.degrees(q[1]):g} deg, m_P = {p.m_P:g} kg)")
    ax.legend(fontsize=8)
    out.save(fig, df, "F11_tornado_f1")


def f12_hammer(p_damped, out, q):
    """Hammer blow at the TCP (1 N s, downwards): TCP displacement and per-mode contributions."""
    f, phi = modal_analysis(q, p_damped)
    z = modal_damping(f, phi, p_damped, "joint")
    t = np.linspace(0, 2.0, 4001)
    alpha, per_mode = hammer_response_linear(q, p_damped, [0.0, -1.0], t, z)
    from n1.dynamics import tcp_jacobian
    J = tcp_jacobian(q, p_damped)
    tcp = J @ alpha
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5), sharex=True)
    axes[0].plot(t, 1e3 * tcp[0], label="x")
    axes[0].plot(t, 1e3 * tcp[1], label="y")
    axes[0].set(ylabel="TCP displacement [mm]", title=f"Hammer blow 1 N s downwards at the TCP "
                f"(zeta1 = {z[0]:.3f}, zeta2 = {z[1]:.3f}, joint damping)")
    axes[0].legend(fontsize=8)
    for r, c in enumerate((C1, C2)):
        u = J @ phi[:, r]
        u = u / np.linalg.norm(u)                    # each mode moves the TCP along a fixed line
        axes[1].plot(t, 1e3 * u @ (J @ per_mode[r]), color=c,
                     label=f"mode {r + 1} ({f[r]:.1f} Hz)")
    axes[1].set(xlabel="time [s]", ylabel="TCP motion of each mode [mm]")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    out.save(fig, pd.DataFrame({"t": t, "tcp_x [m]": tcp[0], "tcp_y [m]": tcp[1]}), "F12_hammer_response")


def f13_point_to_point(p_damped, out, quick):
    """G13: point-to-point motion q2 30 -> 90 deg: TCP deviation, residual vs T f1."""
    qA, qB = deg([0.0, 30.0]), deg([0.0, 90.0])
    r = point_to_point(p_damped, qA, qB, 1.0, t_after=3.0, band=5e-4)
    durations = np.linspace(0.6, 2.4, 7 if quick else 19)
    res = residual_vs_duration(p_damped, qA, qB, durations, t_after=1.0, band=5e-4)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(r.t, 1e3 * np.linalg.norm(r.deviation, axis=0), color=C1)
    axes[0].axvline(r.T, color=GREY, ls="--", lw=1)
    axes[0].text(r.T, axes[0].get_ylim()[1], " motors stop", va="top", fontsize=8)
    axes[0].set(xlabel="time [s]", ylabel="|TCP - rigid TCP| [mm]",
                title=f"q2: 30 -> 90 deg in {r.T:g} s (residual {1e3 * r.residual:.2f} mm, "
                      f"settling to 0.5 mm: {r.settling_time:.2f} s)")
    axes[1].semilogy(res["T*f1 [-]"], 1e3 * res["residual [m]"], "o-", color=C2)
    axes[1].set(xlabel="T * f1(end pose) [-]", ylabel="residual vibration [mm]",
                title="Residual vibration vs motion duration")
    fig.tight_layout()
    out.save(fig, res, "F13_point_to_point")
    r.to_frame().to_csv(out.folder / "F13_point_to_point_time_history.csv", index=False)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="A", choices=["A", "B"])
    ap.add_argument("--quick", action="store_true", help="skip / shorten the path-A computations")
    ap.add_argument("--out", default="results/first_figures")
    ap.add_argument("--zeta", type=float, default=0.02, help="damping ratio (assumed)")
    args = ap.parse_args()

    p = get(args.preset)
    q_ref = deg([0.0, 90.0])
    out = Output(Path(args.out) / f"set_{args.preset}")
    t0 = time.perf_counter()

    print(p.summary())
    print("\nMode table at q = (0, 90 deg), modal damping zeta =", args.zeta)
    print(mode_table(q_ref, p, "modal", args.zeta).round(4).to_string(index=False))
    for b in (0.0, 90.0):
        q = deg([0.0, b])
        f = modal_analysis(q, p)[0]
        print(f"q2 = {b:5.1f} deg: f = {f[0]:.3f} / {f[1]:.3f} Hz, "
              f"Christian estimate {christian_estimate(q, p):.3f} Hz, "
              f"M11 = {effective_inertias(q, p)['M11']:.3f} kg m^2")
    print(f"\nFigures -> {out.folder}")

    df01 = f01_frequencies_vs_q2(p, out, args.quick)
    f02_mode_shapes(p, out)
    f03_energy_share(df01, p, out)
    f04_frequency_vs_inertia(p, out)
    f05_stiffness(p, out, q_ref)
    f06_stiffness_map(p, out, q_ref)
    f07_frf(p, out, args.zeta)
    f08_compliance_ellipses(p, out)
    f09_cartesian_map(p, out)
    f10_mass(p, out, q_ref)
    f11_tornado(p, out, q_ref)
    p_damped = with_joint_damping(p, args.zeta, q_ref)
    f12_hammer(p_damped, out, q_ref)
    f13_point_to_point(p_damped, out, args.quick)

    if not args.quick and "f1_fft" in df01:
        d = df01.dropna(subset=["f1_fft"])
        err = np.max(np.abs(np.r_[d.f1_fft / d.f1, d.f2_fft / d.f2] - 1))
        print(f"\nVerification path A (FFT) vs path B (modal): max relative gap {err:.1e}")
    print(f"Done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
