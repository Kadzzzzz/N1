"""N1: all figures and tables of the report (Q1 to Q4). Run from the repository root:
    python main.py
PAPER = True: figures made at their printed size (plots.SIZES) for the LaTeX report, no
titles (the captions carry them), written as figures/<name>.pdf (vector, included by LaTeX)
and figures/<name>.png. PAPER = False: screen figures with titles, as before.
Tables and the data of each figure: results/<name>.csv (no window)."""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                         # no window: figures are only written to files
import matplotlib.pyplot as plt

from n1.params import set_A
from n1.sweeps import sweep, relative_to, scale_links
from n1.modal import frf_tcp, modal_analysis
from n1.simulate import peak_frequencies
from n1 import plots


# =============================================================================
# Settings and helpers
# =============================================================================
PAPER = True                                  # True: report figures; False: screen figures
FIG_DIR = "figures" if PAPER else "results"   # where the figures go (LaTeX: figures/)
plots.use_style("paper" if PAPER else "screen")
p = set_A()                                   # nominal arm (Hubert et al. 2025a)
PAYLOADS = [0, 4, 8, 12, 16]                  # [kg]
POSES = [0, 90, 150]                          # elbow angles [deg]: stretched, bent, after veering
Q2 = np.linspace(-180, 180, 361)              # full elbow range [deg], step 1 deg
ANGLES = [0, 45, 90, 120, 150, 180]           # angles of the extract tables [deg]
K_NOM = p.k1                                  # nominal joint stiffness (k1 = k2) [N m/rad]
RATIOS = np.logspace(-1, 2, 121)              # k / k_nom from 0.1 to 100
M_LOAD = 16                                   # payload of the stiffness and mass sweeps [kg]

plots.LABELS.update({                         # axis labels of the new columns
    "k1_ratio": r"shoulder stiffness $k_1/k_{nom}$ [-]",
    "k2_ratio": r"elbow stiffness $k_2/k_{nom}$ [-]",
    "k1_over_k2": r"stiffness ratio $k_1/k_2$ [-]",
    "f_Hz": "excitation frequency [Hz]",
    "h_peak1": "peak of mode 1 [mm/N]",
    "h_peak2": "peak of mode 2 [mm/N]",
    "Sh1": r"shoulder sensitivity of the highest peak $S^h_1$ [-]",
})
if PAPER:                                     # shorter labels: the figures are 77 mm wide
    plots.LABELS.update({
        "q1_deg": r"$q_1$ [deg]", "q2_deg": r"$q_2$ [deg]", "m_P": r"$m_P$ [kg]",
        "k1_ratio": r"$k_1/k_\mathrm{nom}$ [-]", "k2_ratio": r"$k_2/k_\mathrm{nom}$ [-]",
        "k1_over_k2": r"$k_1/k_2$", "mass_factor": r"link mass factor $\lambda$ [-]",
        "f_Hz": "frequency [Hz]", "Sh1": r"$S^h_1$ [-]",
    })

FREQ = "natural frequency [Hz]"
LEG = dict(legend="top", compact=True)        # legend of the half-width figures


def T(text):
    """Figure title: kept on screen, removed in the report (the caption replaces it)."""
    return None if PAPER else text


def size(kind):
    """'full' or 'half' in the report, screen size otherwise."""
    return kind if PAPER else None


def legend_kw():
    """Legend options: compact, above the axes in the report; as before on screen."""
    return LEG if PAPER else {}


def save_png(fig, name, df=None, folder="results"):
    """Write FIG_DIR/name.png (+ name.pdf in the report) and, if df is given,
    folder/name.csv; then close the figure. The name is kept for the existing calls."""
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=300, bbox_inches="tight")
    if PAPER:
        fig.savefig(os.path.join(FIG_DIR, name + ".pdf"), bbox_inches="tight")
    if df is not None:
        df.to_csv(os.path.join(folder, name + ".csv"), index=False)
    plt.close(fig)


def save_table(table, name, folder="results"):
    """Print a table and write folder/name.csv."""
    os.makedirs(folder, exist_ok=True)
    print(f"\n{name}\n{table}")
    table.to_csv(os.path.join(folder, name + ".csv"))


# =============================================================================
# Q1: influence of the configuration (pose, payload) on the natural frequencies
# =============================================================================
df_q2 = sweep(p, q2=Q2, m_P=PAYLOADS)         # one row per (q2, payload)
fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P", ylabel=FREQ,
                  size=size("full"), compact=PAPER)
save_png(fig, "F1_frequencies_vs_elbow_angle", df_q2)

extract = df_q2[df_q2["q2_deg"].isin(ANGLES)]
save_table(extract.pivot_table(index="q2_deg", columns="m_P", values=["f1", "f2"]).round(2),
           "F1_table_extract")

for m in PAYLOADS:                            # gravity stiffness / joint stiffness
    A, B = p.with_(m_P=m).gravity_coeffs
    print(f"m_P = {m:2d} kg: g(A+B)/k1 = {p.g * (A + B) / p.k1:.1%}, g B/k2 = {p.g * B / p.k2:.1%}")

for q2 in [0, 90]:                            # shoulder angle: only acts through gravity
    df_q1 = sweep(p, q1=Q2, q2=q2, m_P=PAYLOADS)
    fig = plots.lines(df_q1, "q1_deg", ["f1", "f2"], by="m_P",
                      ylabel=FREQ, title=T(f"$q_2$ = {q2}°"), size=size("half"), **legend_kw())
    fig.axes[0].set_ylim(bottom=0)
    save_png(fig, f"F1b_frequencies_vs_shoulder_angle_q2_{q2}", df_q1)


# =============================================================================
# Q2: influence of the joint stiffness on the natural frequencies
# =============================================================================
def add_stiffness_sensitivities(df):
    """S11 = e11/2 (mode 1, shoulder), S21 = e12/2 (mode 2, shoulder); elbow = 1/2 - S."""
    df = df.copy()
    df["S11"] = df["e11"] / 2
    df["S21"] = df["e12"] / 2
    return df


# F2a / F2b: f1, f2 vs k1, then vs k2 (other stiffness nominal), 3 poses, 16 kg, log-log
for joint in (1, 2):
    df_k = sweep(p, q2=POSES, m_P=M_LOAD, **{f"k{joint}": RATIOS * K_NOM})
    df_k[f"k{joint}_ratio"] = df_k[f"k{joint}"] / K_NOM
    fig = plots.lines(df_k, f"k{joint}_ratio", ["f1", "f2"], by="q2_deg", logx=True,
                      ylabel=FREQ, title=T(f"$m_P$ = {M_LOAD} kg"), size=size("half"), **legend_kw())
    fig.axes[0].set_yscale("log")
    fig.axes[0].axvline(1.0, color="0.4", lw=0.8, ls=":")       # set A
    save_png(fig, f"F2{'ab'[joint - 1]}_frequencies_vs_k{joint}", df_k)

# F2c / F2d: shoulder sensitivity of mode 1 and mode 2 vs q2, 5 payloads (sweep of Q1)
df_S = add_stiffness_sensitivities(df_q2)
for col, mode, name in [("S11", 1, "F2c_sensitivity_mode1_vs_elbow_angle"),
                        ("S21", 2, "F2d_sensitivity_mode2_vs_elbow_angle")]:
    fig = plots.lines(df_S, "q2_deg", col, by="m_P",
                      ylabel=fr"shoulder sensitivity $S_{{{mode},1}}$ [-]",
                      title=T(fr"mode {mode}: % change of $f_{mode}$ per % change of $k_1$"),
                      size=size("half"), **legend_kw())
    fig.axes[0].set_ylim(-0.02, 0.52)
    fig.axes[0].axhline(0.25, color="0.4", lw=0.8, ls=":")      # above: shoulder dominates
    save_png(fig, name, df_S)

extract = df_S[df_S["q2_deg"].isin(ANGLES)]
save_table(extract.pivot_table(index="q2_deg", columns="m_P", values=["S11", "S21"]).round(3),
           "F2cd_table_extract")

# T2: same ratio k1 = k2, different levels (1e3 ... 1e6 N m/rad)
df_lvl = add_stiffness_sensitivities(sweep(p, q2=POSES, m_P=M_LOAD, stiffness_factor=[0.1, 1, 10, 100]))
save_table(df_lvl.pivot_table(index="k1", columns="q2_deg", values="S11").round(3),
           "T2_sensitivity_vs_stiffness_level")

# F2e: same level, different ratios k1/k2 (k2 = k_nom)
df_rat = add_stiffness_sensitivities(sweep(p, q2=Q2, m_P=M_LOAD, k1=[r * K_NOM for r in (0.3, 1, 3)]))
df_rat["k1_over_k2"] = df_rat["k1"] / df_rat["k2"]
fig = plots.lines(df_rat, "q2_deg", "S11", by="k1_over_k2",
                  ylabel=r"shoulder sensitivity $S_{1,1}$ [-]",
                  title=T(f"mode 1, $m_P$ = {M_LOAD} kg, $k_2 = k_{{nom}}$"),
                  size=size("full"), compact=PAPER)
fig.axes[0].set_ylim(-0.02, 0.52)
fig.axes[0].axhline(0.25, color="0.4", lw=0.8, ls=":")
save_png(fig, "F2e_sensitivity_vs_elbow_angle_stiffness_ratio", df_rat)
save_table(df_rat[df_rat["q2_deg"].isin(POSES)].pivot_table(
    index="k1_over_k2", columns="q2_deg", values="S11").round(3), "T2_sensitivity_vs_stiffness_ratio")


# =============================================================================
# Q3: influence of the link mass on the natural frequencies (joint stiffness constant)
# Set A as given: actuator masses are lumped in m1, m2 ("link" = tube + actuator).
# =============================================================================
BODIES = {"link1": "link 1", "link2": "link 2", "payload": "payload"}


def scale_one_link(arm, link, factor):
    """Only link 1 or only link 2 lighter (mass and inertia), same geometry and stiffness."""
    if link == 1:
        return arm.with_(m1=factor * arm.m1, Ic1=factor * arm.Ic1)
    return arm.with_(m2=factor * arm.m2, Ic2=factor * arm.Ic2)


# F3a: both links lighter, f1 / f1_nom vs mass factor, one figure per pose
df3a = sweep(p, q2=POSES, m_P=PAYLOADS, mass_factor=np.linspace(0.2, 1.0, 81))
df3a["f1_rel"] = relative_to(df3a, "f1", {"mass_factor": 1.0}, by=["q2_deg", "m_P"])
for q2 in POSES:
    sub = df3a[df3a["q2_deg"] == q2]
    fig = plots.lines(sub, "mass_factor", "f1_rel", by="m_P",
                      ylabel=r"$f_1/f_{1,\mathrm{nom}}$ [-]", title=T(fr"$q_2 = {q2}^\circ$"),
                      size=size("half"), **legend_kw())
    save_png(fig, f"F3a_f1_vs_link_mass_factor_q2_{q2}", sub)

# F3b: mass sensitivity S_m = -kin/2 of each body vs q2, one figure per body and mode
df3b = df_q2.copy()
for b, name in BODIES.items():
    for r in (1, 2):
        df3b[f"Sm_{b}_{r}"] = -0.5 * df3b[f"kin_{b}_{r}"]
        symbol = {"link1": "1", "link2": "2", "payload": "P"}[b]
        fig = plots.lines(df3b, "q2_deg", f"Sm_{b}_{r}", by="m_P",
                          ylabel=(fr"$S^m_{{{r},{symbol}}}$ ({name}) [-]" if PAPER
                                  else f"mass sensitivity of the {name}, mode {r} [-]"),
                          title=T(f"% change of $f_{r}$ per % change of the {name} mass"),
                          size=size("half"), **legend_kw())
        fig.axes[0].set_ylim(-0.52, 0.02)
        save_png(fig, f"F3b_mass_sensitivity_{b}_mode{r}_vs_elbow_angle", df3b)

# T3: -20 % on link 1 only, link 2 only, both -> change of f1 [%]; finite-difference check
rows = []
for m_P in PAYLOADS:
    arm0 = p.with_(m_P=m_P)
    for q2 in POSES:
        nom = sweep(arm0, q2=q2).iloc[0]
        row = {"m_P": m_P, "q2_deg": q2, "f1_nom": nom.f1, "kin_payload_1": nom.kin_payload_1}
        lighter = {"link1": scale_one_link(arm0, 1, 0.8),
                   "link2": scale_one_link(arm0, 2, 0.8),
                   "both": scale_links(arm0, 0.8)}
        for name, arm in lighter.items():
            row[f"df1_{name}_pct"] = 100 * (sweep(arm, q2=q2).iloc[0].f1 / nom.f1 - 1)
        for link in (1, 2):
            f_h = sweep(scale_one_link(arm0, link, 1.0001), q2=q2).iloc[0].f1
            row[f"Sm_link{link}_fd"] = np.log(f_h / nom.f1) / np.log(1.0001)
            row[f"Sm_link{link}_kin"] = -0.5 * nom[f"kin_link{link}_1"]
        rows.append(row)
save_table(pd.DataFrame(rows).round(4), "T3_link_mass_minus20pct")


# =============================================================================
# Q4: vibration amplitude at the TCP = height of the FRF peaks
# Linearised model, modal superposition (Mousavi et al. 2018 eq. 6), zeta = 2 % for every
# mode (Bottin et al. 2020 p. 11), frequency range 0-100 Hz (Bottin et al. 2020 Fig. 7-11).
# =============================================================================
ZETA = 0.02
FREQS = np.arange(0.01, 100.0, 0.002)         # [Hz]; step << peak width 2 zeta f (0.05 Hz at 1.3 Hz)


def frf_worst(q, arm):
    """TCP displacement per force in the worst direction [m/N], one value per FREQS: largest
    singular value of the 2x2 receptance H(f) of modal.frf_tcp (force x,y -> displacement x,y).
    q: pose [rad]."""
    H = frf_tcp(q, arm, FREQS, ZETA)                            # (n_freqs, 2, 2) complex
    return np.linalg.svd(H, compute_uv=False)[:, 0]


def peak_columns(arm, q):
    """Extra columns for sweep(..., extra=peak_columns): peak of each mode on the worst-direction
    FRF. The peaks are read with simulate.peak_frequencies (parabolic refinement), then each
    detected peak is assigned to the mode whose natural frequency is the closest (relative
    distance). f_peak{r}, h_peak{r} [Hz, mm/N] for mode r = 1, 2; NaN if no peak of mode r is
    found below 100 Hz (mode above the range, or two peaks merged near the veering)."""
    f, A = peak_frequencies(FREQS, frf_worst(q, arm), n_peaks=2, fmin=0.0, prominence_db=3.0)
    fn, _ = modal_analysis(q, arm)                      # natural frequencies f1, f2 [Hz]
    row = {"f_peak1": np.nan, "h_peak1": np.nan, "f_peak2": np.nan, "h_peak2": np.nan}
    for fp, Ap in zip(f, A):
        r = int(np.argmin(np.abs(fp - fn) / fn)) + 1     # closest mode: 1 or 2
        if np.isnan(row[f"h_peak{r}"]) or 1e3 * Ap > row[f"h_peak{r}"]:
            row[f"f_peak{r}"] = fp
            row[f"h_peak{r}"] = 1e3 * Ap
    return row


def plot_peaks(df, x, title, logx=False):
    """Peak of mode 1 (solid) and of mode 2 (dashed) vs x, one colour per pose."""
    return plots.lines(df, x, ["h_peak1", "h_peak2"], by="q2_deg", logx=logx,
                       ylabel="peak height [mm/N]" if PAPER else "peak of the FRF, worst direction [mm/N]",
                       title=T(title), size=size("half"), ylabels=["mode 1", "mode 2"], **legend_kw())


# F4a / F4b: what an FRF looks like, and the quick effect of k1 and of the link mass
examples = {
    "F4a_frf_vs_k1": ("k1_ratio", {r: p.with_(m_P=M_LOAD, k1=r * K_NOM) for r in (0.5, 1.0, 2.0)}),
    "F4b_frf_vs_link_mass": ("mass_factor", {m: scale_links(p.with_(m_P=M_LOAD), m) for m in (0.5, 1.0)}),
}
for name, (col, arms) in examples.items():
    df_frf = pd.concat([pd.DataFrame({"f_Hz": FREQS, "amp_mm_per_N": 1e3 * frf_worst(np.radians([0, 90]), arm), col: v})
                        for v, arm in arms.items()], ignore_index=True)
    fig = plots.lines(df_frf, "f_Hz", "amp_mm_per_N", by=col,
                      ylabel="receptance [mm/N]" if PAPER else "TCP displacement per force, worst direction [mm/N]",
                      title=T(fr"FRF at the TCP, $q_2 = 90^\circ$, $m_P$ = {M_LOAD} kg, $\zeta$ = {ZETA:.0%}"),
                      size=size("half"), **legend_kw())
    fig.axes[0].set_yscale("log")
    save_png(fig, name, df_frf)

# F4c / F4d: peak heights vs k1, then vs k2 (other stiffness nominal), 3 poses, 0 and 16 kg
for m_P in (0, M_LOAD):
    for joint in (1, 2):
        df_k = sweep(p, q2=POSES, m_P=m_P, extra=peak_columns, **{f"k{joint}": RATIOS * K_NOM})
        df_k[f"k{joint}_ratio"] = df_k[f"k{joint}"] / K_NOM
        fig = plot_peaks(df_k, f"k{joint}_ratio", fr"$m_P$ = {m_P} kg, $\zeta$ = {ZETA:.0%}", logx=True)
        fig.axes[0].set_yscale("log")
        fig.axes[0].axvline(1.0, color="0.4", lw=0.8, ls=":")   # set A
        save_png(fig, f"F4{'cd'[joint - 1]}_peak_vs_k{joint}_mP{m_P}", df_k)
        print(f"\nk{joint}, {m_P} kg: max |f_peak - f_n| = "
              f"{np.nanmax(np.abs(df_k['f_peak1'] - df_k['f1'])):.3f} Hz (mode 1), "
              f"{np.nanmax(np.abs(df_k['f_peak2'] - df_k['f2'])):.3f} Hz (mode 2); missing peaks: "
              f"{df_k['h_peak1'].isna().sum()} (mode 1), {df_k['h_peak2'].isna().sum()} (mode 2)")

# F4e: peak heights vs link mass factor (both links), 3 poses, 0 and 16 kg
df_m = sweep(p, q2=POSES, m_P=[0, M_LOAD], mass_factor=np.linspace(0.2, 1.0, 41), extra=peak_columns)
for m_P in (0, M_LOAD):
    sub = df_m[df_m["m_P"] == m_P]
    fig = plot_peaks(sub, "mass_factor", fr"$m_P$ = {m_P} kg, joint stiffness constant, $\zeta$ = {ZETA:.0%}")
    fig.axes[0].set_ylim(bottom=0)                              # a constant must look constant
    save_png(fig, f"F4e_peak_vs_link_mass_mP{m_P}", sub)
save_table(df_m.groupby(["m_P", "q2_deg"])["h_peak1"]
           .agg(lambda h: (h.max() - h.min()) / h.mean()).round(4), "T4_peak1_variation_with_link_mass")

# F4f: peak heights vs payload, 3 poses
df_p = sweep(p, q2=POSES, m_P=np.linspace(0, 16, 17), extra=peak_columns)
fig = plot_peaks(df_p, "m_P", fr"set A, $\zeta$ = {ZETA:.0%}")
fig.axes[0].set_ylim(bottom=0)
save_png(fig, "F4f_peak_vs_payload", df_p)

# F4g: which joint matters for the amplitude, over the whole workspace (counterpart of F2c).
# S^h_1 = -d ln h_max / d ln k1: % increase of the highest peak per % decrease of the shoulder
# stiffness (finite difference, k1 x 1.01). For g = 0, S^h_1 + S^h_2 = 1 (uniform scaling:
# h ~ 1/k), so the elbow sensitivity is 1 - S^h_1. Dashed: share of the shoulder in the static
# compliance, AC^2 / (AC^2 + l2^2) for k1 = k2 (lever arms, payload independent).
def highest_peak(arm, q):
    """Height of the highest peak of the worst-direction FRF [m/N]."""
    f, A = peak_frequencies(FREQS, frf_worst(q, arm), n_peaks=1, fmin=0.0, prominence_db=3.0)
    return A[0]


def shoulder_sensitivity(arm, q):
    """Extra column for sweep: S^h_1 by finite difference on k1 (+1 %)."""
    h0 = highest_peak(arm, q)
    h1 = highest_peak(arm.with_(k1=1.01 * arm.k1), q)
    return {"h_max": 1e3 * h0, "Sh1": -np.log(h1 / h0) / np.log(1.01)}


df_S4 = sweep(p, q2=np.linspace(-180, 180, 121), m_P=PAYLOADS, extra=shoulder_sensitivity)
fig = plots.lines(df_S4, "q2_deg", "Sh1", by="m_P",
                  title=T(r"% increase of the highest peak per % decrease of $k_1$ (elbow: $1 - S^h_1$)"),
                  size=size("full"), compact=PAPER)
ax = fig.axes[0]
q2 = np.radians(Q2)
AC2 = p.l1**2 + p.l2**2 + 2 * p.l1 * p.l2 * np.cos(q2)         # squared lever arm of the shoulder
ax.plot(Q2, AC2 / (AC2 + p.l2**2), "k--", lw=1.2)               # keeps the legend of plots.lines
if not PAPER:                                                   # in the report: in the caption
    ax.text(0, -0.6, "dashed: shoulder share of the\nstatic compliance (lever arms)", ha="center", fontsize=8)
ax.axhline(0.5, color="0.4", lw=0.8, ls=":")                    # above: shoulder dominates
save_png(fig, "F4g_peak_sensitivity_shoulder_vs_elbow_angle", df_S4)
extract = df_S4[df_S4["q2_deg"].isin([0, 90, 120, 150, 180])]
save_table(extract.pivot_table(index="q2_deg", columns="m_P", values="Sh1").round(3),
           "T4_peak_sensitivity_shoulder")

print(f"\nDone: figures in {FIG_DIR}/, tables and data in results/")
