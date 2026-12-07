"""N1 - examples shown in the SureROB presentation of the model.

Run from the root of the N1 repository (after `pip install -e .`):
    python workshop_examples.py

Writes, for each example, a PNG figure and the CSV table behind it in workshop_results/.
Each example block is the code shown on the slides; only the plotting style is extra.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # no window: figures are written to files
import matplotlib.pyplot as plt

from n1.params import set_A
from n1.sweeps import evaluate, sweep
from n1.modal import frf_tcp
from n1 import plots

OUT = "workshop_results"
os.makedirs(OUT, exist_ok=True)

# Presentation style: the package style, with larger text and figures for slides
plots.use_style("screen")
plt.rcParams.update({"font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 13, "legend.title_fontsize": 13,
                     "lines.linewidth": 2.4, "savefig.dpi": 220})
FIGSIZE = (8.0, 5.0)


def save(fig, name, df):
    """PNG figure + CSV of its data in OUT/, then close the figure."""
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", transparent=False)
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    plt.close(fig)


# =============================================================================
# 0. One arm, one pose
# =============================================================================
p = set_A()                                  # UR16e-based arm, 16 kg payload
q = np.radians([0, 90])                      # pose: q1 = 0 deg, q2 = 90 deg
row = evaluate(p, q)                         # one row: inputs + outputs
print(f"f1 = {row['f1']:.2f} Hz, f2 = {row['f2']:.2f} Hz")      # 4.60 Hz, 11.61 Hz

p_soft = p.with_(k1=5e3)                     # same arm, softer shoulder gear
print(f"softer shoulder: f1 = {evaluate(p_soft, q)['f1']:.2f} Hz")


# =============================================================================
# Example 1: natural frequencies vs elbow angle, five payloads
# =============================================================================
p = set_A()
df1 = sweep(p, q2=np.linspace(-180, 180, 361),       # elbow angle [deg]
               m_P=[0, 4, 8, 12, 16])                # payload [kg]

fig = plots.lines(df1, "q2_deg", ["f1", "f2"], by="m_P", compact=True,
                  ylabel="natural frequency [Hz]")
fig.set_size_inches(*FIGSIZE)
fig.tight_layout()
save(fig, "ex1_frequencies_vs_elbow_angle", df1)


# =============================================================================
# Example 2: first natural frequency vs shoulder stiffness, three poses
# =============================================================================
p = set_A()                                          # 16 kg, k2 = 1e4 N m/rad
df2 = sweep(p, q2=[0, 90, 150],                      # three poses [deg]
               k1=np.geomspace(1e3, 1e6, 61))        # shoulder stiffness [N m/rad]

fig = plots.lines(df2, "k1", "f1", by="q2_deg", logx=True, compact=True,
                  legend="inside", ylabel=r"first natural frequency $f_1$ [Hz]")
ax = fig.axes[0]
ax.set_yscale("log")
ax.set_yticks([1, 2, 4, 8], labels=["1", "2", "4", "8"])
ax.minorticks_off()
ax.axvline(p.k1, color="0.4", lw=1.2, ls=":")        # nominal stiffness of set A
fig.set_size_inches(*FIGSIZE)
fig.tight_layout()
save(fig, "ex2_f1_vs_shoulder_stiffness", df2)


# =============================================================================
# Example 3: frequency response at the TCP for three shoulder stiffnesses
# =============================================================================
p = set_A()
q = np.radians([0, 90])
freqs = np.linspace(0.5, 40, 2000)                   # excitation frequency [Hz]

rows = []
for factor in [0.5, 1.0, 2.0]:
    arm = p.with_(k1=factor * p.k1)
    H = frf_tcp(q, arm, freqs, zetas=0.02)           # (n_freqs, 2, 2) [m/N], 2 % damping
    amp = np.linalg.svd(H, compute_uv=False)[:, 0]   # worst force direction
    rows.append(pd.DataFrame({"f_Hz": freqs, "amp_mm_per_N": 1e3 * amp,
                              "k1_factor": factor}))
df3 = pd.concat(rows, ignore_index=True)

fig = plots.lines(df3, "f_Hz", "amp_mm_per_N", by="k1_factor",
                  xlabel="excitation frequency [Hz]",
                  ylabel="TCP displacement per force [mm/N]")
ax = fig.axes[0]
ax.set_yscale("log")
ax.legend(ax.get_legend().legend_handles,
          [r"$k_1$ = 0.5 $k_{nom}$", r"$k_1$ = $k_{nom}$", r"$k_1$ = 2 $k_{nom}$"],
          loc="upper right")
fig.set_size_inches(*FIGSIZE)
fig.tight_layout()
save(fig, "ex3_frf_vs_shoulder_stiffness", df3)


# =============================================================================
# CSV extracts shown on the slides
# =============================================================================
pd.set_option("display.width", 140)
print(df1[df1.q2_deg.isin([0, 90, 150]) & df1.m_P.isin([0, 16])]
      [["q2_deg", "m_P", "f1", "f2", "phi11", "phi21", "e11", "e21"]].round(2))
print(df2[np.isclose(df2.k1, 1e4) | np.isclose(df2.k1, 1e3) | np.isclose(df2.k1, 1e6)]
      [["q2_deg", "k1", "f1", "f2", "e11", "e21"]].round(2))
print(f"columns of a sweep table: {len(df1.columns)}")
print(f"\nFigures and tables written to {OUT}/")
