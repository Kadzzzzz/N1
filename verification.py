"""Validity of the linearised modal analysis (path B) against the full non-linear model
(path A), over the whole range of use. Run: python verification.py (~3 min).

    V1  same frequencies at rest, over a grid of poses and payloads (gravity included)
    V2  error vs vibration amplitude at the TCP   (assumption: small vibrations)
    V3  error vs shoulder speed / omega_1          (assumption: frozen configuration)
"""

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from n1.params import set_A
from n1.sweeps import sweep
from n1.modal import modal_analysis, tcp_mode_shape
from n1.simulate import nonlinear_frequencies, rotating_frequencies
from n1 import plots

plots.use_style()
p = set_A()
CONFIGS = [(q2, m) for m in (0, 16) for q2 in (0, 90, 150)]       # (elbow angle [deg], payload [kg])
SHOULDER_MAX_SPEED = np.radians(120)                               # UR16e datasheet, 120 deg/s


def name(q2, m):
    return f"q2 = {q2} deg, {m} kg"


# V1 - path A vs path B at rest, grid of poses x payloads (5 s free vibration, FFT).
# The initial velocity is put on phi_1 + phi_2, so that both modes are excited at every pose.
# A hammer blow at the TCP misses a mode whenever the blow is perpendicular to its TCP motion,
# and excites nothing at all along a stretched arm (J^T I = 0): e.g. a diagonal blow at
# q1 = -45 deg, q2 = 0.
def fft_frequencies(arm, q):
    _, phi = modal_analysis(q, arm)
    f = nonlinear_frequencies(q, arm, qd0=0.02 * (phi[:, 0] + phi[:, 1]))
    return {"f1_fft": f[0], "f2_fft": f[1]}


start = time.perf_counter()
df_v1 = sweep(p, q1=[-45, 0, 45], q2=np.linspace(-150, 150, 13), m_P=[0, 8, 16],
              extra=fft_frequencies)
print(f"V1: {len(df_v1)} simulations in {time.perf_counter() - start:.0f} s")
fig = plots.parity(df_v1, [("f1", "f1_fft"), ("f2", "f2_fft")], names=["mode 1", "mode 2"],
                   xlabel="modal analysis (path B) [Hz]", ylabel="simulation + FFT (path A) [Hz]")
plots.save(fig, "V1_path_A_vs_B_grid", df_v1)

# V2 - small-vibration assumption: start on mode 1 with a given TCP amplitude
rows = []
for q2, m in CONFIGS:
    arm, q = p.with_(m_P=m), np.radians([0.0, q2])
    f, phi = modal_analysis(q, arm)
    U1 = np.linalg.norm(tcp_mode_shape(q, phi, arm)[:, 0])        # TCP motion per unit of eta_1 [m]
    for amplitude_mm in (1, 3, 10, 30, 100):
        alpha0 = amplitude_mm * 1e-3 / U1 * phi[:, 0]
        fA = nonlinear_frequencies(q, arm, alpha0=alpha0, n_modes=1)[0]
        rows.append({"config": name(q2, m), "amplitude_mm": amplitude_mm,
                     "error_f1": abs(fA / f[0] - 1)})
df_v2 = pd.DataFrame(rows)
fig = plots.validity(df_v2, "amplitude_mm", "error_f1", by="config",
                     xlabel="vibration amplitude at the TCP [mm]",
                     title="Small-vibration assumption (mode 1)")
plots.save(fig, "V2_validity_amplitude", df_v2)

# V3 - frozen-configuration assumption: shoulder turning at omega, g = 0
rows = []
for q2, m in CONFIGS:
    arm = p.with_(m_P=m, g=0.0)
    f, _ = modal_analysis(np.radians([0.0, q2]), arm)
    omega_1 = 2 * np.pi * f[0]
    for ratio in (0.02, 0.05, 0.1, 0.2, 0.3):
        fA = rotating_frequencies(np.radians(q2), arm, ratio * omega_1)
        rows.append({"config": name(q2, m), "speed_ratio": ratio, "omega_1": omega_1,
                     "error_f1": abs(fA[0] / f[0] - 1), "error_f2": abs(fA[1] / f[1] - 1)})
df_v3 = pd.DataFrame(rows)
df_v3["error_max"] = df_v3[["error_f1", "error_f2"]].max(axis=1)
real = SHOULDER_MAX_SPEED / df_v3["omega_1"].min()                 # largest ratio reached by a UR16e
fig = plots.validity(df_v3, "speed_ratio", "error_max", by="config",
                     band=(0.02, real), band_label=f"UR16e shoulder <= 120 deg/s (<= {real:.2f})",
                     xlabel=r"shoulder speed / $\omega_1$ [-]",
                     title="Frozen-configuration assumption (worst of modes 1, 2)")
plots.save(fig, "V3_validity_speed", df_v3)

plt.show()
