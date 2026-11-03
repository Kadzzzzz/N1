"""N1 study: computes the data of each figure with sweep() and draws it with n1.plots.
Run: python main.py   (figures + CSV written to results/, then shown)."""
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from n1.params import set_A
from n1.sweeps import sweep
from n1.simulate import free_vibration, hammer_velocity, response_frequencies
from n1 import plots

plots.use_style()
p = set_A()                                     # UR16e-based arm, 16 kg, gravity
PAYLOADS = [0, 4, 8, 12, 16]                    # 0 -> nominal payload [kg]
Q2 = np.linspace(-150, 150, 61)                 # elbow angle [deg], step 5 deg

# F1 - frequencies vs elbow angle, one curve per payload
df_q2 = sweep(p, q2=Q2, m_P=PAYLOADS)
fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
plots.save(fig, "F1_frequencies_vs_elbow_angle", df_q2)

# F2 - same data, frequency vs inertia seen by the joint
fig = plots.inertia_collapse(df_q2, mode=1, joint=1)
plots.save(fig, "F2_mode1_vs_shoulder_inertia", df_q2)

# F3 - energy budget of mode 1 at three representative elbow angles (nominal payload)
df_rep = sweep(p, q2=[0, 90, 150])
fig = plots.energy_budget(df_rep, mode=1, label_column="q2_deg")
plots.save(fig, "F3a_energy_budget_mode1", df_rep)

# F3 - which joint governs mode 1, over elbow angle x payload (0.5 = boundary)
df_map = sweep(p, q2=Q2, m_P=np.linspace(0, 16, 17))
fig = plots.colormap(df_map, "q2_deg", "m_P", "e11", contours=[0.5], cmap="PuOr",
                     vmin=0, vmax=1, zlabel="shoulder share of the strain energy of mode 1 [-]")
plots.save(fig, "F3b_dominant_joint_mode1", df_map)

# F4 - mass / stiffness exchange at q2 = 90 deg, without and with payload
df_ex = sweep(p, mass_factor=np.linspace(0.5, 1.2, 15),
              stiffness_factor=np.linspace(0.8, 1.2, 41), m_P=[0, 16])
fig = plots.iso_frequency(df_ex, by="m_P", mark_x=0.8)
plots.save(fig, "F4_mass_stiffness_exchange", df_ex)

# F5 - f1 over the workspace (elbow-down branch q2 > 0) with four arms drawn
df_ws = sweep(p, q1=np.linspace(-90, 90, 37), q2=np.linspace(0, 150, 31))
poses = [(-60, 90), (0, 30), (40, 100), (70, 145)]
arms = pd.concat([sweep(p, q1=a, q2=b) for a, b in poses], ignore_index=True)
fig = plots.workspace(df_ws, f="f1", arms=arms)
plots.save(fig, "F5_workspace_f1", df_ws)


# V1 - path A (hammer blow, non-linear simulation + FFT) vs path B (modal analysis).
# Diagonal blow: a vertical one misses mode 2 near q2 = +-25 deg, where its TCP motion is
# horizontal (Uy2 ~ 0), exactly like an impact test at a node.
def fft_frequencies(arm, q):
    blow = hammer_velocity(q, arm, [0.7, -0.7])
    t, q_t, _, _ = free_vibration(q, arm, qd0=blow, t_end=5.0)
    f = response_frequencies(t, q_t)
    return {"f1_fft": f[0], "f2_fft": f[1]}


start = time.perf_counter()
df_ab = sweep(p, q2=np.linspace(-150, 150, 13), extra=fft_frequencies)
print(f"V1: {len(df_ab)} simulations in {time.perf_counter() - start:.1f} s")
fig = plots.parity(df_ab, [("f1", "f1_fft"), ("f2", "f2_fft")], names=["mode 1", "mode 2"],
                   xlabel="modal analysis (path B) [Hz]", ylabel="simulation + FFT (path A) [Hz]")
plots.save(fig, "V1_path_A_vs_B", df_ab)

plt.show()
