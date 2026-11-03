"""N1 study, path B (linearised modal analysis): computes the data of each figure with sweep()
and draws it with n1.plots. Run: python main.py (~5 s; figures + CSV in results/, then shown).
The validity of path B against the non-linear model (path A) is checked in verification.py."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from n1.params import set_A
from n1.sweeps import sweep
from n1 import plots

plots.use_style()
p = set_A()                                     # UR16e-based arm, 16 kg, gravity
PAYLOADS = [0, 4, 8, 12, 16]                    # 0 -> nominal payload [kg]
Q2 = np.linspace(-150, 150, 61)                 # elbow angle [deg], step 5 deg

# F1 - frequencies vs elbow angle, one curve per payload
df_q2 = sweep(p, q2=Q2, m_P=PAYLOADS)
fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
plots.save(fig, "F1_frequencies_vs_elbow_angle", df_q2)

# F2a - same data, frequency vs inertia seen by the shoulder (one-joint law)
fig = plots.inertia_collapse(df_q2, mode=1, joint=1)
plots.save(fig, "F2a_mode1_vs_shoulder_inertia", df_q2)

# F2b - same data, f1 between its Rayleigh (upper) and Dunkerley (lower) bounds
fig = plots.first_mode_bounds(df_q2)
plots.save(fig, "F2b_mode1_bounds", df_q2)

# F3a - energy budget of mode 1 at three representative elbow angles (nominal payload)
df_rep = sweep(p, q2=[0, 90, 150])
fig = plots.energy_budget(df_rep, mode=1, label_column="q2_deg")
plots.save(fig, "F3a_energy_budget_mode1", df_rep)

# F3b - which joint governs mode 1, over elbow angle x payload (0.5 = boundary)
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

# F6a - frequencies vs elbow / shoulder stiffness ratio (k1 nominal, q2 = 90 deg)
df_k = sweep(p, k2=p.k1 * np.geomspace(0.05, 100, 61), m_P=[0, 8, 16])
fig = plots.stiffness_curves(df_k, by="m_P")
plots.save(fig, "F6a_frequencies_vs_stiffness_ratio", df_k)

# F6b - f1 over the (k1, k2) plane, nominal payload, q2 = 90 deg; red square = cobot range
K = np.geomspace(1e3, 1e6, 31)
df_kk = sweep(p, k1=K, k2=K)
fig = plots.stiffness_map(df_kk, f="f1", nominal=(p.k1, p.k2), box=(6e3, 1e5))
plots.save(fig, "F6b_f1_over_k1_k2", df_kk)

# G1 - effect of gravity on f1, stretched arm (q2 = 0), 16 kg, over shoulder angle x stiffness.
# Below ~2e3 N m/rad the static deflection exceeds 0.1 rad: unrealistic for a robot, shown
# only to see the trend towards buckling (q1 > 0: arm pointing up).
grid = dict(q1=np.linspace(-90, 90, 37), q2=0.0, stiffness_factor=np.geomspace(0.01, 10, 31))
df_g = sweep(p, **grid)                          # k1 = k2 from 100 to 1e5 N m/rad
df_0 = sweep(p.with_(g=0.0), **grid)             # same grid, same row order, no gravity
df_g["f1_gravity_ratio"] = df_g["f1"] / df_0["f1"]
fig = plots.colormap(df_g, "q1_deg", "k1", "f1_gravity_ratio", cmap="RdBu", center=1.0,
                     vmin=0.5, vmax=1.5, contours=[0.9, 0.99, 1.01, 1.1], logy=True,
                     zlabel=r"$f_1$ with gravity / $f_1$ without gravity [-]")
plots.save(fig, "G1_gravity_effect", df_g)

plt.show()
