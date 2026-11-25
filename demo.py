"""N1 tutorial: how to use the N1 model, step by step.

N1 is a planar vertical arm with two rigid links and two elastic joints (shoulder k1, elbow k2),
a point payload at the TCP and gravity (shoulder and elbow = axes 2 and 3 of a 6-axis cobot).

Run the whole file (python demo.py), or cell by cell in VS Code / Spyder / Jupyter (# %% marks
a cell). Every figure and table is written to demo_results/. Change any value and run again.

    1. Build an arm           presets, change a parameter, build your own
    2. Analyse one pose        frequencies, mode shapes, energies, compliance
    3. Sweep parameters        one table row per computed point
    4. Plot                    ready-made figures from any table
    5. Add your own quantity   extra= in sweep
    6. Check path B (linear)   against the non-linear simulation (path A)
    7. Simulate a motion       point-to-point move and residual vibration

Units: SI everywhere (m, kg, kg m^2, N m/rad, rad), except angles given to sweep() in degrees.
"""
# %% 0. Imports
import os

import numpy as np
import matplotlib.pyplot as plt

from n1.params import ArmParams, set_A, set_B, preset
from n1.modal import (modal_analysis, tcp_mode_shape, strain_energy_share,
                      kinetic_energy_share, static_compliance, compliance_ellipse,
                      with_joint_damping)
from n1.sweeps import evaluate, sweep
from n1.simulate import free_vibration, hammer_velocity, response_frequencies, point_to_point
from n1 import plots

OUT = "demo_results"
os.makedirs(OUT, exist_ok=True)
plots.use_style()


# %% 1. Build an arm
# Presets: set A = UR16e-based design of Hubert et al. 2025a (16 kg payload, k = 1e4 N m/rad),
# set B = lightweight arm of Wu 2021. Any field can be changed when the preset is created.
p = set_A()
print(p.summary())

p_light = set_A(m_P=5.0, k1=2e4)                 # same arm, 5 kg payload, stiffer shoulder
p_same = preset("A", m_P=5.0, k1=2e4)            # same thing, preset chosen by name
p_soft = p.with_(k2=5e3)                         # copy of p with one field changed (p is unchanged)

# Your own arm: give every field (see n1/params.py for the meaning of each one).
my_arm = ArmParams(l1=0.5, l2=0.45,
                   m1=5.0, lc1=0.25, Ic1=0.10,   # link 1: mass, centre of mass from the shoulder, inertia
                   m2=3.0, lc2=0.20, Ic2=0.05,   # link 2 (elbow -> TCP)
                   k1=1.5e4, k2=1.0e4,           # joint stiffnesses [N m/rad]
                   m_P=3.0, name="My arm")       # payload at the TCP; gravity on by default
# Invalid values are refused with a clear message, for example here negativ mass does not work:
try:
    ArmParams(l1=0.5, l2=0.45, m1=-5.0, lc1=0.25, Ic1=0.1, m2=3.0, lc2=0.2, Ic2=0.05,
              k1=1e4, k2=1e4)
except ValueError as error:
    print("Refused:", error)


# %% 2. Analyse one pose (path B: linearised modal analysis)
# A pose is (q1, q2) in radians: q1 = shoulder angle from the horizontal, q2 = elbow angle
# (0 = stretched arm). The pose is a static equilibrium: the motor angles that hold it are
# computed by the code.
q = np.radians([0.0, 90.0])
f, phi = modal_analysis(q, p)                    # natural frequencies [Hz], mode shapes (columns)
print(f"f1 = {f[0]:.2f} Hz, f2 = {f[1]:.2f} Hz")  # 4.60 Hz, 11.61 Hz for set A

U = tcp_mode_shape(q, phi, p)                    # TCP motion in each mode [m/rad]
e = strain_energy_share(phi, p)                  # e[i, r]: share of joint i in the deformation of mode r
t = kinetic_energy_share(q, phi, p)              # t[body][r]: share of each body in the motion of mode r
print(f"mode 1: shoulder {e[0, 0]:.0%} of the deformation, payload {t['payload'][0]:.0%} of the motion")

C = static_compliance(q, p)                      # TCP displacement per unit force [m/N]
c_max, c_min, angle = compliance_ellipse(C)
print(f"largest compliance {c_max * 1e3:.3f} mm/N, along {np.degrees(angle):.0f} deg")

# Everything above in one flat dictionary (one row of a results table):
row = evaluate(p, q)
print(sorted(row))                               # the list of available columns


# %% 3. Sweep parameters
# Each argument of sweep() is one value or an array of values; every combination is computed.
# Angles in degrees; any ArmParams field; mass_factor (links lighter or heavier);
# stiffness_factor (k1 and k2 scaled together). Result: a pandas DataFrame, one row per point.
df = sweep(p, q2=np.linspace(-150, 150, 61), m_P=[0, 8, 16])     # 183 points, ~0.1 s
print(df[["q2_deg", "m_P", "f1", "f2", "e11"]].head())
df.to_csv(f"{OUT}/frequencies_vs_elbow_angle.csv", index=False)

df_k = sweep(p, k1=np.geomspace(5e3, 5e4, 10))                    # default pose (0, 90 deg)
df_mass = sweep(p, mass_factor=np.linspace(0.5, 1.0, 6))          # lighter links
print(df_mass[["mass_factor", "m1", "f1"]])

# Filter a table like any DataFrame:
folded = df[(df.q2_deg >= 120) & (df.m_P == 16)]
print(folded[["q2_deg", "f1", "f2", "e11"]])


# %% 4. Plot
# Every function of n1.plots takes a table and column names, and returns a matplotlib figure.
# plots.save writes PNG + PDF (+ the table as CSV) in one call.
fig = plots.lines(df, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
plots.save(fig, "f_vs_elbow_angle", df, folder=OUT)

fig = plots.lines(df_k, "k1", "f1", logx=True)                    # any column against any column
plots.save(fig, "f1_vs_k1", df_k, folder=OUT)

fig = plots.inertia_collapse(df, mode=1, joint=1)                 # f1 vs inertia seen by the shoulder
plots.save(fig, "f1_vs_shoulder_inertia", folder=OUT)

df_rep = sweep(p, q2=[0, 90, 150])
fig = plots.energy_budget(df_rep, mode=1, label_column="q2_deg")  # where mode 1 deforms / moves
plots.save(fig, "energy_budget", folder=OUT)

df_map = sweep(p, q2=np.linspace(-150, 150, 31), m_P=np.linspace(0, 16, 9))
fig = plots.colormap(df_map, "q2_deg", "m_P", "f1")              # any column over two parameters
plots.save(fig, "f1_map", df_map, folder=OUT)

# Other ready-made figures: first_mode_bounds, iso_frequency, stiffness_curves, stiffness_map,
# workspace, parity, validity (see main.py for one example of each, with the thesis settings).


# %% 5. Add your own quantity to a sweep
# extra(p, q) returns a dict; its keys become new columns. Here: the frequency ratio f2 / f1
# and the reach of the arm.
def my_columns(arm, pose):
    f, _ = modal_analysis(pose, arm)
    return {"f2_over_f1": f[1] / f[0], "reach": arm.l1 + arm.l2}


df_extra = sweep(p, q2=np.linspace(0, 150, 31), extra=my_columns)
fig = plots.lines(df_extra, "q2_deg", "f2_over_f1", ylabel="f2 / f1 [-]")
plots.save(fig, "frequency_ratio", df_extra, folder=OUT)


# %% 6. Check path B against the non-linear model (path A)
# Path A integrates the full non-linear equations of motion (Coriolis, gravity), here after a
# hammer blow at the TCP, then extracts the frequencies by FFT. It should give the same
# frequencies as the modal analysis (path B). One simulation takes about 1 s.
impulse = [0.7, -0.7]                                # hammer blow at the TCP [N s], diagonal
t, q_t, qd_t, _ = free_vibration(q, p, qd0=hammer_velocity(q, p, impulse), t_end=5.0)
f_fft = response_frequencies(t, q_t)
print(f"path A: {f_fft.round(4)} Hz, path B: {f.round(4)} Hz")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(t, np.degrees(q_t[1] - q[1]) * 60, lw=1.2)  # elbow vibration in arcmin
ax.set_xlabel("time [s]")
ax.set_ylabel("elbow vibration [arcmin]")
ax.set_title("Free vibration after a hammer blow (no damping)")
fig.tight_layout()
plots.save(fig, "hammer_response", folder=OUT)


# %% 7. Simulate a point-to-point motion
# Elbow from 30 to 90 deg in 1 s (7th-order profile), motors compensating gravity, joint damping
# zeta = 2 %. Result: deviation of the TCP from a rigid arm, residual vibration, settling time.
p_damped = with_joint_damping(p, 0.02, np.radians([0.0, 90.0]))
move = point_to_point(p_damped, np.radians([0.0, 30.0]), np.radians([0.0, 90.0]), T=1.0, t_after=3.0)
print(f"residual vibration {move['residual'] * 1e3:.2f} mm, "
      f"settling time {move['settling_time']:.2f} s (band 0.5 mm)")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(move["t"], np.linalg.norm(move["deviation"], axis=0) * 1e3, lw=1.2)
ax.axvline(1.0, color="0.6", lw=0.8)
ax.set_xlabel("time [s]")
ax.set_ylabel("TCP deviation [mm]")
ax.set_title("Point-to-point motion, 30 -> 90 deg in 1 s")
fig.tight_layout()
plots.save(fig, "point_to_point", folder=OUT)

print(f"\nAll figures and tables are in {OUT}/")
plt.show()