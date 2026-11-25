import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from n1.params import set_A
from n1.sweeps import sweep
from n1 import plots
from n1.model import gravity_stiffness
from n1.modal import modal_analysis
try:
    from n1.statics import gravity_to_stiffness_ratios
except ImportError:                        # same definition as n1.statics / ArmParams.summary
    def gravity_to_stiffness_ratios(p):
        A, B = p.gravity_coeffs
        return p.g * A / p.k1, p.g * B / p.k2


plots.use_style()
p = set_A()
PAYLOADS = [0, 4, 8, 12, 16]




#### Plot of f1 and f2 function of q2 for few values of PAYLOAD

Q2 = np.linspace(-180, 180, 361)

df_q2 = sweep(p, q2=Q2, m_P=PAYLOADS)
fig = plots.lines(df_q2, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
plots.save(fig, "F1_frequencies_vs_elbow_angle", df_q2)

# Extrait du tableau de resultat du sweep. 1 point de tracé par ligne.
ANGLES = [0, 45, 90, 120, 150, 180]
sel = df_q2[df_q2["q2_deg"].isin(ANGLES)]
table = sel.pivot_table(index="q2_deg", columns="m_P", values=["f1", "f2"]).round(2)
print(table)
table.to_csv("results/F1_table_extract.csv")
print(table.to_latex())



# =============================================================================
# f1, f2 vs shoulder angle q1 (gravity is the only q1-dependence but is negligible)

# Gravity / stiffness ratio
for m in PAYLOADS:
    A, B = p.with_(m_P=m).gravity_coeffs
    print(f"m_P = {m:2d} kg :  max|Kg11|/k1 = {p.g * (A + B) / p.k1:.1%}" 
          f"max|Kg22|/k2 = {p.g * B / p.k2:.1%}")

# Plot f1, f2 vs q1 (with gravity), for a stretched and a bent elbow
Q1 = np.linspace(-180, 180, 361)
for q2 in [0, 90]:
    df_q1 = sweep(p, q1=Q1, q2=q2, m_P=PAYLOADS)
    fig = plots.lines(df_q1, "q1_deg", ["f1", "f2"], by="m_P",
                      ylabel="natural frequency [Hz]", title=f"$q_2$ = {q2}°")
    fig.axes[0].set_ylim(bottom=0)          # start at 0 Hz: a 1 % variation looks like 1 %
    plots.save(fig, f"F1b_frequencies_vs_shoulder_angle_q2_{q2}", df_q1)


plt.show()