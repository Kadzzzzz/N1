"""Parameter sweeps of the N1 model (path B: statics + linearised modal analysis).
One row per (parameter set, pose): all inputs + all outputs, saved as CSV
(reusable by the other SureROB doctoral candidates, protocol par. 3.3).

Column convention:
    every ArmParams field            inputs (the row is self-sufficient)
    q1_deg, q2_deg                   pose
    dq1_static, dq2_static [rad]     gearbox deflection q_eq - theta under gravity
    tcp_sag [m]                      |p(theta) - p(q_eq)|: rigid commanded TCP vs real TCP
    sag_x, sag_y [m]                 components of p(q_eq) - p(theta) (sag_y < 0: TCP below)
    f_christian [Hz]                 Christian & Seering estimate sqrt(g/|sag_y|)/2pi (not a general bound)
    x_tcp, y_tcp [m]                 TCP position (Cartesian maps)
    M11, M12, M22 [kg m^2]           mass matrix terms (inertia seen by each joint)
    f_lock1, f_lock2 [Hz]            sqrt(k_i / M_ii) / 2pi (graph f-J, Thomsen et al. 2021)
    C_max, C_min [m/N], C_angle_deg  static compliance ellipse at the TCP
    stable                           K0 positive definite (False -> modal outputs NaN)
    f1, f2 [Hz]                      natural frequencies (ascending)
    phi{i}{r}                        component of joint i in mode r (mass-normalised)
    e{i}{r}                          strain energy share of joint i in mode r
    Ux{r}, Uy{r}                     TCP motion in mode r, U = J Phi

Typical use:
    poses = [np.radians([0, b]) for b in range(-150, 151, 5)]
    df = sweep(p, poses, m_P=[0.0, 16.0])
    df.to_csv("results/data/G1_f_vs_q2.csv", index=False)
"""
import itertools
import numpy as np
import pandas as pd

from n1.params import ArmParams
from n1.statics import static_deflection
from n1.modal import modal_analysis, tcp_mode_shape, strain_energy_share
from n1.dynamics import tcp_position
from n1.metrics import (effective_inertias, christian_estimate, static_compliance,
                        compliance_ellipse)

N_MODES = 2
N_JOINTS = 2


def scale_link_mass(p: ArmParams, factor: float):
    """Same geometry, density x factor: m and Ic of both links scaled together,
    centres of mass and lumped masses (actuators, wrist, payload) unchanged."""
    return p.with_(m1=p.m1 * factor, Ic1=p.Ic1 * factor,
                   m2=p.m2 * factor, Ic2=p.Ic2 * factor)


def evaluate(p: ArmParams, q_eq):
    """One point: statics + modal analysis at pose q_eq. Returns a flat dict
    (inputs + outputs). If K0 is not positive definite: stable = False, modal outputs = NaN."""
    q_eq = np.asarray(q_eq, dtype=float)
    row = p.to_dict()
    row["q1_deg"], row["q2_deg"] = np.degrees(q_eq)

    # statics
    dq = static_deflection(q_eq, p)
    row["dq1_static"], row["dq2_static"] = dq
    theta = q_eq - dq
    sag = tcp_position(q_eq, p) - tcp_position(theta, p)
    row["tcp_sag"] = float(np.linalg.norm(sag))
    row["sag_x"], row["sag_y"] = sag
    row["f_christian"] = christian_estimate(q_eq, p)
    row["x_tcp"], row["y_tcp"] = tcp_position(q_eq, p)
    row.update(effective_inertias(q_eq, p))

    # modal analysis
    try:
        f, phi = modal_analysis(q_eq, p)
    except RuntimeError:
        row["stable"] = False
        for r in range(1, N_MODES + 1):
            row[f"f{r}"] = np.nan
        return row
    e = strain_energy_share(phi, p)
    U = tcp_mode_shape(q_eq, phi, p)
    row["stable"] = True
    c_max, c_min, angle = compliance_ellipse(static_compliance(q_eq, p))
    row["C_max"], row["C_min"], row["C_angle_deg"] = c_max, c_min, np.degrees(angle)
    for r in range(N_MODES):
        row[f"f{r + 1}"] = f[r]
        for i in range(N_JOINTS):
            row[f"phi{i + 1}{r + 1}"] = phi[i, r]
            row[f"e{i + 1}{r + 1}"] = e[i, r]
        row[f"Ux{r + 1}"], row[f"Uy{r + 1}"] = U[:, r]
    return row


def sweep(p_base: ArmParams, poses, **ranges):
    """Cartesian product of the parameter ranges (ArmParams fields, e.g. k2=[...], m_P=[...])
    x list of poses. Returns a pandas DataFrame, one row per point.
    Without ranges: a pure configuration sweep on p_base."""
    names = list(ranges.keys())
    unknown = [n for n in names if n not in ArmParams.field_names()]
    if unknown:
        raise ValueError(f"sweep: unknown ArmParams fields {unknown}")
    rows = []
    for values in itertools.product(*ranges.values()):
        p = p_base.with_(**dict(zip(names, values)))
        for q_eq in poses:
            rows.append(evaluate(p, q_eq))
    return pd.DataFrame(rows)
