"""Parameter studies of the N1 model: one row per point in a pandas DataFrame.

Each argument of sweep() is a single value or an array of values; every combination is
evaluated. Angles q1, q2 in degrees, any ArmParams field, or mass_factor (lighter links):

    df = sweep(set_A(), k1=np.linspace(5e3, 5e4, 10))                    # pose (0, 90 deg)
    df = sweep(set_A(), q2=np.linspace(-150, 150, 61), m_P=[0, 8, 16])   # family of curves
    df = sweep(set_A(), mass_factor=np.linspace(0.2, 1.0, 9))

Cost: ~0.3 ms per point (statics + modes + compliance), 10^4 points ~ 3 s.
Columns: see evaluate(). Extra columns: pass extra=lambda p, q: {"name": value}.
"""
import itertools

import numpy as np
import pandas as pd

from n1.params import ArmParams
from n1.model import tcp_position, static_deflection
from n1.modal import (modal_analysis, tcp_mode_shape, strain_energy_share,
                      static_compliance, compliance_ellipse)

N_MODES = 2
N_JOINTS = 2


# =============================================================================
# 1. Arm modifications
# =============================================================================

def scale_links(p: ArmParams, factor):
    """Same geometry, link masses AND inertias multiplied by factor (lighter structure,
    e.g. thinner walls). Motors (m_B, m_C) and payload (m_P) unchanged."""
    return p.with_(m1=factor * p.m1, Ic1=factor * p.Ic1,
                   m2=factor * p.m2, Ic2=factor * p.Ic2)


# =============================================================================
# 2. One point
# =============================================================================

def evaluate(p: ArmParams, q, extra=None):
    """Statics + modal analysis of arm p at the equilibrium pose q [rad] -> flat dict.
    Columns:
      parameters of p (l1, m1, k1, ..., g, name)
      q1_deg, q2_deg, x_tcp, y_tcp            pose and TCP position [deg, m]
      dq1_static, dq2_static                  static joint deflection q - theta [rad]
      sag_x, sag_y                            TCP(q) - TCP(theta): flexible vs rigid arm [m]
      stable                                  False if K0 is not positive definite (buckling)
      f1, f2                                  natural frequencies [Hz] (NaN if not stable)
      phi{i}{r}, e{i}{r}                      mode shapes, strain energy share of joint i, mode r
      Ux{r}, Uy{r}                            TCP mode shapes U = J phi [m/rad]
      C_max, C_min, C_angle_deg               static compliance ellipse at the TCP [m/N, deg]
      + the keys returned by extra(p, q)."""
    q = np.asarray(q, dtype=float)
    row = p.to_dict()
    row["q1_deg"], row["q2_deg"] = np.degrees(q)
    row["x_tcp"], row["y_tcp"] = tcp_position(q, p)

    # statics
    dq = static_deflection(q, p)
    row["dq1_static"], row["dq2_static"] = dq
    row["sag_x"], row["sag_y"] = tcp_position(q, p) - tcp_position(q - dq, p)

    # modes
    try:
        f, phi = modal_analysis(q, p)
    except RuntimeError:
        row["stable"] = False
        for r in range(N_MODES):
            row[f"f{r + 1}"] = np.nan
    else:
        row["stable"] = True
        e = strain_energy_share(phi, p)
        U = tcp_mode_shape(q, phi, p)
        for r in range(N_MODES):
            row[f"f{r + 1}"] = f[r]
            for i in range(N_JOINTS):
                row[f"phi{i + 1}{r + 1}"] = phi[i, r]
                row[f"e{i + 1}{r + 1}"] = e[i, r]
            row[f"Ux{r + 1}"], row[f"Uy{r + 1}"] = U[:, r]
        c_max, c_min, angle = compliance_ellipse(static_compliance(q, p))
        row["C_max"], row["C_min"], row["C_angle_deg"] = c_max, c_min, np.degrees(angle)

    if extra is not None:
        row.update(extra(p, q))
    return row


# =============================================================================
# 3. Sweep
# =============================================================================

def sweep(p: ArmParams, q1=0.0, q2=90.0, extra=None, **ranges):
    """Evaluate every combination of the given values -> DataFrame, one row per point.
    q1, q2 in degrees; ranges: any ArmParams field, or mass_factor (scale_links).
    Each argument is a single value or an array: sweep(p, q2=np.linspace(-150, 150, 61), k1=[1e4, 2e4]).
    Keep the number of varied parameters small (1 for curves, 2 for maps)."""
    grid = {"q1": q1, "q2": q2, **ranges}
    unknown = set(ranges) - set(ArmParams.field_names()) - {"mass_factor"}
    if unknown:
        raise ValueError(f"sweep: unknown parameter(s) {sorted(unknown)}")
    names = list(grid)
    rows = []
    for combo in itertools.product(*(np.atleast_1d(v) for v in grid.values())):
        values = dict(zip(names, combo))                 # e.g. {"q1": 0, "q2": 30, "k1": 5000}
        q = np.radians([values.pop("q1"), values.pop("q2")])
        factor = values.pop("mass_factor", None)
        arm = p.with_(**values)
        if factor is not None:
            arm = scale_links(arm, factor)
        row = evaluate(arm, q, extra)
        if factor is not None:
            row["mass_factor"] = factor
        rows.append(row)
    return pd.DataFrame(rows)