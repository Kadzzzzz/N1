"""Parameter studies of the N1 model: one row per point in a pandas DataFrame.

Each argument of sweep() is a single value or an array of values; every combination is
evaluated. Angles q1, q2 in degrees, any ArmParams field, mass_factor (lighter links) or
stiffness_factor (k1 and k2 scaled together):

    df = sweep(set_A(), k1=np.linspace(5e3, 5e4, 10))                    # pose (0, 90 deg)
    df = sweep(set_A(), q2=np.linspace(-150, 150, 61), m_P=[0, 8, 16])   # family of curves
    df = sweep(set_A(), mass_factor=np.linspace(0.2, 1.0, 9))
    df = sweep(set_A(), mass_factor=[0.8, 1.0], stiffness_factor=np.linspace(0.5, 1.5, 21))

Cost: ~0.3 ms per point (statics + modes + compliance), 10^4 points ~ 3 s.
Columns: see evaluate(). Extra columns: pass extra=lambda p, q: {"name": value}.

Fifth module of the chain params -> model -> modal -> simulate -> sweeps -> plots: it turns
path-B results into tables with named columns, the only input of plots.py. A future model
(N2, flexible links) only has to export the same columns to reuse the same figures.
Conventions: see model.py (here q1, q2 are given in degrees, all other angles in rad).
"""
import itertools

import numpy as np
import pandas as pd

from n1.params import ArmParams
from n1.model import mass_matrix, joint_positions, static_deflection
from n1.modal import (modal_analysis, tcp_mode_shape, strain_energy_share,
                      kinetic_energy_share, static_compliance, compliance_ellipse,
                      one_joint_frequency)

N_MODES = 2                     # columns written per mode (f1, f2, phi11...)
N_JOINTS = 2


# =============================================================================
# 1. Arm modifications
# =============================================================================

def scale_links(p: ArmParams, factor):
    """Same geometry, link masses AND inertias multiplied by factor [-] (lighter structure,
    e.g. thinner walls). Motors (m_B, m_C) and payload (m_P) unchanged. Returns a new ArmParams."""
    return p.with_(m1=factor * p.m1, Ic1=factor * p.Ic1,
                   m2=factor * p.m2, Ic2=factor * p.Ic2)


def scale_joints(p: ArmParams, factor):
    """Both joint stiffnesses (and dampers) multiplied by factor [-]: softer / stiffer reducers,
    same ratio k2 / k1. Returns a new ArmParams."""
    return p.with_(k1=factor * p.k1, k2=factor * p.k2, d1=factor * p.d1, d2=factor * p.d2)


# =============================================================================
# 2. One point
# =============================================================================

def evaluate(p: ArmParams, q, extra=None):
    """Statics + modal analysis of arm p at the equilibrium pose q -> flat dict (one table row).

    Parameters: p (ArmParams); q (2,) equilibrium link angles [rad]; extra: optional callable
    extra(p, q) -> dict of additional columns.
    Columns (if the pose is unstable, only the columns up to f1, f2 are written):
      parameters of p (l1, m1, k1, ..., g, name)
      q1_deg, q2_deg                          pose [deg]
      x_elbow, y_elbow, x_tcp, y_tcp          elbow and TCP positions, base at (0, 0) [m]
      M11, M12, M22                           mass matrix M(q); Mii = inertia seen by joint i
                                              when the other joint is locked [kg m^2]
      f_sh, f_el                              one-joint frequencies [Hz]: sqrt(k1 / M11) / 2 pi
                                              (elbow rigid), sqrt(k2 / M22) / 2 pi (shoulder
                                              rigid); bounds of f1, see modal.dunkerley_bound
      dq1_static, dq2_static                  static joint deflection q - theta [rad]
      sag_x, sag_y                            TCP(q) - TCP(theta): flexible vs rigid arm [m]
      stable                                  False if K0 is not positive definite (buckling)
      f1, f2                                  natural frequencies [Hz] (NaN if not stable)
      phi{i}{r}, e{i}{r}                      mass-normalised mode shape [see model.py] and
                                              strain energy share [-] of joint i, mode r
      kin_{body}_{r}                          kinetic energy share [-] of body (link1, elbow,
                                              link2, wrist, payload) in mode r
      Ux{r}, Uy{r}                            TCP mode shapes U = J phi (modal.tcp_mode_shape)
      C_max, C_min, C_angle_deg               static compliance ellipse at the TCP [m/N, deg]
      + the keys returned by extra(p, q)."""
    q = np.asarray(q, dtype=float)
    row = p.to_dict()
    row["q1_deg"], row["q2_deg"] = np.degrees(q)
    _, elbow, tcp = joint_positions(q, p)
    row["x_elbow"], row["y_elbow"] = elbow
    row["x_tcp"], row["y_tcp"] = tcp
    M = mass_matrix(q, p)
    row["M11"], row["M12"], row["M22"] = M[0, 0], M[0, 1], M[1, 1]
    row["f_sh"] = one_joint_frequency(p.k1, M[0, 0])
    row["f_el"] = one_joint_frequency(p.k2, M[1, 1])

    # statics
    dq = static_deflection(q, p)
    row["dq1_static"], row["dq2_static"] = dq
    row["sag_x"], row["sag_y"] = tcp - joint_positions(q - dq, p)[2]   # q - dq = theta: rigid arm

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
        kin = kinetic_energy_share(q, phi, p)
        for r in range(N_MODES):
            row[f"f{r + 1}"] = f[r]
            for i in range(N_JOINTS):
                row[f"phi{i + 1}{r + 1}"] = phi[i, r]
                row[f"e{i + 1}{r + 1}"] = e[i, r]
            row[f"Ux{r + 1}"], row[f"Uy{r + 1}"] = U[:, r]
            for body, share in kin.items():
                row[f"kin_{body}_{r + 1}"] = share[r]
        c_max, c_min, angle = compliance_ellipse(static_compliance(q, p))
        row["C_max"], row["C_min"], row["C_angle_deg"] = c_max, c_min, np.degrees(angle)

    if extra is not None:
        row.update(extra(p, q))
    return row


# =============================================================================
# 3. Sweep
# =============================================================================

FACTORS = {"mass_factor": scale_links, "stiffness_factor": scale_joints}   # sweep keyword -> arm modifier


def sweep(p: ArmParams, q1=0.0, q2=90.0, extra=None, **ranges):
    """Evaluate every combination of the given values -> DataFrame, one row per point.

    Parameters
    ----------
    p : ArmParams
        Base arm; each point is p with the swept values applied.
    q1, q2 : float or array_like
        Equilibrium link angles [deg] (default pose (0, 90) deg).
    extra : callable, optional
        Passed to evaluate: extra(p, q) -> dict of additional columns.
    **ranges
        Any ArmParams field (SI units), mass_factor (scale_links) or stiffness_factor
        (scale_joints) [-]. The factors are applied after the fields and stored as columns.

    Returns
    -------
    pandas.DataFrame
        One row per combination, columns of evaluate (+ mass_factor / stiffness_factor if
        given), in itertools.product order (last argument varies fastest).

    Notes
    -----
    Each argument is a single value or an array: sweep(p, q2=np.linspace(-150, 150, 61), k1=[1e4, 2e4]).
    Keep the number of varied parameters small (1 for curves, 2 for maps).
    Raises ValueError for an unknown parameter name.
    """
    grid = {"q1": q1, "q2": q2, **ranges}
    unknown = set(ranges) - set(ArmParams.field_names()) - set(FACTORS)
    if unknown:
        raise ValueError(f"sweep: unknown parameter(s) {sorted(unknown)}")
    names = list(grid)
    rows = []
    for combo in itertools.product(*(np.atleast_1d(v) for v in grid.values())):
        values = dict(zip(names, combo))                 # e.g. {"q1": 0, "q2": 30, "k1": 5000}
        q = np.radians([values.pop("q1"), values.pop("q2")])
        factors = {name: values.pop(name) for name in FACTORS if name in values}
        arm = p.with_(**values)
        for name, factor in factors.items():
            arm = FACTORS[name](arm, factor)               # scale_links or scale_joints
        row = evaluate(arm, q, extra)
        row.update(factors)                                # e.g. row["mass_factor"] = 0.8
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# 4. Post-processing
# =============================================================================

def relative_to(df, column, reference, by=None):
    """column divided by its value on the reference row -> Series aligned with df [-].
    df: table from sweep; column: name of the column to normalise.
    reference: {column: value} identifying the row, matched with np.isclose, e.g.
        relative_to(df, "f1", {"mass_factor": 1.0, "stiffness_factor": 1.0}, by="m_P")
    gives f1 / f1 of the nominal design. by: the reference row is looked up in each group
    of this column (e.g. one nominal row per payload). Raises ValueError if a group has no
    reference row, or more than one."""
    groups = [(None, df)] if by is None else df.groupby(by)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for value, sub in groups:
        match = np.ones(len(sub), dtype=bool)
        for name, target in reference.items():
            match &= np.isclose(sub[name].to_numpy(dtype=float), target)
        where = "" if by is None else f" in the group {by} = {value}"
        if match.sum() != 1:
            raise ValueError(f"relative_to: {match.sum()} rows match {reference}{where}, "
                             "exactly one expected")
        out.loc[sub.index] = sub[column].to_numpy() / sub.loc[match, column].iloc[0]
    return out
