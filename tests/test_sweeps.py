""" Unit tests for n1/sweeps.py
Each column of evaluate() is checked against the function that computes it, then the
combinatorics of sweep() and the physical scalings it must reproduce
"""

import numpy as np
import pytest

from n1.params import set_A
from n1.model import tcp_position, mass_matrix, motor_angles_for_equilibrium_pose
from n1.modal import (modal_analysis, static_compliance, compliance_ellipse, kinetic_energy_share,
                      dunkerley_bound)
from n1.sweeps import scale_links, scale_joints, evaluate, sweep, relative_to


def deg(*angles):
    return np.radians(angles)


# ---------------------------------------------------------------------------
# scale_links
# ---------------------------------------------------------------------------

def test_T1_scale_links():
    """ Link masses and inertias scaled, geometry, motors and payload unchanged """
    p = set_A(m_B=1.0)
    s = scale_links(p, 0.5)
    assert (s.m1, s.Ic1, s.m2, s.Ic2) == pytest.approx((0.5 * p.m1, 0.5 * p.Ic1,
                                                         0.5 * p.m2, 0.5 * p.Ic2))
    assert (s.l1, s.lc1, s.l2, s.lc2, s.m_B, s.m_P) == (p.l1, p.lc1, p.l2, p.lc2, p.m_B, p.m_P)


def test_T2_scale_links_frequency_scaling():
    """ g = 0, no payload, no motor masses: M0 -> a M0, so f -> f / sqrt(a) exactly """
    p = set_A(m_P=0.0, g=0.0)
    q = deg(0, 60)
    f, _ = modal_analysis(q, p)
    f_half, _ = modal_analysis(q, scale_links(p, 0.5))
    assert f_half == pytest.approx(f * np.sqrt(2), rel=1e-12)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

def test_T3_evaluate_reference_values():
    """ Set A, g = 0, no payload, stretched arm: f = 8.2467 / 47.4305 Hz (test_modal T1) """
    row = evaluate(set_A(m_P=0.0, g=0.0), deg(0, 0))
    assert (row["f1"], row["f2"]) == pytest.approx((8.2467, 47.4305), rel=1e-4)
    assert row["stable"]
    assert (row["q1_deg"], row["q2_deg"]) == pytest.approx((0.0, 0.0))


def test_T4_evaluate_columns_match_functions():
    """ Each column equals the function that defines it (set A, gravity, 16 kg) """
    p = set_A()
    q = deg(20, 70)
    row = evaluate(p, q)
    f, phi = modal_analysis(q, p)
    theta = motor_angles_for_equilibrium_pose(q, p)
    c_max, c_min, angle = compliance_ellipse(static_compliance(q, p))
    assert (row["f1"], row["f2"]) == pytest.approx(f, rel=1e-12)
    assert (row["phi11"], row["phi21"]) == pytest.approx(phi[:, 0], rel=1e-12)
    assert (row["x_tcp"], row["y_tcp"]) == pytest.approx(tcp_position(q, p))
    assert (row["dq1_static"], row["dq2_static"]) == pytest.approx(q - theta)
    assert (row["sag_x"], row["sag_y"]) == pytest.approx(tcp_position(q, p) - tcp_position(theta, p))
    assert row["sag_y"] < 0                                   # gravity pulls the TCP down
    assert (row["C_max"], row["C_min"], row["C_angle_deg"]) == pytest.approx(
        (c_max, c_min, np.degrees(angle)))
    assert row["e11"] + row["e21"] == pytest.approx(1.0)
    assert row["k1"] == p.k1 and row["m_P"] == p.m_P          # parameters are stored
    M = mass_matrix(q, p)
    assert row["f_sh"] == pytest.approx(np.sqrt(p.k1 / M[0, 0]) / (2 * np.pi), rel=1e-12)
    assert row["f_el"] == pytest.approx(np.sqrt(p.k2 / M[1, 1]) / (2 * np.pi), rel=1e-12)
    M = mass_matrix(q, p)
    assert (row["M11"], row["M12"], row["M22"]) == pytest.approx((M[0, 0], M[0, 1], M[1, 1]))
    assert np.hypot(row["x_elbow"], row["y_elbow"]) == pytest.approx(p.l1)
    kin = kinetic_energy_share(q, phi, p)
    assert row["kin_payload_1"] == pytest.approx(kin["payload"][0])
    assert sum(row[f"kin_{b}_1"] for b in kin) == pytest.approx(1.0)


def test_T5_evaluate_buckling():
    """ Joints too soft for the arm pointing up: stable = False, f = NaN, no exception """
    row = evaluate(set_A(k1=10.0, k2=10.0), deg(90, 0))
    assert row["stable"] is False
    assert np.isnan(row["f1"]) and np.isnan(row["f2"])


def test_T6_evaluate_extra():
    """ extra(p, q) adds user-defined columns """
    row = evaluate(set_A(), deg(0, 90), extra=lambda p, q: {"reach": p.l1 + p.l2})
    assert row["reach"] == pytest.approx(0.9584)


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------

def test_T7_sweep_number_of_rows_and_order():
    """ Every combination: 3 x 4 x 1 = 12 rows; fixed values are a 1-value sweep """
    df = sweep(set_A(), q2=[30, 60, 90], k1=np.linspace(5e3, 2e4, 4))
    assert len(df) == 12
    assert sorted(df.q2_deg.unique()) == pytest.approx([30, 60, 90])
    assert sorted(df.k1.unique()) == pytest.approx([5e3, 1e4, 1.5e4, 2e4])
    assert np.all(df.q1_deg == 0.0)


def test_T8_sweep_default_pose_and_single_point():
    """ No argument: one row at the default pose (0, 90 deg) = evaluate at that pose """
    p = set_A()
    df = sweep(p)
    assert len(df) == 1
    assert df.f1[0] == pytest.approx(evaluate(p, deg(0, 90))["f1"], rel=1e-12)


def test_T9_sweep_unknown_parameter():
    """ A typo (K1 instead of k1) raises an error instead of being silently ignored """
    with pytest.raises(ValueError):
        sweep(set_A(), K1=[1e4, 2e4])


def test_T10_sweep_mass_factor_column():
    """ mass_factor: scale_links applied and stored as a column; lighter links -> higher f1 """
    p = set_A()
    df = sweep(p, mass_factor=[0.5, 1.0])
    assert list(df.mass_factor) == [0.5, 1.0]
    assert df.m1[0] == pytest.approx(0.5 * p.m1)
    assert df.f1[0] > df.f1[1]


def test_T11_stiffness_scaling():
    """ g = 0: multiplying k1 and k2 by 4 multiplies every frequency by 2 exactly
    (only k2 / k1 changes the mode shapes) """
    p = set_A(g=0.0)
    df = sweep(p, q2=60, k1=[1e4, 4e4], k2=[2e4, 8e4])
    low = df[(df.k1 == 1e4) & (df.k2 == 2e4)].iloc[0]
    high = df[(df.k1 == 4e4) & (df.k2 == 8e4)].iloc[0]
    assert high.f1 / low.f1 == pytest.approx(2.0, rel=1e-12)
    assert high.f2 / low.f2 == pytest.approx(2.0, rel=1e-12)
    assert high.phi21 / high.phi11 == pytest.approx(low.phi21 / low.phi11, rel=1e-10)


def test_T12_q1_matters_only_through_gravity():
    """ g = 0: f does not depend on q1; with gravity it does """
    f_no_g = sweep(set_A(g=0.0), q1=[0, 45, 90], q2=60).f1
    f_g = sweep(set_A(), q1=[0, 45, 90], q2=60).f1
    assert np.ptp(f_no_g) < 1e-10
    assert np.ptp(f_g) > 1e-3

def test_T13_stiffness_factor():
    """ stiffness_factor scales k1 and k2 together (stored as a column); g = 0: f x sqrt(4) = 2 """
    p = set_A(g=0.0)
    s = scale_joints(p, 4.0)
    assert (s.k1, s.k2) == (4 * p.k1, 4 * p.k2)
    df = sweep(p, stiffness_factor=[1.0, 4.0])
    assert list(df.stiffness_factor) == [1.0, 4.0]
    assert df.f1[1] / df.f1[0] == pytest.approx(2.0, rel=1e-12)


def test_T14_mass_and_stiffness_factors_together():
    """ Both factors in one sweep: 2 x 3 rows, both stored """
    df = sweep(set_A(), mass_factor=[0.8, 1.0], stiffness_factor=[0.9, 1.0, 1.1])
    assert len(df) == 6
    assert set(df.mass_factor) == {0.8, 1.0} and set(df.stiffness_factor) == {0.9, 1.0, 1.1}


# ---------------------------------------------------------------------------
# One-joint frequencies: f1 between its Rayleigh and Dunkerley bounds
# ---------------------------------------------------------------------------

def test_T15_first_mode_between_bounds_without_gravity():
    """ g = 0: min(f_sh, f_el) * dunkerley_bound(f_el / f_sh) <= f1 <= min(f_sh, f_el),
    over poses, payloads and stiffness ratios (both sides of the band) """
    df = sweep(set_A(g=0.0), q2=np.linspace(-150, 150, 13), m_P=[0, 8, 16], k2=[2e3, 1e4, 5e4])
    low = np.minimum(df.f_sh, df.f_el)
    ratio = df.f_el / df.f_sh
    assert np.all(df.f1 <= low * (1 + 1e-12))
    assert np.all(df.f1 >= low * dunkerley_bound(ratio) * (1 - 1e-12))
    assert ratio.min() < 1 < ratio.max()                     # both sides of the band covered


# ---------------------------------------------------------------------------
# relative_to
# ---------------------------------------------------------------------------

def test_T16_relative_to():
    """ Division by the value on the reference row: 1 on that row, the plain ratio elsewhere """
    df = sweep(set_A(), mass_factor=[0.8, 1.0], stiffness_factor=[0.9, 1.0, 1.1])
    rel = relative_to(df, "f1", {"mass_factor": 1.0, "stiffness_factor": 1.0})
    nominal = df[(df.mass_factor == 1.0) & (df.stiffness_factor == 1.0)].f1.iloc[0]
    assert rel.to_numpy() == pytest.approx(df.f1.to_numpy() / nominal, rel=1e-15)
    assert rel[(df.mass_factor == 1.0) & (df.stiffness_factor == 1.0)].iloc[0] == 1.0
    assert rel.index.equals(df.index)


def test_T17_relative_to_by_group():
    """ by: one reference row per group (here per payload), each group divided by its own """
    df = sweep(set_A(), mass_factor=[0.8, 1.0], stiffness_factor=[0.9, 1.0], m_P=[0, 16])
    rel = relative_to(df, "f1", {"mass_factor": 1.0, "stiffness_factor": 1.0}, by="m_P")
    for m in (0, 16):
        sub = df[df.m_P == m]
        nominal = sub[(sub.mass_factor == 1.0) & (sub.stiffness_factor == 1.0)].f1.iloc[0]
        assert rel[sub.index].to_numpy() == pytest.approx(sub.f1.to_numpy() / nominal, rel=1e-15)


def test_T18_relative_to_matches_with_tolerance_and_reports_missing_reference():
    """ Values from linspace are matched with np.isclose; a missing reference row is a clear error """
    df = sweep(set_A(), stiffness_factor=np.linspace(0.8, 1.2, 41))      # 1.0 not exact in float
    rel = relative_to(df, "f1", {"stiffness_factor": 1.0})
    assert np.isclose(rel, 1.0).sum() == 1
    with pytest.raises(ValueError, match="0 rows match"):
        relative_to(df[df.stiffness_factor > 1.05], "f1", {"stiffness_factor": 1.0})
    df2 = sweep(set_A(), mass_factor=[0.8, 1.0], m_P=[0, 16])
    with pytest.raises(ValueError, match="m_P = 16"):
        relative_to(df2[~((df2.m_P == 16) & (df2.mass_factor == 1.0))], "f1",
                    {"mass_factor": 1.0}, by="m_P")

