""" Unit tests for n1/sweeps.py
Each test compares the sweep output with a direct computation or an exact scaling law
"""

import numpy as np
import pandas as pd
import pytest

from n1.params import ArmParams
from n1.modal import modal_analysis
from n1.sweeps import scale_link_mass, evaluate, sweep


def make_arm(**changes):
    """ Reference arm: set A (UR16e, Hubert et al. 2025a), gravity and 16 kg payload """
    m1, lc1, I_A1 = 4.83, 0.377, 0.794
    base = dict(l1=0.4784, l2=0.480,
                m1=m1, lc1=lc1, Ic1=I_A1 - m1 * lc1 ** 2,
                m2=3.65, lc2=0.352, Ic2=0.037,
                k1=1e4, k2=1e4,
                m_P=16.0, g=9.81)
    base.update(changes)
    return ArmParams(**base)


Q_EQ = np.radians([0.0, 90.0])
POSES = [np.radians([0.0, b]) for b in (-120, -60, 0, 45, 90, 150)]


def test_T1_evaluate_matches_modal():
    """ One row of evaluate = modal_analysis at the same point (set A, 16 kg, 90 deg) """
    p = make_arm()
    row = evaluate(p, Q_EQ)
    f, phi = modal_analysis(Q_EQ, p)
    assert row["stable"]
    assert [row["f1"], row["f2"]] == pytest.approx(f, rel=1e-12)
    assert [row["f1"], row["f2"]] == pytest.approx([4.6023, 11.6057], rel=1e-4)
    assert row["phi21"] == pytest.approx(phi[1, 0], rel=1e-12)
    assert row["q2_deg"] == pytest.approx(90.0)


def test_T2_number_of_rows():
    """ rows = product of the range lengths x number of poses """
    df = sweep(make_arm(), POSES, k2=[1e3, 1e4, 1e5], m_P=[0.0, 8.0])
    assert len(df) == 3 * 2 * len(POSES)
    df = sweep(make_arm(), POSES)                         # pure configuration sweep
    assert len(df) == len(POSES)


def test_T3_sqrt_k_law():
    """ g = 0, both stiffnesses x lambda: f x sqrt(lambda) exactly (K0 = lambda K) """
    p = make_arm(g=0.0)
    lambdas = np.array([0.1, 1.0, 10.0])
    df = sweep(p, [Q_EQ], k1=[1e4], k2=[1e4])             # reference
    f_ref = df[["f1", "f2"]].to_numpy()[0]
    for lam in lambdas:
        row = evaluate(p.with_(k1=lam * 1e4, k2=lam * 1e4), Q_EQ)
        assert [row["f1"], row["f2"]] == pytest.approx(f_ref * np.sqrt(lam), rel=1e-10)


def test_T4_scale_link_mass():
    """ Factor 1 = identity. Links only (no lumped masses, no payload), g = 0:
    all inertia comes from the links, M0 x lambda -> f / sqrt(lambda) exactly """
    p = make_arm()
    assert scale_link_mass(p, 1.0) == p
    p_links = make_arm(m_P=0.0, g=0.0)
    f_ref, _ = modal_analysis(Q_EQ, p_links)
    for lam in (0.15, 1.0):
        q = scale_link_mass(p_links, lam)
        assert q.lc1 == p_links.lc1 and q.lc2 == p_links.lc2      # geometry unchanged
        f, _ = modal_analysis(Q_EQ, q)
        assert f == pytest.approx(f_ref / np.sqrt(lam), rel=1e-10)


def test_T5_payload_lowers_f1():
    """ f1 decreases strictly with the payload (inertia at the tip) """
    df = sweep(make_arm(), [Q_EQ], m_P=[0.0, 4.0, 8.0, 12.0, 16.0])
    assert np.all(np.diff(df["f1"].to_numpy()) < 0)


def test_T6_energy_shares_sum_to_one():
    """ e1r + e2r = 1 for every mode on every row """
    df = sweep(make_arm(), POSES, k2=[1e3, 1e4, 1e5])
    for r in (1, 2):
        assert (df[f"e1{r}"] + df[f"e2{r}"]).to_numpy() == pytest.approx(1.0, rel=1e-12)


def test_T7_buckling_does_not_stop_the_sweep():
    """ Joints too soft, arm pointing up: stable = False and f = NaN, the other points computed """
    poses = [np.radians([90.0, 0.0]), np.radians([-90.0, 0.0])]
    df = sweep(make_arm(), poses, k1=[10.0], k2=[10.0])
    up, down = df.iloc[0], df.iloc[1]
    assert not up["stable"] and np.isnan(up["f1"])
    assert down["stable"] and down["f1"] > 0


def test_T8_rows_contain_all_inputs():
    """ Each row holds every ArmParams field: the CSV is self-sufficient (reusability) """
    df = sweep(make_arm(), [Q_EQ], m_P=[0.0, 16.0])
    for name in ArmParams.field_names():
        assert name in df.columns
    assert df["m_P"].tolist() == [0.0, 16.0]


def test_T9_unknown_parameter():
    """ A typo in a parameter name raises an error instead of being silently ignored """
    with pytest.raises(ValueError):
        sweep(make_arm(), [Q_EQ], k3=[1e4])


def test_T10_csv_round_trip(tmp_path):
    """ Save and reload: same table """
    df = sweep(make_arm(), POSES, m_P=[0.0, 16.0])
    path = tmp_path / "sweep.csv"
    df.to_csv(path, index=False)
    df2 = pd.read_csv(path)
    numeric = df.select_dtypes("number").columns
    assert np.allclose(df[numeric].to_numpy(), df2[numeric].to_numpy(), rtol=1e-12, equal_nan=True)