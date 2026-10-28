""" Unit tests for n1/params.py
Each test compares ArmParams with a quantity computed independently
"""

import pytest
from dataclasses import FrozenInstanceError

from n1.params import ArmParams


def make_arm(**changes):
    """ Reference arm used by all tests"""
    base = dict(l1=0.5, l2=0.4,
                m1=4.0, lc1=0.2, Ic1=0.05,
                m2=3.0, lc2=0.18, Ic2=0.03,
                k1=1e4, k2=1e4,
                m_B=2.0, I_B=0.004,
                m_C=1.5, I_C=0.01,
                m_P=5.0, I_P=0.02)
    base.update(changes)
    return ArmParams(**base)


def test_T1_huygens_about_B():
    """ Inertia of link 2 about B: composite formula vs direct sum over the bodies """
    p = make_arm()
    M2, lc2_eff, Ic2_eff = p.composite_link2
    # composite
    composite = Ic2_eff + M2 * lc2_eff ** 2
    # direct: tube (center at lc2), wrist and payload (both at l2 from B)
    direct = ((p.Ic2 + p.m2 * p.lc2 ** 2)
              + (p.I_C + p.m_C * p.l2 ** 2)
              + (p.I_P + p.m_P * p.l2 ** 2))
    assert composite == pytest.approx(direct)


def test_T2_stretched_arm():
    """ q2 = 0 : a1 + 2*a2 = total inertia of the arm about A, body by body """
    p = make_arm()
    a1, a2, a3 = p.inertia_coeffs
    # link 1 and elbow actuator are at the same distance from A for any q2
    # link 2 bodies are at (l1 + distance along link 2) from A
    direct = ((p.Ic1 + p.m1 * p.lc1 ** 2)
              + (p.I_B + p.m_B * p.l1 ** 2)
              + (p.Ic2 + p.m2 * (p.l1 + p.lc2) ** 2)
              + (p.I_C + p.m_C * (p.l1 + p.l2) ** 2)
              + (p.I_P + p.m_P * (p.l1 + p.l2) ** 2))
    assert a1 + 2 * a2 == pytest.approx(direct)


def test_T3_folded_arm():
    """ q2 = pi : a1 - 2*a2 = total inertia about A with link 2 folded back on link 1 """
    p = make_arm()
    a1, a2, a3 = p.inertia_coeffs
    # link 2 bodies are now at (l1 - distance along link 2) from A (squared: sign irrelevant)
    direct = ((p.Ic1 + p.m1 * p.lc1 ** 2)
              + (p.I_B + p.m_B * p.l1 ** 2)
              + (p.Ic2 + p.m2 * (p.l1 - p.lc2) ** 2)
              + (p.I_C + p.m_C * (p.l1 - p.l2) ** 2)
              + (p.I_P + p.m_P * (p.l1 - p.l2) ** 2))
    assert a1 - 2 * a2 == pytest.approx(direct)


def test_T4_bare_tube():
    """ No wrist, no payload : composite link 2 must reduce to the tube alone """
    p = make_arm(m_C=0.0, I_C=0.0, m_P=0.0, I_P=0.0)
    M2, lc2_eff, Ic2_eff = p.composite_link2
    assert M2 == pytest.approx(p.m2)
    assert lc2_eff == pytest.approx(p.lc2)
    assert Ic2_eff == pytest.approx(p.Ic2)


def test_T6_immutability():
    """ with_ returns a NEW object, the original is unchanged, direct assignment is forbidden """
    p = make_arm()
    p2 = p.with_(m_P=16.0)
    assert p2.m_P == 16.0           # the variant has the new value
    assert p.m_P == 5.0             # the original did not move
    assert p2 is not p              # two distinct objects
    with pytest.raises(FrozenInstanceError):
        p.k1 = 5.0                  # frozen dataclass: assignment must fail


def test_T7_validation():
    """ Default lumped masses (0) are accepted, invalid inputs raise ValueError """
    ArmParams(l1=0.5, l2=0.4, m1=4.0, lc1=0.2, Ic1=0.05,
              m2=3.0, lc2=0.18, Ic2=0.03, k1=1e4, k2=1e4)    # must not raise
    with pytest.raises(ValueError):
        make_arm(m1=-1.0)           # negative mass
    with pytest.raises(ValueError):
        make_arm(k1=0.0)            # zero stiffness
    with pytest.raises(ValueError):
        make_arm(l2=-0.4)           # negative length