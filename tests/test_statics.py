""" Unit tests for n1/statics.py
Each test compares the static equilibrium with a quantity computed independently
(force balance, closed-form deflection, direct <-> inverse round trip)
"""

import numpy as np
import pytest

from n1.params import ArmParams
from n1.dynamics import gravity_vector
from n1.statics import (stability_control, motor_angles_for_equilibrium_pose,
                        equilibrium_pose_from_motor_angle, static_deflection)


def make_arm(**changes):
    """ Reference arm: set A (UR16e, Hubert et al. 2025a) with gravity, wrist and payload """
    m1, lc1, I_A1 = 4.83, 0.377, 0.794
    base = dict(l1=0.4784, l2=0.480,
                m1=m1, lc1=lc1, Ic1=I_A1 - m1 * lc1 ** 2,
                m2=3.65, lc2=0.352, Ic2=0.037,
                k1=1e4, k2=1e4,
                m_B=1.0, m_C=0.5, m_P=16.0,
                g=9.81)
    base.update(changes)
    return ArmParams(**base)


def deg(*angles):
    return np.radians(angles)


POSES = [deg(0, 0), deg(30, 70), deg(-45, 120), deg(80, -60), deg(10, 150)]


@pytest.mark.parametrize("q_eq", POSES)
def test_T1_direct_problem_balance(q_eq):
    """ theta from the direct problem satisfies G(q_eq) + K (q_eq - theta) = 0 """
    p = make_arm()
    theta = motor_angles_for_equilibrium_pose(q_eq, p)
    residual = gravity_vector(q_eq, p) + p.K @ (q_eq - theta)
    assert residual == pytest.approx([0.0, 0.0], abs=1e-10)


@pytest.mark.parametrize("q_eq", POSES)
def test_T2_round_trip(q_eq):
    """ Inverse problem applied to the direct solution gives back q_eq """
    p = make_arm()
    theta = motor_angles_for_equilibrium_pose(q_eq, p)
    q = equilibrium_pose_from_motor_angle(theta, p)
    assert q == pytest.approx(q_eq, abs=1e-10)


def test_T3_no_gravity():
    """ g = 0: no load on the springs, theta = q_eq and zero deflection """
    p = make_arm(g=0.0)
    q_eq = deg(30, 70)
    assert motor_angles_for_equilibrium_pose(q_eq, p) == pytest.approx(q_eq, abs=1e-15)
    assert static_deflection(q_eq, p) == pytest.approx([0.0, 0.0], abs=1e-15)


def test_T4_horizontal_stretched_arm():
    """ Horizontal stretched arm: deflection = -K^-1 G in closed form, with the gravity
    moments about A and B summed body by body (independent of params.gravity_coeffs) """
    p = make_arm()
    # moment of all weights about B (link 2 + wrist + payload)
    moment_B = p.g * (p.m2 * p.lc2 + (p.m_C + p.m_P) * p.l2)
    # moment of all weights about A
    moment_A = p.g * (p.m1 * p.lc1 + p.m_B * p.l1
                      + p.m2 * (p.l1 + p.lc2) + (p.m_C + p.m_P) * (p.l1 + p.l2))
    deflection = static_deflection(deg(0, 0), p)
    assert deflection == pytest.approx([-moment_A / p.k1, -moment_B / p.k2], rel=1e-12)
    assert np.all(deflection < 0)                    # the arm sags below the motor angles


def test_T5_vertical_arm():
    """ Stretched arm pointing straight up: no gravity moment, zero deflection """
    p = make_arm()
    assert static_deflection(deg(90, 0), p) == pytest.approx([0.0, 0.0], abs=1e-12)


def test_T6_deflection_scales_with_compliance():
    """ Linear springs: doubling both stiffnesses halves the deflection """
    p = make_arm()
    q_eq = deg(30, 70)
    d1 = static_deflection(q_eq, p)
    d2 = static_deflection(q_eq, p.with_(k1=2 * p.k1, k2=2 * p.k2))
    assert d2 == pytest.approx(d1 / 2, rel=1e-12)


def test_T7_order_of_magnitude():
    """ Nominal cobot (16 kg), horizontal stretched arm: largest deflection at the shoulder,
    g (A + B) / k1, about 2e-2 rad, i.e. a TCP sag of about 20 mm (same order as the
    23 mm used for the Christian bound in the N1 guideline) """
    p = make_arm()
    deflection = static_deflection(deg(0, 0), p)
    A, B = p.gravity_coeffs
    assert np.max(np.abs(deflection)) == pytest.approx(p.g * (A + B) / p.k1, rel=1e-12)
    assert np.max(np.abs(deflection)) < 0.05


def test_T8_stability_control():
    """ Nominal arm: stable everywhere. Joints softer than the gravity moment, arm pointing up:
    unstable (inverted pendulum) """
    p = make_arm()
    for q in POSES + [deg(90, 0)]:
        assert stability_control(q, p)
    soft = make_arm(k1=10.0, k2=10.0)
    assert not stability_control(deg(90, 0), soft)
    assert stability_control(deg(-90, 0), soft)      # hanging down: gravity stiffens


def test_T9_inverse_problem_rejects_unstable_equilibrium():
    """ Motors pointing straight up with very soft joints: q = theta is an equilibrium
    (no gravity moment) but an unstable one -> RuntimeError """
    soft = make_arm(k1=10.0, k2=10.0)
    with pytest.raises(RuntimeError):
        equilibrium_pose_from_motor_angle(deg(90, 0), soft)