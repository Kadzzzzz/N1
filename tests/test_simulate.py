""" Unit tests for n1/simulate.py
Each test compares the non-linear time integration with a quantity known independently
(equilibrium, energy balance, modal solution of the linearised model, impulse-momentum)
"""

import numpy as np
import pytest

from n1.params import ArmParams
from n1.dynamics import mass_matrix, tcp_jacobian
from n1.modal import modal_analysis, linearized_matrices
from n1.simulate import simulate, free_vibration, hammer_velocity, vibration_energy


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


def damped(p, zeta=0.02):
    """ Joint dampers d_i = 2 zeta k_i / omega_1 (Bottin et al. 2020, eq. 12) """
    f, _ = modal_analysis(Q_EQ, p)
    beta = 2 * zeta / (2 * np.pi * f[0])
    return p.with_(d1=beta * p.k1, d2=beta * p.k2)


Q_EQ = np.radians([0.0, 90.0])          # elbow at 90 deg: f = 4.602 / 11.606 Hz


def test_T1_rest_at_equilibrium():
    """ Start exactly at (q_eq, 0) with motors at theta_eq: the arm does not move
    (statics and dynamics describe the same arm) """
    t, q, qd, _ = free_vibration(Q_EQ, make_arm(), t_end=1.0)
    assert np.max(np.abs(q - Q_EQ[:, None])) < 1e-10
    assert np.max(np.abs(qd)) < 1e-9


def test_T2_output_shapes():
    """ simulate returns t (N,), q (2, N), qd (2, N) with N = t_end * fs """
    t, q, qd, _ = free_vibration(Q_EQ, make_arm(), t_end=0.5, fs=1000.0)
    assert t.shape == (500,)
    assert q.shape == (2, 500)
    assert qd.shape == (2, 500)
    assert t[1] - t[0] == pytest.approx(1e-3)


def test_T3_energy_conservation():
    """ D = 0, motors locked: the vibration energy is constant (checks the integrator).
    Measured relative to the VIBRATION energy, not to the total energy """
    p = make_arm()
    _, phi = modal_analysis(Q_EQ, p)
    alpha0 = 1e-3 * (phi[:, 0] + phi[:, 1])
    t, q, qd, theta = free_vibration(Q_EQ, p, alpha0=alpha0, t_end=5.0)
    E = vibration_energy(q, qd, theta, Q_EQ, p)
    assert np.max(np.abs(E - E[0])) / E[0] < 1e-7


def test_T4_initial_energy():
    """ Initial vibration energy = linearised strain energy 1/2 alpha0^T K0 alpha0
    = 1/2 eps^2 (w1^2 + w2^2) for mass-normalised modes (to first order in eps) """
    p = make_arm()
    f, phi = modal_analysis(Q_EQ, p)
    eps = 1e-4
    alpha0 = eps * (phi[:, 0] + phi[:, 1])
    t, q, qd, theta = free_vibration(Q_EQ, p, alpha0=alpha0, t_end=0.01)
    E0 = vibration_energy(q[:, :1], qd[:, :1], theta, Q_EQ, p)[0]
    w2 = (2 * np.pi * f) ** 2
    assert E0 == pytest.approx(0.5 * eps ** 2 * w2.sum(), rel=1e-3)


def test_T5_dissipation():
    """ D > 0: dH/dt = -qd^T D qd <= 0, the vibration energy can only decrease """
    p = damped(make_arm())
    _, phi = modal_analysis(Q_EQ, p)
    t, q, qd, theta = free_vibration(Q_EQ, p, alpha0=1e-3 * (phi[:, 0] + phi[:, 1]), t_end=3.0)
    E = vibration_energy(q, qd, theta, Q_EQ, p)
    assert np.all(np.diff(E) <= 1e-10 * E[0])
    assert E[-1] < 0.05 * E[0]                       # and it really decays


def test_T6_pure_mode():
    """ alpha0 = eps * phi_1: mode 2 is not excited. Projection on mode 2 = phi_2^T M0 alpha(t)
    (mass-normalised modes) """
    p = make_arm()
    _, phi = modal_analysis(Q_EQ, p)
    M0, _ = linearized_matrices(Q_EQ, p)
    eps = 1e-4
    t, q, qd, _ = free_vibration(Q_EQ, p, alpha0=eps * phi[:, 0], t_end=2.0)
    alpha = q - Q_EQ[:, None]
    leak = phi[:, 1] @ M0 @ alpha
    assert np.max(np.abs(leak)) < 1e-3 * eps


def test_T7_linear_limit():
    """ Path A vs path B: for alpha0 = eps (phi_1 + phi_2), the non-linear response tends to
    the modal solution eps * sum_r phi_r cos(w_r t). The error divided by eps scales like eps
    (non-linear terms are O(eps^2)), which validates the linearisation (hypothesis H6) """
    p = make_arm()
    f, phi = modal_analysis(Q_EQ, p)
    w = 2 * np.pi * f
    errors = []
    for eps in (1e-3, 1e-4):
        t, q, _, _ = free_vibration(Q_EQ, p, alpha0=eps * (phi[:, 0] + phi[:, 1]), t_end=2.0)
        linear = Q_EQ[:, None] + eps * (np.outer(phi[:, 0], np.cos(w[0] * t))
                                        + np.outer(phi[:, 1], np.cos(w[1] * t)))
        errors.append(np.max(np.abs(q - linear)) / eps)
    assert errors[0] < 1e-3                          # already close at eps = 1e-3 rad
    assert 5.0 < errors[0] / errors[1] < 20.0        # error / eps proportional to eps


def test_T8_hammer_velocity():
    """ Impulse I at the TCP: M0 qd0 = J^T I (impulse-momentum), injected energy > 0,
    reference value for I = (0, -1) N s """
    p = make_arm()
    I = np.array([0.0, -1.0])
    qd0 = hammer_velocity(Q_EQ, p, I)
    M0 = mass_matrix(Q_EQ, p)
    J = tcp_jacobian(Q_EQ, p)
    assert M0 @ qd0 == pytest.approx(J.T @ I, rel=1e-12)
    assert 0.5 * qd0 @ M0 @ qd0 > 0
    assert qd0 == pytest.approx([-0.0904138, 0.0904138], rel=1e-5)


def test_T9_hammer_energy_conserved():
    """ After the hammer blow, the vibration energy equals the injected kinetic energy
    1/2 qd0^T M0 qd0 and stays constant (D = 0) """
    p = make_arm()
    qd0 = hammer_velocity(Q_EQ, p, [0.0, -1.0])
    t, q, qd, theta = free_vibration(Q_EQ, p, qd0=qd0, t_end=2.0)
    E = vibration_energy(q, qd, theta, Q_EQ, p)
    M0 = mass_matrix(Q_EQ, p)
    assert E[0] == pytest.approx(0.5 * qd0 @ M0 @ qd0, rel=1e-12)
    assert np.max(np.abs(E - E[0])) / E[0] < 1e-7