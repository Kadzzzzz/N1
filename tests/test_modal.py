""" Unit tests for n1/modal.py
Each test compares the modal analysis with a quantity computed independently
(closed-form solution, limit case, finite differences, symmetry)
"""

import numpy as np
import pytest

from n1.params import ArmParams, set_A
from n1.model import tcp_position, tcp_jacobian
from n1.modal import (linearized_matrices, modal_analysis, tcp_mode_shape, strain_energy_share,
                      static_compliance, compliance_ellipse, with_joint_damping, modal_damping,
                      frf_tcp, hammer_response, kinetic_energy_share, one_joint_frequency,
                      dunkerley_bound)
from n1.simulate import free_vibration, hammer_velocity


def make_arm(**changes):
    """ Reference arm: set A (UR16e, Hubert et al. 2025a), no payload, no gravity """
    m1, lc1, I_A1 = 4.83, 0.377, 0.794
    base = dict(l1=0.4784, l2=0.480,
                m1=m1, lc1=lc1, Ic1=I_A1 - m1 * lc1 ** 2,
                m2=3.65, lc2=0.352, Ic2=0.037,
                k1=1e4, k2=1e4,
                g=0.0)
    base.update(changes)
    return ArmParams(**base)


def deg(*angles):
    return np.radians(angles)


def test_T1_reference_values():
    """ Set A, g = 0: frequencies of the N1 guideline (26.10), recomputed independently """
    p = make_arm()
    f, _ = modal_analysis(deg(0, 0), p)
    assert f == pytest.approx([8.2467, 47.4305], rel=1e-4)
    f, _ = modal_analysis(deg(0, 90), p)
    assert f == pytest.approx([10.6004, 26.7636], rel=1e-4)


@pytest.mark.parametrize("q2", [-150, -90, -30, 0, 45, 120])
def test_T2_closed_form(q2):
    """ g = 0: det(K - w^2 M0) = 0 is a quadratic in w^2 (Pietrus & Gierlak 2023, eq. 44-45) """
    p = make_arm(k1=4e4, k2=1.5e4)                  # k1 != k2 to test the coupling
    a1, a2, a3 = p.inertia_coeffs
    c2 = np.cos(np.radians(q2))
    m11, m12, m22 = a1 + 2 * a2 * c2, a3 + a2 * c2, a3
    # (k1 - w2 m11)(k2 - w2 m22) - w2^2 m12^2 = 0
    w2 = np.sort(np.roots([m11 * m22 - m12 ** 2,
                           -(p.k1 * m22 + p.k2 * m11),
                           p.k1 * p.k2]).real)
    f, _ = modal_analysis(deg(0, q2), p)
    assert f == pytest.approx(np.sqrt(w2) / (2 * np.pi), rel=1e-10)


def test_T3_mass_normalisation():
    """ Phi^T M0 Phi = I and Phi^T K0 Phi = diag(w^2), also with gravity and payload """
    p = make_arm(g=9.81, m_P=16.0)
    q = deg(30, 70)
    M0, K0 = linearized_matrices(q, p)
    f, phi = modal_analysis(q, p)
    w2 = (2 * np.pi * f) ** 2
    assert phi.T @ M0 @ phi == pytest.approx(np.eye(2), abs=1e-10)
    assert phi.T @ K0 @ phi == pytest.approx(np.diag(w2), rel=1e-10, abs=1e-6)


def test_T4_rigid_joint_limits():
    """ One joint infinitely stiff -> 1-DOF system (Spong 1987, k -> infinity) """
    q = deg(0, 90)
    # k1 -> inf: only q2 moves, inertia a3
    p = make_arm(k1=1e10)
    _, _, a3 = p.inertia_coeffs
    f, _ = modal_analysis(q, p)
    assert f[0] == pytest.approx(np.sqrt(p.k2 / a3) / (2 * np.pi), rel=1e-5)
    # k2 -> inf: the arm rotates as one body about A, inertia a1 + 2 a2 cos q2
    p = make_arm(k2=1e10)
    a1, a2, _ = p.inertia_coeffs
    f, _ = modal_analysis(q, p)
    assert f[0] == pytest.approx(np.sqrt(p.k1 / (a1 + 2 * a2 * np.cos(q[1]))) / (2 * np.pi),
                                 rel=1e-5)


def test_T5_symmetry_and_q1_independence():
    """ g = 0: f(q2) = f(-q2) and f does not depend on q1 (Pietrus & Gierlak 2023, p. 518) """
    p = make_arm()
    f_ref, _ = modal_analysis(deg(0, 60), p)
    f_sym, _ = modal_analysis(deg(0, -60), p)
    assert f_sym == pytest.approx(f_ref, rel=1e-12)
    for q1 in (-90, 45, 135):
        f, _ = modal_analysis(deg(q1, 60), p)
        assert f == pytest.approx(f_ref, rel=1e-12)


@pytest.mark.parametrize("q2", np.arange(-150, 151, 10))
@pytest.mark.parametrize("k2", [1e3, 1e4, 1e5])
def test_T6_sign_convention(q2, k2):
    """ In every mode, the component of largest absolute value is positive """
    p = make_arm(k2=k2, g=9.81, m_P=5.0)
    _, phi = modal_analysis(deg(20, q2), p)
    for r in range(phi.shape[1]):
        assert phi[np.argmax(np.abs(phi[:, r])), r] > 0


def test_T7_in_phase_and_opposite_modes():
    """ Elbow at 90 deg: mode 1 = joints in phase, mode 2 = joints in opposition
    (Pietrus & Gierlak 2023, Fig. 4) """
    _, phi = modal_analysis(deg(0, 90), make_arm())
    assert phi[0, 0] * phi[1, 0] > 0
    assert phi[0, 1] * phi[1, 1] < 0


def test_T8_gravity_stiffness_effect():
    """ Stretched arm: gravity softens it pointing up, stiffens it hanging down,
    no effect when horizontal (sign of sin q1 in dG/dq) """
    p0 = make_arm(m_P=16.0)
    pg = p0.with_(g=9.81)
    f_ref, _ = modal_analysis(deg(0, 0), p0)
    f_up, _ = modal_analysis(deg(90, 0), pg)
    f_down, _ = modal_analysis(deg(-90, 0), pg)
    f_hor, _ = modal_analysis(deg(0, 0), pg)
    assert f_up[0] < f_ref[0] < f_down[0]
    assert f_hor == pytest.approx(f_ref, rel=1e-12)
    assert abs(f_up[0] / f_ref[0] - 1) < 0.05        # small effect for realistic stiffness


def test_T9_buckling():
    """ Joints too soft for the arm pointing up: K0 not positive definite -> RuntimeError """
    p = make_arm(g=9.81, k1=10.0, k2=10.0)
    with pytest.raises(RuntimeError):
        modal_analysis(deg(90, 0), p)


def test_T10_strain_energy_share():
    """ Columns sum to 1; with g = 0, e_ir = d ln(w_r^2) / d ln(k_i) (finite differences) """
    p = make_arm()
    q = deg(0, 90)
    f, phi = modal_analysis(q, p)
    e = strain_energy_share(phi, p)
    assert e.sum(axis=0) == pytest.approx([1.0, 1.0], rel=1e-12)
    h = 1e-6
    for i, name in enumerate(("k1", "k2")):
        k = getattr(p, name)
        f_plus, _ = modal_analysis(q, p.with_(**{name: k * (1 + h)}))
        f_minus, _ = modal_analysis(q, p.with_(**{name: k * (1 - h)}))
        sensitivity = (np.log(f_plus ** 2) - np.log(f_minus ** 2)) / (np.log(1 + h) - np.log(1 - h))
        assert e[i] == pytest.approx(sensitivity, abs=1e-6)


def test_T11_strain_energy_rigid_elbow():
    """ Very stiff elbow: mode 1 stores all its energy in the shoulder """
    p = make_arm(k2=1e8)
    _, phi = modal_analysis(deg(0, 90), p)
    assert strain_energy_share(phi, p)[0, 0] == pytest.approx(1.0, abs=1e-3)


def test_T12_tcp_mode_shape():
    """ U = J Phi vs central finite difference of the TCP position along each mode;
    stretched arm: the TCP can only move perpendicular to the arm (det J = 0) """
    p = make_arm()
    q = deg(30, 70)
    _, phi = modal_analysis(q, p)
    U = tcp_mode_shape(q, phi, p)
    h = 1e-7
    for r in range(phi.shape[1]):
        fd = (tcp_position(q + h * phi[:, r], p) - tcp_position(q - h * phi[:, r], p)) / (2 * h)
        assert U[:, r] == pytest.approx(fd, rel=1e-6, abs=1e-9)
    q1 = np.radians(30)
    q = np.array([q1, 0.0])
    _, phi = modal_analysis(q, p)
    U = tcp_mode_shape(q, phi, p)
    arm_direction = np.array([np.cos(q1), np.sin(q1)])
    assert arm_direction @ U == pytest.approx([0.0, 0.0], abs=1e-12)


# ---------------------------------------------------------------------------
# Static compliance and damping (step 3a)
# ---------------------------------------------------------------------------

Q = deg(20, 70)  # generic pose (no symmetry)


def test_T13_compliance_is_static_response():
    """ C F = TCP displacement obtained by solving the linearised statics K0 dq = J^T F
    independently; C is symmetric. With gravity and payload (K0 != K) """
    p = set_A()
    C = static_compliance(Q, p)
    _, K0 = linearized_matrices(Q, p)
    J = tcp_jacobian(Q, p)
    F = np.array([3.0, -7.0])
    assert C @ F == pytest.approx(J @ np.linalg.solve(K0, J.T @ F), rel=1e-12)
    assert C == pytest.approx(C.T, rel=1e-12)


def test_T14_compliance_closed_form_without_gravity():
    """ g = 0: K0 = K diagonal, so C = J1 J1^T / k1 + J2 J2^T / k2 (J_i = column i of J) """
    p = make_arm(k1=4e4, k2=1.5e4)
    J = tcp_jacobian(Q, p)
    C_ref = np.outer(J[:, 0], J[:, 0]) / p.k1 + np.outer(J[:, 1], J[:, 1]) / p.k2
    assert static_compliance(Q, p) == pytest.approx(C_ref, rel=1e-12)


def test_T15_ellipse_stretched_arm():
    """ Stretched arm (det J = 0): the TCP cannot move along the arm, so the smallest compliance
    is zero and the most compliant direction is perpendicular to the arm """
    p = set_A()
    q1 = np.radians(30.0)
    c_max, c_min, angle = compliance_ellipse(static_compliance([q1, 0.0], p))
    assert c_max > 0
    assert c_min < 1e-9 * c_max
    assert abs(np.cos(angle - q1)) < 1e-6


def test_T16_joint_damping_proportional():
    """ D = (2 zeta / w1) K (g = 0, exact): zeta_1 = zeta and zeta_2 = zeta w2 / w1;
    the original arm is unchanged """
    p0 = make_arm()
    p = with_joint_damping(p0, 0.02, Q)
    assert p0.d1 == 0.0 and p0.d2 == 0.0
    f, phi = modal_analysis(Q, p)
    assert modal_damping(f, phi, p, "joint") == pytest.approx([0.02, 0.02 * f[1] / f[0]],
                                                              rel=1e-10)


def test_T17_modal_damping_options():
    """ 'modal': the same zeta for every mode; missing zeta or unknown model -> ValueError """
    p = make_arm()
    f, phi = modal_analysis(Q, p)
    assert modal_damping(f, phi, p, "modal", 0.03) == pytest.approx([0.03, 0.03])
    assert modal_damping(f, phi, p, "joint") == pytest.approx([0.0, 0.0])  # d1 = d2 = 0
    with pytest.raises(ValueError):
        modal_damping(f, phi, p, "modal")
    with pytest.raises(ValueError):
        modal_damping(f, phi, p, "rayleigh")


# ---------------------------------------------------------------------------
# Linear responses (step 3b)
# ---------------------------------------------------------------------------


def test_T18_frf_static_limit():
    """ H(0) = sum U_r U_r^T / w_r^2 = J K0^-1 J^T = static compliance, purely real """
    p = set_A()
    H0 = frf_tcp(Q, p, [0.0], 0.02)[0]
    assert H0.real == pytest.approx(static_compliance(Q, p), rel=1e-10)
    assert np.max(np.abs(H0.imag)) < 1e-15


def test_T19_frf_peak_at_first_mode():
    """ |H_yy| peaks at f1 (set A, 16 kg, pose (20, 70) deg: f1 = 4.034 Hz) and the peak is
    about 1 / (2 zeta) times the static value (resonance of a 1-DOF oscillator) """
    p = set_A()
    f, _ = modal_analysis(Q, p)
    freqs = np.linspace(0.1, 2 * f[1], 4000)
    H_yy = np.abs(frf_tcp(Q, p, freqs, 0.02)[:, 1, 1])
    assert freqs[np.argmax(H_yy)] == pytest.approx(f[0], rel=2e-3)
    assert H_yy.max() > 10 * H_yy[0]


def test_T20_hammer_initial_velocity():
    """ alpha(0) = 0 and alpha'(0) = phi eta'(0) = M0^-1 J^T I (impulse-momentum, simulate.py) """
    p = set_A()
    I = np.array([0.0, -1.0])
    h = 1e-7
    alpha, eta = hammer_response(Q, p, I, [0.0, h], [0.02, 0.02])
    assert alpha[:, 0] == pytest.approx([0.0, 0.0], abs=1e-15)
    assert alpha[:, 1] / h == pytest.approx(hammer_velocity(Q, p, I), rel=1e-5)
    assert eta.shape == (2, 2)


def test_T21_hammer_linear_vs_nonlinear():
    """ Small impulse, D = 0: analytic modal response (path B) = non-linear simulation (path A) """
    p = set_A()
    I = np.array([0.0, -0.05])
    t, q, _, _ = free_vibration(Q, p, qd0=hammer_velocity(Q, p, I), t_end=1.0)
    alpha, _ = hammer_response(Q, p, I, t, 0.0)
    error = np.max(np.abs(q - Q[:, None] - alpha)) / np.max(np.abs(alpha))
    assert error < 1e-3


def test_T22_hammer_damped_envelope():
    """ With damping, eta_r stays below its envelope eta_r'(0) exp(-zeta_r w_r t) / w_dr
    and touches it (|sin| = 1): the decay rate is zeta_r w_r """
    p = set_A()
    f, phi = modal_analysis(Q, p)
    zetas = np.array([0.02, 0.05])
    I = np.array([0.0, -1.0])
    t = np.linspace(0.0, 5.0, 50001)
    _, eta = hammer_response(Q, p, I, t, zetas)
    eta_dot0 = tcp_mode_shape(Q, phi, p).T @ I
    omega_r = 2 * np.pi * f
    omega_d = omega_r * np.sqrt(1 - zetas ** 2)
    for r in range(2):
        envelope = np.abs(eta_dot0[r]) / omega_d[r] * np.exp(-zetas[r] * omega_r[r] * t)
        assert np.all(np.abs(eta[r]) <= envelope * (1 + 1e-9))
        assert np.max(np.abs(eta[r]) / envelope) > 0.999

# ---------------------------------------------------------------------------
# Kinetic energy share (figures F3)
# ---------------------------------------------------------------------------

def test_T23_kinetic_energy_share():
    """ Shares of each mode sum to 1; with g = 0 the share of a body equals
    -d ln(w^2) / d ln(s) when its mass and inertia are scaled by s (finite differences) """
    p = set_A(g=0.0, m_B=1.0, I_B=0.01, m_C=0.5)
    f, phi = modal_analysis(Q, p)
    shares = kinetic_energy_share(Q, phi, p)
    assert sum(shares.values()) == pytest.approx([1.0, 1.0], rel=1e-12)
    h = 1e-6
    for body, (m, I) in {"link1": ("m1", "Ic1"), "elbow": ("m_B", "I_B"),
                         "payload": ("m_P", "I_P")}.items():
        up = p.with_(**{m: getattr(p, m) * (1 + h), I: getattr(p, I) * (1 + h)})
        down = p.with_(**{m: getattr(p, m) * (1 - h), I: getattr(p, I) * (1 - h)})
        f_up, _ = modal_analysis(Q, up)
        f_down, _ = modal_analysis(Q, down)
        sensitivity = -(np.log(f_up ** 2) - np.log(f_down ** 2)) / (2 * h)
        assert shares[body] == pytest.approx(sensitivity, rel=1e-6)


def test_T24_kinetic_energy_share_absent_body():
    """ A body with zero mass and inertia carries no kinetic energy """
    p = set_A()                                   # m_B = m_C = 0 in set A
    _, phi = modal_analysis(Q, p)
    shares = kinetic_energy_share(Q, phi, p)
    assert shares["elbow"] == pytest.approx([0.0, 0.0], abs=1e-15)
    assert shares["wrist"] == pytest.approx([0.0, 0.0], abs=1e-15)


# ---------------------------------------------------------------------------
# one_joint_frequency, dunkerley_bound
# ---------------------------------------------------------------------------

def test_T25_one_joint_frequency():
    """ f = sqrt(k / J) / 2 pi, scalars and arrays; equals f1 of an arm whose elbow cannot
    deform (k2 huge), no gravity, J = M11 """
    assert one_joint_frequency(4 * np.pi ** 2, 1.0) == pytest.approx(1.0)
    assert one_joint_frequency([1e4, 4e4], 2.0) == pytest.approx(
        [np.sqrt(1e4 / 2) / (2 * np.pi), np.sqrt(4e4 / 2) / (2 * np.pi)])
    p = set_A(g=0.0, k2=1e12)
    q = np.radians([0.0, 60.0])
    f, _ = modal_analysis(q, p)
    M0, _ = linearized_matrices(q, p)
    assert f[0] == pytest.approx(one_joint_frequency(p.k1, M0[0, 0]), rel=1e-6)


def test_T26_dunkerley_bound_values():
    """ 1 / sqrt(2) when both one-joint frequencies are equal, symmetric in ratio <-> 1 / ratio,
    -> 1 when one joint is much softer, and equal to Dunkerley's 1 / sqrt(1/f_sh^2 + 1/f_el^2)
    divided by min(f_sh, f_el) """
    assert dunkerley_bound(1.0) == pytest.approx(1 / np.sqrt(2))
    r = np.array([0.1, 0.5, 2.0, 7.0])
    assert dunkerley_bound(r) == pytest.approx(dunkerley_bound(1 / r))
    assert dunkerley_bound(1e-4) == pytest.approx(1.0, abs=1e-8)
    f_sh, f_el = 5.0, 5.0 * r
    dunkerley = 1 / np.sqrt(1 / f_sh ** 2 + 1 / f_el ** 2)
    assert dunkerley / np.minimum(f_sh, f_el) == pytest.approx(dunkerley_bound(f_el / f_sh))

