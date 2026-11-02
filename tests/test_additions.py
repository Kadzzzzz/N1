""" Unit tests for the functions added for the interface (prompt_interface_N1.md par. 3):
kinematics.point_on_link / point_on_link_jacobian / arm_shape,
metrics.tcp_displacement / operating_deflection / frf_point,
spectrum.frf_from_impulse.
Each test compares with an independent quantity (existing function, limit case,
finite differences, closed-form solution)
"""

import numpy as np
import pytest

from n1.presets import set_A
from n1.dynamics import joint_positions, tcp_position, tcp_jacobian
from n1.kinematics import point_on_link, point_on_link_jacobian, arm_shape
from n1.modal import modal_analysis, tcp_mode_shape, linearized_matrices
from n1.metrics import (tcp_displacement, operating_deflection, frf_point, frf_tcp,
                        static_compliance, hammer_response_linear)
from n1.spectrum import frf_from_impulse


def deg(*angles):
    return np.radians(angles)


P = set_A()                                   # set A, 16 kg, gravity
POSES = [deg(0, 90), deg(30, -60), deg(-20, 140), deg(45, 0)]


# ----------------------------------------------------------------------------- point_on_link

@pytest.mark.parametrize("q", POSES)
def test_TA1_point_on_link_ends(q):
    """ Ends of the links = joints A, B, C of joint_positions """
    A, B, C = joint_positions(q, P)
    assert point_on_link(q, P, 1, 0.0) == pytest.approx(A, abs=1e-15)
    assert point_on_link(q, P, 1, P.l1) == pytest.approx(B, abs=1e-15)
    assert point_on_link(q, P, 2, 0.0) == pytest.approx(B, abs=1e-15)
    assert point_on_link(q, P, 2, P.l2) == pytest.approx(tcp_position(q, P), abs=1e-15)


def test_TA2_point_on_link_vectorised():
    """ Array s gives the same points as scalar calls, and they lie on the segment """
    q = deg(30, -60)
    s = np.linspace(0, P.l2, 7)
    pts = point_on_link(q, P, 2, s)
    assert pts.shape == (7, 2)
    for si, pt in zip(s, pts):
        assert pt == pytest.approx(point_on_link(q, P, 2, si), abs=1e-15)
    _, B, C = joint_positions(q, P)
    assert pts == pytest.approx(B + np.outer(s / P.l2, C - B), abs=1e-14)


@pytest.mark.parametrize("q", POSES)
@pytest.mark.parametrize("link, s", [(1, 0.2), (1, 0.4784), (2, 0.0), (2, 0.25), (2, 0.48)])
def test_TA3_jacobian_finite_differences(q, link, s):
    """ Jacobian = central finite differences of point_on_link """
    h = 1e-6
    J_fd = np.column_stack([(point_on_link(q + h * e, P, link, s)
                             - point_on_link(q - h * e, P, link, s)) / (2 * h)
                            for e in np.eye(2)])
    assert point_on_link_jacobian(q, P, link, s) == pytest.approx(J_fd, abs=1e-8)


@pytest.mark.parametrize("q", POSES)
def test_TA4_jacobian_tcp(q):
    """ link 2, s = l2: tcp_jacobian; array s: shape (n, 2, 2) """
    assert point_on_link_jacobian(q, P, 2, P.l2) == pytest.approx(tcp_jacobian(q, P), abs=1e-15)
    J = point_on_link_jacobian(q, P, 1, np.array([0.1, 0.3]))
    assert J.shape == (2, 2, 2)
    assert J[1] == pytest.approx(point_on_link_jacobian(q, P, 1, 0.3), abs=1e-15)


def test_TA5_invalid_link_or_s():
    """ Wrong link index or s outside [0, l] -> ValueError """
    q = deg(0, 90)
    with pytest.raises(ValueError):
        point_on_link(q, P, 3, 0.1)
    with pytest.raises(ValueError):
        point_on_link(q, P, 1, P.l1 + 0.01)
    with pytest.raises(ValueError):
        point_on_link_jacobian(q, P, 2, -0.01)


def test_TA6_arm_shape():
    """ arm_shape: joints at the link ends; displacement of a small alpha = exact geometry
    change to first order; TCP displacement = tcp_displacement """
    q = deg(30, -60)
    n = 11
    shape = arm_shape(q, P, n=n)
    assert shape["xy"].shape == (2 * n, 2)
    assert np.all(shape["disp"] == 0.0)
    assert shape["xy"][-1] == pytest.approx(tcp_position(q, P), abs=1e-15)
    alpha = 1e-6 * np.array([1.0, -2.0])
    moved = arm_shape(q + alpha, P, n=n)["xy"]
    disp = arm_shape(q, P, alpha, n=n)["disp"]
    assert disp == pytest.approx(moved - shape["xy"], abs=1e-12)
    assert disp[-1] == pytest.approx(tcp_displacement(alpha, q, P), abs=1e-18)


# ----------------------------------------------------------------------------- tcp_displacement

def test_TA7_tcp_displacement():
    """ J phi = tcp_mode_shape; per-mode contributions sum to the total """
    q = deg(0, 90)
    f, phi = modal_analysis(q, P)
    assert tcp_displacement(phi, q, P) == pytest.approx(tcp_mode_shape(q, phi, P), abs=1e-15)
    t = np.linspace(0, 1, 201)
    alpha, per_mode = hammer_response_linear(q, P, [0.0, -1.0], t, 0.02)
    u_modes = tcp_displacement(per_mode, q, P)
    assert u_modes.shape == (2, 2, len(t))
    assert u_modes.sum(axis=0) == pytest.approx(tcp_displacement(alpha, q, P), abs=1e-15)


# ----------------------------------------------------------------------------- operating_deflection

@pytest.mark.parametrize("q", POSES)
def test_TA8_operating_deflection_static_limit(q):
    """ freq -> 0: J alpha = static_compliance F (and alpha = K0^-1 J^T F, real) """
    F = np.array([3.0, -7.0])
    alpha = operating_deflection(q, P, 0.0, F, 0.02)
    _, K0 = linearized_matrices(q, P)
    assert alpha == pytest.approx(np.linalg.solve(K0, tcp_jacobian(q, P).T @ F), rel=1e-10)
    assert tcp_jacobian(q, P) @ alpha == pytest.approx(static_compliance(q, P) @ F, rel=1e-10)


@pytest.mark.parametrize("freq", [1.0, 4.6, 8.0, 11.6, 30.0])
def test_TA9_operating_deflection_vs_frf(freq):
    """ J alpha(w) = frf_tcp(w) F, with mode-dependent damping """
    q = deg(0, 90)
    F = np.array([1.0, 2.0])
    zetas = [0.01, 0.04]
    alpha = operating_deflection(q, P, freq, F, zetas)
    H = frf_tcp(q, P, [freq], zetas)[0]
    assert tcp_jacobian(q, P) @ alpha == pytest.approx(H @ F, rel=1e-10)


def test_TA10_operating_deflection_resonance():
    """ At w = w_r with light damping the shape is mode r, in quadrature with the force:
    alpha ~ phi_r (phi_r^T J^T F) / (2 i zeta w_r^2) """
    q = deg(0, 90)
    f, phi = modal_analysis(q, P)
    F = np.array([0.0, -1.0])
    zeta = 1e-4
    for r in range(2):
        alpha = operating_deflection(q, P, f[r], F, zeta)
        wr = 2 * np.pi * f[r]
        expected = phi[:, r] * (phi[:, r] @ tcp_jacobian(q, P).T @ F) / (2j * zeta * wr ** 2)
        assert alpha == pytest.approx(expected, rel=1e-3)


# ----------------------------------------------------------------------------- frf_point

def test_TA11_frf_point_tcp():
    """ link 2, s = l2: frf_point = frf_tcp """
    q = deg(30, -60)
    freqs = np.linspace(0, 50, 101)
    assert frf_point(q, P, freqs, 0.02, 2, P.l2) == pytest.approx(frf_tcp(q, P, freqs, 0.02),
                                                                  rel=1e-12)


@pytest.mark.parametrize("link, s", [(1, 0.2), (1, 0.4784), (2, 0.1)])
def test_TA12_frf_point_static(link, s):
    """ w = 0: H_s = J_s K0^-1 J^T (static response of the point to a TCP force) """
    q = deg(-20, 140)
    _, K0 = linearized_matrices(q, P)
    Js = point_on_link_jacobian(q, P, link, s)
    expected = Js @ np.linalg.solve(K0, tcp_jacobian(q, P).T)
    assert frf_point(q, P, [0.0], 0.02, link, s)[0] == pytest.approx(expected, rel=1e-10)


def test_TA13_frf_point_shoulder_is_zero():
    """ s = 0 on link 1 is the fixed shoulder A: no displacement """
    H = frf_point(deg(0, 90), P, np.linspace(0, 30, 31), 0.02, 1, 0.0)
    assert np.abs(H).max() == 0.0


# ----------------------------------------------------------------------------- frf_from_impulse

def test_TA14_frf_from_impulse_sdof():
    """ 1-DOF oscillator, x(t) = I e^{-zeta w t} sin(w_d t) / (m w_d):
    H = 1 / (m (w^2 - W^2 + 2 i zeta w W)) (closed form) """
    m, fn, zeta, I = 2.0, 5.0, 0.05, 0.7
    w = 2 * np.pi * fn
    wd = w * np.sqrt(1 - zeta ** 2)
    t = np.arange(0, 20, 1e-3)
    x = I * np.exp(-zeta * w * t) * np.sin(wd * t) / (m * wd)
    freqs, H = frf_from_impulse(t, x, I)
    W = 2 * np.pi * freqs
    exact = 1 / (m * (w ** 2 - W ** 2 + 2j * zeta * w * W))
    band = (freqs > 0.5) & (freqs < 50)
    assert np.abs(H[band] - exact[band]).max() < 1e-4 * np.abs(exact).max()


def test_TA15_frf_from_impulse_vs_modal_frf():
    """ Path B time response (hammer_response_linear) -> FFT = frf_tcp column, at the peaks """
    q = deg(0, 90)
    e = np.array([0.0, -1.0])
    zetas = [0.03, 0.03]
    t = np.arange(0, 20, 1e-3)
    alpha, _ = hammer_response_linear(q, P, 2.0 * e, t, zetas)
    freqs, H = frf_from_impulse(t, tcp_displacement(alpha, q, P), 2.0)
    assert H.shape == (2, len(freqs))
    f, _ = modal_analysis(q, P)
    probe = np.array([1.0, f[0], 8.0, f[1], 25.0])
    idx = np.searchsorted(freqs, probe)
    H_modal = frf_tcp(q, P, freqs[idx], zetas) @ e
    assert H[:, idx].T == pytest.approx(H_modal, abs=1e-4 * np.abs(H_modal).max())


# ----------------------------------------------------------------------------- gravity ratios

def test_TA16_gravity_to_stiffness_ratios():
    """ g A / k1 and g B / k2 = static gearbox deflections in the two reference poses """
    from n1.statics import gravity_to_stiffness_ratios, static_deflection
    rA, rB = gravity_to_stiffness_ratios(P)
    assert static_deflection(deg(0, 90), P) == pytest.approx([-rA, 0.0], abs=1e-15)
    assert static_deflection(deg(-90, 90), P)[1] == pytest.approx(-rB, rel=1e-12)
    assert gravity_to_stiffness_ratios(P.with_(g=0.0)) == (0.0, 0.0)


def test_TA17_arm_shape_time_history():
    """ alpha (2, N): disp (2n, 2, N), each column = arm_shape of that sample """
    q = deg(0, 90)
    alpha = np.array([[1e-3, -2e-3, 0.5e-3], [0.0, 1e-3, 2e-3]])
    disp = arm_shape(q, P, alpha, n=5)["disp"]
    assert disp.shape == (10, 2, 3)
    for k in range(3):
        assert disp[:, :, k] == pytest.approx(arm_shape(q, P, alpha[:, k], n=5)["disp"], abs=1e-18)


# ----------------------------------------------------------------------------- locked joints

@pytest.mark.parametrize("q", POSES)
def test_TA18_locked_joint_frequencies(q):
    """ Closed forms = limit of modal_analysis when k1 (resp. k2) -> infinity, with gravity """
    from n1.modal import locked_joint_frequencies
    f_sh, f_el = locked_joint_frequencies(q, P)
    assert modal_analysis(q, P.with_(k1=1e12))[0][0] == pytest.approx(f_sh, rel=1e-6)
    assert modal_analysis(q, P.with_(k2=1e12))[0][0] == pytest.approx(f_el, rel=1e-6)


def test_TA19_locked_joint_frequencies_no_gravity():
    """ g = 0: same as effective_inertias f_lock (sqrt(k_i / M_ii) / 2pi) """
    from n1.modal import locked_joint_frequencies
    from n1.metrics import effective_inertias
    p = P.with_(g=0.0)
    q = deg(20, 70)
    e = effective_inertias(q, p)
    assert locked_joint_frequencies(q, p) == pytest.approx((e["f_lock2"], e["f_lock1"]), rel=1e-12)
