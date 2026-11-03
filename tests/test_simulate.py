""" Unit tests for n1/simulate.py
Each test compares the non-linear time integration with a quantity known independently
(equilibrium, energy balance, modal solution of the linearised model, impulse-momentum,
synthetic signals with known frequencies)
"""

import numpy as np
import pytest

from n1.params import ArmParams
from n1.model import mass_matrix, tcp_jacobian, motor_angles_for_equilibrium_pose
from n1.modal import modal_analysis, linearized_matrices, with_joint_damping
from n1.simulate import (simulate, free_vibration, hammer_velocity, vibration_energy,
                         amplitude_spectrum, peak_frequencies, response_frequencies,
                         septic, joint_profile, motor_command, settling_time, point_to_point,
                         nonlinear_frequencies, rotating_frequencies)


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


Q_EQ = np.radians([0.0, 90.0])          # elbow at 90 deg: f = 4.602 / 11.606 Hz


# ---------------------------------------------------------------------------
# Time integration
# ---------------------------------------------------------------------------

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
    p = with_joint_damping(make_arm(), 0.02, Q_EQ)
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


# ---------------------------------------------------------------------------
# Frequency extraction (FFT): synthetic signals with known frequencies, then path A vs path B
# ---------------------------------------------------------------------------

FS = 1000.0
TS = np.arange(0.0, 20.0, 1.0 / FS)       # 20 s -> resolution 1/T = 0.05 Hz


def test_T10_single_sine_off_bin():
    """ A sine whose frequency is NOT on a bin: frequency and amplitude recovered """
    x = 0.3 * np.sin(2 * np.pi * 7.3456 * TS + 0.4)
    f, A = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=1)
    assert abs(f[0] - 7.3456) < 1e-5
    assert A[0] == pytest.approx(0.3, rel=1e-4)


def test_T11_zero_padding_helps():
    """ Zero-padding x8 makes the interpolated peak much more accurate than no padding """
    x = 0.3 * np.sin(2 * np.pi * 7.3456 * TS + 0.4)
    f1, _ = peak_frequencies(*amplitude_spectrum(x, FS, pad=1), n_peaks=1)
    f8, _ = peak_frequencies(*amplitude_spectrum(x, FS, pad=8), n_peaks=1)
    assert abs(f8[0] - 7.3456) < abs(f1[0] - 7.3456) / 10


def test_T12_two_modes_different_amplitudes():
    """ Two modes, the second 10x weaker (20 dB): both found, in ascending order """
    x = 1e-3 * np.cos(2 * np.pi * 4.60231 * TS) + 1e-4 * np.cos(2 * np.pi * 11.60567 * TS)
    f, A = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=2)
    assert f == pytest.approx([4.60231, 11.60567], abs=1e-5)
    assert A == pytest.approx([1e-3, 1e-4], rel=1e-4)


def test_T13_equilibrium_offset():
    """ Small vibration around a large offset (q_eq = 90 deg): the mean is removed """
    x = 1.5708 + 1e-4 * np.sin(2 * np.pi * 7.3456 * TS)
    f, A = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=1)
    assert abs(f[0] - 7.3456) < 1e-5
    assert A[0] == pytest.approx(1e-4, rel=1e-3)


def test_T14_damped_signal():
    """ zeta = 2 %: the peak is at the DAMPED frequency f_d = f_n sqrt(1 - zeta^2) """
    fn, zeta = 4.6, 0.02
    fd = fn * np.sqrt(1 - zeta ** 2)
    x = np.exp(-zeta * 2 * np.pi * fn * TS) * np.cos(2 * np.pi * fd * TS)
    f, _ = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=1)
    assert f[0] == pytest.approx(fd, rel=1e-5)


def test_T15_resolution_limit():
    """ Two equal peaks: separated if 6/T apart, NOT correctly if only 1/T apart
    (Hann main lobe = +-2 bins). Physical limit, set by the duration T """
    for delta, resolved in ((0.3, True), (0.05, False)):
        x = np.cos(2 * np.pi * 10.0 * TS) + np.cos(2 * np.pi * (10.0 + delta) * TS)
        f, _ = peak_frequencies(*amplitude_spectrum(x, FS), n_peaks=2, prominence_db=3.0)
        error = np.max(np.abs(f - [10.0, 10.0 + delta])) if len(f) == 2 else np.inf
        if resolved:
            assert error < 1e-3
        else:
            assert error > 1e-2


def test_T16_cross_validation_path_A_path_B():
    """ Hammer blow on the non-linear model (path A) -> FFT frequencies equal the
    linearised modal frequencies (path B). Tolerance 1e-5: 10x the estimator error of T10-T14 """
    p = make_arm()
    q_eq = np.radians([0.0, 90.0])
    f_modal, _ = modal_analysis(q_eq, p)
    t, q, _, _ = free_vibration(q_eq, p, qd0=hammer_velocity(q_eq, p, [0.0, -1.0]), t_end=5.0)
    assert response_frequencies(t, q) == pytest.approx(f_modal, rel=1e-5)


# ---------------------------------------------------------------------------
# Point-to-point motion
# ---------------------------------------------------------------------------

QA = np.radians([0.0, 30.0])
QB = np.radians([0.0, 90.0])


def test_T17_septic_profile():
    """ s(0) = 0, s(1) = 1, zero velocity and acceleration at both ends (clipped outside [0, 1]);
    analytical derivatives = finite differences """
    assert septic(0.0) == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    assert septic(1.0) == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    assert septic(1.7) == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    h, tau = 1e-6, 0.37
    for k in range(2):
        fd = (septic(tau + h)[k] - septic(tau - h)[k]) / (2 * h)
        assert septic(tau)[k + 1] == pytest.approx(fd, rel=1e-6)


def test_T18_reference_and_motor_command():
    """ The reference reaches qB at T and stays there; at rest the motor command is the static
    one; theta_d' = d theta_d / dt (finite differences in the middle of the motion) """
    p = make_arm()
    reference = joint_profile(QA, QB, 0.5)
    q, qd, qdd = reference(0.7)
    assert q == pytest.approx(QB) and np.all(qd == 0) and np.all(qdd == 0)
    motors = motor_command(reference, p)
    assert motors(0.7)[0] == pytest.approx(motor_angles_for_equilibrium_pose(QB, p), rel=1e-12)
    h, t = 1e-6, 0.21
    fd = (motors(t + h)[0] - motors(t - h)[0]) / (2 * h)
    assert motors(t)[1] == pytest.approx(fd, rel=1e-5)


def test_T19_no_motion_no_deviation():
    """ qA = qB: the arm stays at rest, zero deviation """
    r = point_to_point(make_arm(), QB, QB, 0.3, t_after=0.3)
    assert np.max(np.abs(r["deviation"])) < 1e-9


def test_T20_residual_vibration():
    """ With joint damping: the deviation decays after the motion, and a slower motion leaves
    less residual vibration (set A, 16 kg, 30 -> 90 deg: about 1.3 mm in 1 s, 0.24 mm in 1.5 s) """
    p = with_joint_damping(make_arm(), 0.02, QB)
    fast = point_to_point(p, QA, QB, 1.0, t_after=3.0)
    slow = point_to_point(p, QA, QB, 1.5, t_after=3.0)
    norm = np.linalg.norm(fast["deviation"], axis=0)
    assert norm[-200:].max() < 0.2 * fast["residual"]
    assert slow["residual"] < fast["residual"]
    assert 0 < fast["settling_time"] < 3.0


def test_T21_settling_time_definition():
    """ Leaves the band for the last time at t = 1.3 s -> 0.3 s after T = 1 s;
    never settles -> NaN """
    t = np.linspace(0, 2, 201)
    dev = np.where(t < 1.3, 1.0, 0.0)
    assert settling_time(t, dev, 1.0, 0.5) == pytest.approx(0.3, abs=0.011)
    assert np.isnan(settling_time(t, np.ones_like(t), 1.0, 0.5))



# ---------------------------------------------------------------------------
# Validity of the linearised model
# ---------------------------------------------------------------------------

def test_T22_nonlinear_frequencies_small_amplitude():
    """ Small vibration (1 mrad on each mode): path A = path B to 1e-5 """
    p = make_arm()
    f, phi = modal_analysis(Q_EQ, p)
    fA = nonlinear_frequencies(Q_EQ, p, qd0=0.02 * (phi[:, 0] + phi[:, 1]))
    assert fA == pytest.approx(f, rel=1e-5)


def test_T23_nonlinear_frequencies_error_grows_with_amplitude():
    """ Larger vibration -> larger error (non-linear terms ~ amplitude^2), still small at 0.1 rad """
    p = make_arm()
    f, phi = modal_analysis(Q_EQ, p)
    errors = [abs(nonlinear_frequencies(Q_EQ, p, alpha0=a * phi[:, 0], n_modes=1)[0] / f[0] - 1)
              for a in (0.03, 0.3)]
    assert errors[1] > 10 * errors[0]
    assert errors[1] < 0.05


def test_T24_rotating_frequencies():
    """ g = 0: slow rotation -> frozen-configuration frequencies; the error grows like
    (omega / omega_1)^2 (x4 when the speed doubles, within 30 %) """
    p = make_arm(g=0.0)
    q2 = np.radians(90.0)
    f, _ = modal_analysis(np.array([0.0, q2]), p)
    w1 = 2 * np.pi * f[0]
    slow = rotating_frequencies(q2, p, 0.01 * w1)
    assert slow == pytest.approx(f, rel=1e-4)
    e1 = abs(rotating_frequencies(q2, p, 0.1 * w1)[0] / f[0] - 1)
    e2 = abs(rotating_frequencies(q2, p, 0.2 * w1)[0] / f[0] - 1)
    assert 4 / 1.3 < e2 / e1 < 4 * 1.3


def test_T25_rotating_frequencies_needs_no_gravity():
    with pytest.raises(ValueError):
        rotating_frequencies(np.radians(90.0), make_arm(), 1.0)
