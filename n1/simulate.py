"""Time integration of the full non-linear N1 model (path A: check of path B and transients):
    x = [q, q'],  x' = rhs(t, x) from model.py, integrated with DOP853
1. Time integration: free vibration, hammer blow (cross-check of modal.py, path B).
2. Frequency extraction from time signals (FFT).
3. Point-to-point motion and residual vibration.
4. Validity of the linearised model: frequencies measured on the non-linear model at large
   amplitude or while the arm moves, to compare with modal.py.
Beside the chain params -> model -> modal -> sweeps -> plots: the other way of solving the
same problem (uses params, model and modal; no other module uses it). Used by verification.py,
the tests and for motions. No small-vibration assumption here; motors are still imposed
(open loop).
Conventions: see model.py.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

from n1.params import ArmParams
from n1.model import (rhs, constant_motors, total_energy, potential_energy, mass_matrix,
                      tcp_jacobian, tcp_position, gravity_vector, gravity_stiffness,
                      motor_angles_for_equilibrium_pose)
from n1.modal import modal_analysis


# =============================================================================
# 1. Time integration
# =============================================================================

def simulate(x0, p: ArmParams, motors, t_end, fs=1000.0, rtol=1e-10, atol=1e-12):
    """Generic integrator (DOP853) of x' = model.rhs(t, x) from t = 0 to t_end.

    Parameters
    ----------
    x0 : array_like, shape (4,)
        Initial state [q1, q2, q1', q2'] [rad, rad/s].
    p : ArmParams
    motors : callable
        motors(t) -> (theta (2,) [rad], theta' (2,) [rad/s]).
    t_end : float
        Duration [s]; the last sample is the last multiple of 1 / fs below t_end.
    fs : float
        Output sampling frequency [Hz] (the solver chooses its own internal steps).
    rtol, atol : float
        Solver tolerances; tight by default so that the integration error stays far below the
        path A / path B differences being measured.

    Returns
    -------
    t : ndarray (N,) [s];  q : ndarray (2, N) [rad];  qd : ndarray (2, N) [rad/s]
    """
    t = np.arange(0.0, t_end, 1.0 / fs)
    x0 = np.asarray(x0, dtype=float)
    sol = solve_ivp(rhs, (0.0, t[-1]), x0, method="DOP853", t_eval=t,
                    rtol=rtol, atol=atol, args=(p, motors))
    if not sol.success:
        raise RuntimeError(f"simulate: solver failed ({sol.message})")
    q, qd = sol.y[:2], sol.y[2:]
    return t, q, qd


def free_vibration(q_eq, p: ArmParams, alpha0=None, qd0=None, t_end=20.0, fs=1000.0):
    """Free vibration about the equilibrium q_eq, motors locked at theta_eq.

    Parameters
    ----------
    q_eq : array_like, shape (2,)
        Equilibrium link angles [rad]; theta_eq = model.motor_angles_for_equilibrium_pose.
    p : ArmParams
    alpha0 : array_like, shape (2,), optional
        Initial deflection [rad]: q(0) = q_eq + alpha0 (default 0).
    qd0 : array_like, shape (2,), optional
        Initial velocity q'(0) [rad/s] (default 0).
    t_end, fs : float
        Duration [s] and sampling frequency [Hz].

    Returns
    -------
    t (N,) [s], q (2, N) [rad], qd (2, N) [rad/s], theta_eq (2,) [rad]
    """
    q_eq = np.asarray(q_eq, dtype=float)
    theta_eq = motor_angles_for_equilibrium_pose(q_eq, p)
    motors = constant_motors(theta_eq)
    if alpha0 is None:
        alpha0 = np.zeros(2)
    else:
        alpha0 = np.asarray(alpha0, dtype=float)
    if qd0 is None:
        qd0 = np.zeros(2)
    else:
        qd0 = np.asarray(qd0, dtype=float)
    x0 = np.concatenate([q_eq + alpha0, qd0])
    t, q, qd = simulate(x0, p, motors, t_end=t_end, fs=fs)
    return t, q, qd, theta_eq


def hammer_velocity(q_eq, p: ArmParams, impulse):
    """Joint velocity qd0 (2,) [rad/s] right after an impulse I (2,) [N s] at the TCP of the arm
    at rest at q_eq (2,) [rad]: qd0 = M0^-1 J^T I (impulse-momentum, positions unchanged)."""
    q_eq = np.asarray(q_eq, dtype=float)
    M0 = mass_matrix(q_eq, p)
    J = tcp_jacobian(q_eq, p)
    return np.linalg.solve(M0, J.T @ np.asarray(impulse, dtype=float))


def vibration_energy(q, qd, theta, q_eq, p: ArmParams):
    """Mechanical energy above the equilibrium level, H(t) - V(q_eq) [J], shape (N,).

    q, qd : (2, N) [rad, rad/s]; theta (2,) [rad]: fixed motor angles; q_eq (2,) [rad].
    """
    V_eq = potential_energy(q_eq, theta, p)
    H = np.array([total_energy(q[:, i], qd[:, i], theta, p)
                  for i in range(q.shape[1])])
    return H - V_eq


# =============================================================================
# 2. Frequency extraction (FFT)
# =============================================================================
# Method: remove the mean -> Hann window (limits leakage, Harris 1978) -> zero-padding
# (finer grid, NOT better resolution 1/T) -> peak detection in dB -> parabolic
# interpolation in dB (Smith, Spectral Audio Signal Processing).
# Accuracy on synthetic signals (T = 20 s, fs = 1 kHz): ~1e-6 Hz on f.
# Two peaks closer than ~3/T merge. Damped signal: peak at f_d = f_n sqrt(1 - zeta^2).

def amplitude_spectrum(x, fs, pad=8):
    """One-sided amplitude spectrum of a real signal (mean removed, Hann window, zero-padding).

    Parameters
    ----------
    x : array_like, shape (N,)
        Signal, uniformly sampled.
    fs : float
        Sampling frequency [Hz].
    pad : int
        Zero-padding factor: the FFT has pad * N points.

    Returns
    -------
    freqs : ndarray (pad * N // 2 + 1,) [Hz]
    amp : ndarray, same shape, same unit as x; a pure sine of amplitude A gives a peak ~A.
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    N = len(x)
    w = np.hanning(N)
    X = np.fft.rfft(x * w, n=pad * N)
    freqs = np.fft.rfftfreq(pad * N, d=1.0 / fs)
    amp = 2.0 * np.abs(X) / w.sum()               # 2: one-sided spectrum; sum(w): window gain
    return freqs, amp


def refine_peak(freqs, amp, k):
    """Parabolic interpolation in dB through the 3 points around the discrete maximum k
    (index into freqs, amp; needs 0 < k < len - 1). Returns f_peak [Hz] and A_peak (linear)."""
    a, b, c = 20 * np.log10(amp[k - 1:k + 2])
    offset = 0.5 * (a - c) / (a - 2 * b + c)      # vertex offset in bins, in [-1/2, 1/2]
    f_peak = freqs[k] + offset * (freqs[1] - freqs[0])
    A_peak = 10 ** ((b - 0.25 * (a - c) * offset) / 20)
    return f_peak, A_peak


def peak_frequencies(freqs, amp, n_peaks=2, fmin=0.5, prominence_db=20.0):
    """The n_peaks highest peaks of a spectrum above fmin [Hz], refined by parabolic interpolation.

    freqs, amp: output of amplitude_spectrum. prominence_db [dB] rejects the side lobes of the
    window (Hann: -31 dB); lower it (e.g. 3 dB) to separate two close peaks.
    Returns f [Hz] (ascending) and A (same unit as amp); fewer than n_peaks if not found.
    """
    db = 20 * np.log10(amp + 1e-300)               # 1e-300: avoids log10(0) at exact zeros
    idx, _ = find_peaks(db, prominence=prominence_db)
    idx = idx[freqs[idx] >= fmin]
    idx = np.sort(idx[np.argsort(amp[idx])[::-1][:n_peaks]])
    refined = [refine_peak(freqs, amp, k) for k in idx]
    f = np.array([r[0] for r in refined])
    A = np.array([r[1] for r in refined])
    return f, A


def response_frequencies(t, q, n_modes=2, pad=8):
    """Natural frequencies [Hz] (ascending, up to n_modes) from a free response.

    t : (N,) uniform times [s]; q : (2, N) joint signals [rad] (or any vibration alpha).
    The spectra of q1 and q2 are each normalised by their maximum and summed, so that a mode
    with a node on one joint is still detected (Abdelraheim et al. 2026, p. 5).
    """
    fs = 1.0 / (t[1] - t[0])
    freqs, a1 = amplitude_spectrum(q[0], fs, pad)
    _, a2 = amplitude_spectrum(q[1], fs, pad)
    f, _ = peak_frequencies(freqs, a1 / a1.max() + a2 / a2.max(), n_peaks=n_modes)
    return f


# =============================================================================
# 3. Point-to-point motion
# =============================================================================
# Link-side reference q_d(t) = qA + s(t/T) (qB - qA), septic profile s (Hubert et al. 2025a
# use a 7th-order polynomial). Motor command with quasi-static gravity compensation
# theta_d = q_d + K^-1 G(q_d) (De Luca & Book eq. 13.19): the springs are deformed by
# inertia only, so the TCP deviation from the rigid arm at q_d(t) measures the flexibility.

def septic(tau):
    """Rest-to-rest profile s(tau) = 35 tau^4 - 84 tau^5 + 70 tau^6 - 20 tau^7 and its
    derivatives s', s'' w.r.t. tau. s(0) = 0, s(1) = 1; s', s'', s''' = 0 at both ends.
    tau = t / T [-], scalar or array (same shape returned).
    tau is clipped to [0, 1]: before the start and after the end, the arm is at rest."""
    tau = np.clip(tau, 0.0, 1.0)
    s = 35 * tau**4 - 84 * tau**5 + 70 * tau**6 - 20 * tau**7
    ds = 140 * tau**3 - 420 * tau**4 + 420 * tau**5 - 140 * tau**6      # = 140 tau^3 (1 - tau)^3
    dds = 420 * tau**2 - 1680 * tau**3 + 2100 * tau**4 - 840 * tau**5
    return s, ds, dds


def joint_profile(qA, qB, T):
    """Link-side reference from qA to qB (2,) [rad] in T [s], at rest afterwards.

    Returns a callable t [s] -> (q_d, q_d', q_d''), each (2,) [rad, rad/s, rad/s^2], with
    q_d = qA + s(t/T) (qB - qA) (septic s); chain rule: d/dt = (1/T) d/dtau.
    """
    qA, qB = np.asarray(qA, dtype=float), np.asarray(qB, dtype=float)
    dq = qB - qA

    def reference(t):
        s, ds, dds = septic(t / T)
        return qA + s * dq, ds / T * dq, dds / T**2 * dq

    return reference


def motor_command(reference, p: ArmParams):
    """Motor trajectory theta_d = q_d + K^-1 G(q_d) (De Luca & Book eq. 13.19) and its
    derivative theta_d' = q_d' + K^-1 dG/dq(q_d) q_d', as motors(t) -> (theta, theta')
    [rad, rad/s] expected by model.rhs. reference: callable from joint_profile."""
    def motors(t):
        q, qd, _ = reference(t)
        theta = q + np.linalg.solve(p.K, gravity_vector(q, p))
        thetad = qd + np.linalg.solve(p.K, gravity_stiffness(q, p) @ qd)
        return theta, thetad
    return motors


def settling_time(t, deviation_norm, T, band):
    """Time [s] after T from which |deviation| stays below band (ISO 9283-like definition:
    band = e.g. the announced repeatability). 0 if it never leaves the band after T,
    NaN if it is still outside at the last sample.
    t (N,) [s], deviation_norm (N,) [m], T: end of the motion [s], band [m]."""
    outside = np.nonzero((t >= T) & (deviation_norm > band))[0]
    if outside.size == 0:
        return 0.0
    last = outside[-1]
    if last == len(t) - 1:
        return np.nan
    return t[last + 1] - T


def point_to_point(p: ArmParams, qA, qB, T, t_after=2.0, fs=1000.0, band=5e-4,
                   rtol=1e-8, atol=1e-11):
    """Rest-to-rest motion qA -> qB (2,) [rad] in T [s], then t_after [s] with motors fixed
    at theta_d(T).
    Starts at the static equilibrium of qA (theta_d(0) = qA + K^-1 G(qA), q'(0) = 0).
    Damping = joint dampers of p (e.g. from modal.with_joint_damping); fs [Hz], rtol, atol as
    in simulate.
    Returns a dict: t (N,) [s], q, qd, q_ref (2, N) [rad, rad/s, rad],
    deviation = TCP(q) - TCP(q_d) (2, N) [m], residual = max |deviation| for t >= T [m],
    settling_time [s] (band in m, default 0.5 mm)."""
    reference = joint_profile(qA, qB, T)
    motors = motor_command(reference, p)
    x0 = np.concatenate([np.asarray(qA, dtype=float), np.zeros(2)])
    t, q, qd = simulate(x0, p, motors, T + t_after, fs=fs, rtol=rtol, atol=atol)
    q_ref = np.array([reference(ti)[0] for ti in t]).T
    deviation = np.array([tcp_position(q[:, i], p) - tcp_position(q_ref[:, i], p)
                          for i in range(len(t))]).T
    norm = np.linalg.norm(deviation, axis=0)
    return {"t": t, "q": q, "qd": qd, "q_ref": q_ref, "deviation": deviation,
            "residual": float(norm[t >= T].max()),
            "settling_time": settling_time(t, norm, T, band)}


# =============================================================================
# 4. Validity of the linearised model (path A vs path B)
# =============================================================================
# modal.py linearises in the vibration alpha = q - q_eq (not in q: the pose can be any angle)
# and freezes the configuration. Two assumptions, one test each:
#   small vibration  -> nonlinear_frequencies with a growing initial amplitude
#   arm at rest      -> rotating_frequencies with a growing shoulder speed

def nonlinear_frequencies(q_eq, p: ArmParams, alpha0=None, qd0=None, t_end=5.0, n_modes=2):
    """Path A: natural frequencies [Hz] measured on the full non-linear model, from a free
    vibration started at q_eq + alpha0 [rad] with velocity qd0 [rad/s] (motors locked), then
    FFT over t_end [s]. Returns up to n_modes frequencies, ascending.
    Compare with modal_analysis(q_eq, p) (path B)."""
    t, q, _, _ = free_vibration(q_eq, p, alpha0=alpha0, qd0=qd0, t_end=t_end)
    return response_frequencies(t, q, n_modes=n_modes)


def rotating_frequencies(q2, p: ArmParams, omega, t_end=8.0, kick=0.02):
    """Frequencies [Hz] of the small vibrations of the arm while the shoulder motor turns at
    the constant speed omega [rad/s] and the elbow angle stays at q2 [rad] (path A).
    Needs g = 0: then the frozen-configuration frequencies (path B, modal_analysis at (0, q2))
    do not depend on q1, so any difference comes from the motion itself (Coriolis and
    centrifugal terms). Steady rotation q1 = omega t needs the elbow motor offset
    theta2 = q2 + a2 sin(q2) omega^2 / k2, which balances the centrifugal torque.
    kick: initial modal velocity [sqrt(kg m^2) rad/s] given to modes 1 and 2, to excite both:
    the extra joint velocity is kick * (phi_1 + phi_2) [rad/s]; since phi is mass-normalised,
    its amplitude depends on the inertia of the arm.
    Returns f [Hz] (ascending), measured over t_end [s]."""
    if p.g != 0.0:
        raise ValueError("rotating_frequencies: use g = 0 (gravity would also change f with q1)")
    _, a2, _ = p.inertia_coeffs
    theta2 = q2 + a2 * np.sin(q2) * omega ** 2 / p.k2

    def motors(t):
        return np.array([omega * t, theta2]), np.array([omega, 0.0])

    _, phi = modal_analysis(np.array([0.0, q2]), p)
    x0 = np.concatenate([[0.0, q2], [omega, 0.0] + kick * (phi[:, 0] + phi[:, 1])])
    t, q, _ = simulate(x0, p, motors, t_end)
    alpha = np.vstack([q[0] - omega * t, q[1] - q2])      # vibration about the steady rotation
    return response_frequencies(t, alpha)
