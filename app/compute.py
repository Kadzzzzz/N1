"""Calls to n1 with a cache keyed on (ArmParams, pose, settings). No formula here.
ArmParams is frozen, hence hashable; poses are passed as tuples."""
from functools import lru_cache

import numpy as np
import pandas as pd

from n1.modal import modal_analysis, tcp_mode_shape, strain_energy_share
from n1.metrics import (modal_damping, static_compliance, compliance_ellipse,
                        hammer_response_linear, modal_coordinates, tornado, sensitivities,
                        frf_tcp, frf_max_singular_value, operating_deflection)
from n1.dynamics import tcp_position
from n1.simulate import free_vibration, hammer_velocity, vibration_energy
from n1.spectrum import response_frequencies
from n1.motion import point_to_point, residual_vs_duration
from n1.statics import motor_angles_for_equilibrium_pose
from n1.metrics import mode_table as _mode_table
from n1.statics import gravity_to_stiffness_ratios
from n1.sweeps import evaluate, sweep, scale_link_mass


def key(q):
    return tuple(float(x) for x in q)


@lru_cache(maxsize=1024)
def modes(p, q):
    """(f [Hz], Phi); raises RuntimeError if the arm buckles."""
    return modal_analysis(np.array(q), p)


@lru_cache(maxsize=1024)
def row(p, q):
    """sweeps.evaluate at one point (dict, NaN modal outputs if unstable)."""
    return evaluate(p, np.array(q))


@lru_cache(maxsize=1024)
def zetas(p, q, model, zeta):
    """Modal damping ratios for the damping model of the interface ('manual' = joint dampers)."""
    f, phi = modes(p, q)
    if model == "modal":
        return modal_damping(f, phi, p, "modal", zeta)
    return modal_damping(f, phi, p, "joint")


@lru_cache(maxsize=256)
def _table(p, q, model, zeta):
    if model == "modal":
        return _mode_table(np.array(q), p, "modal", zeta)
    return _mode_table(np.array(q), p, "joint")


def mode_table(p, q, model, zeta):
    return _table(p, q, model, zeta).copy()


def status(p, q, model, zeta):
    """Values of the status bar: f, zeta, shoulder energy share of mode 1, TCP sag, stability."""
    r = row(p, q)
    out = {"stable": bool(r["stable"]), "f1": r["f1"], "f2": r["f2"],
           "e_shoulder_1": r.get("e11", np.nan), "tcp_sag": r["tcp_sag"],
           "zeta1": np.nan, "zeta2": np.nan}
    if out["stable"]:
        out["zeta1"], out["zeta2"] = zetas(p, q, model, zeta)
    return out


def derived(p):
    """Read-only quantities under the editor."""
    a1, a2, a3 = p.inertia_coeffs
    A, B = p.gravity_coeffs
    rA, rB = gravity_to_stiffness_ratios(p)
    return {"a1 [kg·m²]": a1, "a2 [kg·m²]": a2, "a3 [kg·m²]": a3, "A [kg·m]": A, "B [kg·m]": B,
            "moving mass [kg]": p.total_moving_mass, "g·A/k1 [-]": rA, "g·B/k2 [-]": rB}


# ----------------------------------------------------------------------------- arm & modes

@lru_cache(maxsize=256)
def static_view(p, q):
    """Commanded rigid pose theta, compliance ellipse (C_max, C_min [m/N], angle [rad]),
    TCP mode shapes U (2, 2)."""
    qa = np.array(q)
    theta = motor_angles_for_equilibrium_pose(qa, p)
    try:
        f, phi = modes(p, q)
    except RuntimeError:
        return {"theta": theta, "ellipse": None, "U": None}
    return {"theta": theta, "ellipse": compliance_ellipse(static_compliance(qa, p)),
            "U": tcp_mode_shape(qa, phi, p)}


@lru_cache(maxsize=256)
def hammer(p, q, impulse, zetas, t_end, n):
    """Linear hammer response on np.linspace(0, t_end, n): t, alpha (2, n), per-mode (2, 2, n)."""
    t = np.linspace(0.0, t_end, n)
    alpha, per_mode = hammer_response_linear(np.array(q), p, np.array(impulse), t, np.array(zetas))
    return t, alpha, per_mode


@lru_cache(maxsize=256)
def true_amplitudes(p, q, impulse, zetas):
    """Peak modal coordinate |eta_r| of each mode in the response to the hammer blow
    (window: one period of mode 1, which contains the first peak of every mode)."""
    f, _ = modes(p, q)
    t, _, per_mode = hammer(p, q, impulse, zetas, 1.0 / f[0], 2001)
    return np.array([np.abs(modal_coordinates(per_mode[r], np.array(q), p)[r]).max()
                     for r in range(len(f))])


@lru_cache(maxsize=32)
def nonlinear_hammer(p, q, impulse, t_end, fs=1000.0):
    """Exact non-linear free vibration after the same blow: t, TCP displacement (2, N) [m]."""
    qa = np.array(q)
    t, qq, _, _ = free_vibration(qa, p, qd0=hammer_velocity(qa, p, np.array(impulse)),
                                 t_end=t_end, fs=fs)
    tcp0 = tcp_position(qa, p)
    u = np.array([tcp_position(qq[:, i], p) - tcp0 for i in range(len(t))]).T
    return t, u


# ----------------------------------------------------------------------------- sweeps (tabs Configuration, Stiffness & mass)

Q2_STEP_DEG = 5.0                          # as F01
FJ_Q2_STEP_DEG = 10.0                      # as F04
MAP_Q1_DEG = np.arange(-60.0, 90.1, 3.0)   # as F09
MAP_Q2_DEG = np.arange(5.0, 150.1, 3.0)
K_RATIOS = np.logspace(-1, 1, 41)          # as F05
K_MAP_EXP = (3.0, 6.0)                     # k slider range, prompt par. 5.2
LINK_MASS_FACTORS = np.linspace(0.15, 1.0, 35)   # as F10


def frequencies_or_nan(p, q):
    try:
        return modes(p, key(q))[0]
    except RuntimeError:
        return np.full(2, np.nan)


def q2_poses(q1, step=Q2_STEP_DEG):
    return [np.array([q1, np.radians(b)]) for b in np.arange(-150.0, 150.0 + 1e-9, step)]


@lru_cache(maxsize=64)
def q2_sweep(p, q1, step=Q2_STEP_DEG):
    """sweeps.sweep over q2 in [-150, 150] deg at fixed q1 [rad] (sweeps.py format)."""
    return sweep(p, q2_poses(q1, step))


def payload_family(p):
    """Payload values of the families and of the f-J graph: 5 values in [0, max(m_P, 1)] (F04)."""
    return np.linspace(0.0, max(p.m_P, 1.0), 5)


@lru_cache(maxsize=16)
def fj_sweep(p, q1):
    """f-J graph data (F04): q2 sweep x payloads, sweeps.py format."""
    return sweep(p, q2_poses(q1, FJ_Q2_STEP_DEG), m_P=list(payload_family(p)))


@lru_cache(maxsize=8)
def workspace_map(p):
    """f1, f2 over the TCP plane, both elbow branches (F09 grid). Returns a long DataFrame
    (branch, q1_deg, q2_deg, x, y, f1, f2; NaN if unstable) and, per branch, 2-D arrays
    X, Y, F1, F2 of shape (n_q1, n_q2) for contouring."""
    rows, grids = [], {}
    for sign, branch in ((1, "q2 > 0"), (-1, "q2 < 0")):
        shape = (len(MAP_Q1_DEG), len(MAP_Q2_DEG))
        X, Y, F1, F2 = (np.empty(shape) for _ in range(4))
        for i, a in enumerate(MAP_Q1_DEG):
            for j, b in enumerate(MAP_Q2_DEG):
                q = np.radians([a, sign * b])
                X[i, j], Y[i, j] = tcp_position(q, p)
                F1[i, j], F2[i, j] = frequencies_or_nan(p, q)
                rows.append({"branch": branch, "q1_deg": a, "q2_deg": sign * b, "x [m]": X[i, j],
                             "y [m]": Y[i, j], "f1 [Hz]": F1[i, j], "f2 [Hz]": F2[i, j]})
        grids[branch] = (X, Y, F1, F2)
    return pd.DataFrame(rows), grids


@lru_cache(maxsize=32)
def stiffness_scale_curve(p, q):
    """f1, f2 with both stiffnesses x lambda (F05 a)."""
    rows = [dict(zip(("f1 [Hz]", "f2 [Hz]"), frequencies_or_nan(p.with_(k1=l * p.k1, k2=l * p.k2), q)),
                 **{"k_factor [-]": l}) for l in K_RATIOS]
    return pd.DataFrame(rows)[["k_factor [-]", "f1 [Hz]", "f2 [Hz]"]]


@lru_cache(maxsize=32)
def k2_curve(p, q):
    """f1, f2 and the shoulder energy share of each mode with k2 alone varied (F05 b)."""
    rows = []
    for k2 in p.k2 * K_RATIOS:
        pk = p.with_(k2=k2)
        try:
            f, phi = modes(pk, q)
            e = strain_energy_share(phi, pk)
        except RuntimeError:
            f, e = np.full(2, np.nan), np.full((2, 2), np.nan)
        rows.append({"k2 [N m/rad]": k2, "f1 [Hz]": f[0], "f2 [Hz]": f[1],
                     "e11 [-]": e[0, 0], "e12 [-]": e[0, 1]})
    return pd.DataFrame(rows)


@lru_cache(maxsize=8)
def stiffness_map(p, q, n=40):
    """f1 over (k1, k2) on a log grid n x n over K_MAP_EXP (F06). Returns k (n,), F1 (n_k2, n_k1)
    and the long DataFrame."""
    k = np.logspace(*K_MAP_EXP, n)
    F = np.array([[frequencies_or_nan(p.with_(k1=a, k2=b), q)[0] for a in k] for b in k])
    K1, K2 = np.meshgrid(k, k)
    return k, F, pd.DataFrame({"k1 [N m/rad]": K1.ravel(), "k2 [N m/rad]": K2.ravel(),
                               "f1 [Hz]": F.ravel()})


@lru_cache(maxsize=32)
def payload_curve(p, q):
    """f1, f2 vs payload m_P in [0, 2 max(m_P, 1)]."""
    rows = [dict(zip(("f1 [Hz]", "f2 [Hz]"), frequencies_or_nan(p.with_(m_P=m), q)), **{"m_P [kg]": m})
            for m in np.linspace(0.0, 2 * max(p.m_P, 1.0), 41)]
    return pd.DataFrame(rows)[["m_P [kg]", "f1 [Hz]", "f2 [Hz]"]]


@lru_cache(maxsize=32)
def link_mass_curve(p_unscaled, q):
    """f1, f2 vs link mass factor (scale_link_mass of the unscaled parameters, F10)."""
    rows = [dict(zip(("f1 [Hz]", "f2 [Hz]"), frequencies_or_nan(scale_link_mass(p_unscaled, l), q)),
                 **{"link_mass_factor [-]": l}) for l in LINK_MASS_FACTORS]
    return pd.DataFrame(rows)[["link_mass_factor [-]", "f1 [Hz]", "f2 [Hz]"]]


@lru_cache(maxsize=32)
def tornado_table(p, q, names, spread, mode):
    return tornado(p, np.array(q), list(names), spread=spread, mode=mode)


@lru_cache(maxsize=32)
def sensitivity_table(p, q, names):
    s = sensitivities(p, np.array(q), list(names))
    return pd.DataFrame({"parameter": list(s), "S_f1 [-]": [v[0] for v in s.values()],
                         "S_f2 [-]": [v[1] for v in s.values()]})


# ----------------------------------------------------------------------------- TCP response

ELLIPSE_POSES_DEG = ((0, 0), (30, 60), (60, 100), (0, 90), (-20, 140), (45, 30))   # as F08
FRF_MAP_Q2_STEP_DEG = 2.5


@lru_cache(maxsize=64)
def frf(p, q, f_min, f_max, n, zetas):
    """TCP receptance on np.linspace(f_min, f_max, n): freqs [Hz], H (n, 2, 2) [m/N],
    largest singular value (n,) [m/N]."""
    freqs = np.linspace(f_min, f_max, n)
    H = frf_tcp(np.array(q), p, freqs, np.array(zetas))
    return freqs, H, frf_max_singular_value(H)


@lru_cache(maxsize=8)
def frf_map(p, q1, f_min, f_max, n, model, zeta):
    """|H|max(f, q2) [m/N] for q2 in [-150, 150] deg at fixed q1 (damping of each pose from the
    interface damping model). Returns q2_deg (n_q,), freqs (n,), M (n_q, n) with NaN rows
    for unstable poses."""
    q2s = np.arange(-150.0, 150.0 + 1e-9, FRF_MAP_Q2_STEP_DEG)
    freqs = np.linspace(f_min, f_max, n)
    M = np.full((len(q2s), n), np.nan)
    for i, b in enumerate(q2s):
        q = key((q1, np.radians(b)))
        try:
            z = tuple(float(x) for x in zetas(p, q, model, zeta))
        except RuntimeError:
            continue
        M[i] = frf(p, q, f_min, f_max, n, z)[2]
    return q2s, freqs, M


@lru_cache(maxsize=32)
def compliance_ellipses(p, poses):
    """Static compliance ellipse at the TCP for each pose (tuple of (q1, q2) [rad]): rows with
    pose, TCP position, C_max, C_min [m/N], angle [rad] (NaN if unstable)."""
    rows = []
    for q in poses:
        qa = np.array(q)
        x, y = tcp_position(qa, p)
        try:
            cmax, cmin, ang = compliance_ellipse(static_compliance(qa, p))
            modes(p, key(q))                                  # raises if unstable
        except RuntimeError:
            cmax = cmin = ang = np.nan
        rows.append({"q1_deg": np.degrees(q[0]), "q2_deg": np.degrees(q[1]), "x [m]": x, "y [m]": y,
                     "C_max [m/N]": cmax, "C_min [m/N]": cmin, "angle [rad]": ang})
    return pd.DataFrame(rows)


def ods(p, q, freq, force, zetas):
    """Operating deflection shape alpha (2,) complex [rad] (metrics.operating_deflection)."""
    return operating_deflection(np.array(q), p, freq, np.array(force), np.array(zetas))


# ----------------------------------------------------------------------------- motion

@lru_cache(maxsize=8)
def motion(p, qA, qB, T, t_after, kind, band):
    """motion.point_to_point (full non-linear model, fs = 1 kHz)."""
    return point_to_point(p, np.array(qA), np.array(qB), T, t_after=t_after, kind=kind, band=band)


@lru_cache(maxsize=64)
def residual_row(p, qA, qB, T, t_after, kind, band):
    """One row of motion.residual_vs_duration (one duration)."""
    return residual_vs_duration(p, np.array(qA), np.array(qB), [T], t_after=t_after, kind=kind,
                                band=band)


# ----------------------------------------------------------------------------- verification

def undamped(p):
    return p.with_(d1=0.0, d2=0.0)


@lru_cache(maxsize=32)
def fft_frequencies(p, q, impulse, t_end):
    """Path A: free vibration of the undamped non-linear model after a blow, FFT frequencies."""
    qa, p0 = np.array(q), undamped(p)
    t, qq, _, _ = free_vibration(qa, p0, qd0=hammer_velocity(qa, p0, np.array(impulse)), t_end=t_end)
    return response_frequencies(t, qq)


@lru_cache(maxsize=4)
def energy_check(p, q, impulse, t_end):
    """Vibration energy H(t) - V(q_eq) of the undamped non-linear model after a blow [J]."""
    qa, p0 = np.array(q), undamped(p)
    t, qq, qd, theta = free_vibration(qa, p0, qd0=hammer_velocity(qa, p0, np.array(impulse)),
                                      t_end=t_end)
    return t, vibration_energy(qq, qd, theta, qa, p0)
