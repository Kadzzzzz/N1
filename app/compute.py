"""Calls to n1 with a cache keyed on (ArmParams, pose, settings). No formula here.
ArmParams is frozen, hence hashable; poses are passed as tuples."""
from functools import lru_cache

import numpy as np

from n1.modal import modal_analysis, tcp_mode_shape
from n1.metrics import (modal_damping, static_compliance, compliance_ellipse,
                        hammer_response_linear, modal_coordinates)
from n1.dynamics import tcp_position
from n1.simulate import free_vibration, hammer_velocity
from n1.statics import motor_angles_for_equilibrium_pose
from n1.metrics import mode_table as _mode_table
from n1.statics import gravity_to_stiffness_ratios
from n1.sweeps import evaluate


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
