"""Calls to n1 with a cache keyed on (ArmParams, pose, settings). No formula here.
ArmParams is frozen, hence hashable; poses are passed as tuples."""
from functools import lru_cache

import numpy as np

from n1.modal import modal_analysis
from n1.metrics import modal_damping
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
