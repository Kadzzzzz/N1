"""Thin JSON layer between the browser and the n1 package.

The web worker calls handle(request_json) with '{"fn": name, "args": {...}}' and gets a JSON
string back. Every function here only converts JSON <-> ArmParams / DataFrame and calls n1:
no physics in this file.

Loading is done in two stages so that the arm view is usable early in the browser:
  - this module imports only n1.params, n1.model, n1.modal (numpy + scipy.linalg/optimize);
  - load_figures() imports n1.sweeps (pandas, ~4 s in the browser), called once after start-up;
  - n1.simulate (scipy.integrate + scipy.signal, ~3 s) will be imported on the first path-A run.
"""
import json
import math
import re

import numpy as np

from n1.params import ArmParams, PRESETS, preset
from n1.model import joint_positions, static_deflection, mass_matrix
from n1.modal import (modal_analysis, tcp_mode_shape, strain_energy_share,
                      kinetic_energy_share, static_compliance, compliance_ellipse)


# =============================================================================
# Conversions
# =============================================================================

def _arm(params):
    """'A' / 'B' (preset name) or a dict of ArmParams fields -> ArmParams.
    Unknown keys are ignored, so that a saved arm file with extra keys still loads."""
    if isinstance(params, str):
        return preset(params)
    known = {k: v for k, v in params.items() if k in ArmParams.field_names()}
    return ArmParams(**known)


def _plain(value):
    """numpy scalar / array -> Python scalar / list; NaN and inf -> None (JSON has no NaN)."""
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _table(df, meta):
    """DataFrame -> {"columns": [...], "rows": [[...], ...], "meta": {...}}."""
    rows = [[_plain(v) for v in row] for row in df.itertuples(index=False, name=None)]
    return {"columns": list(df.columns), "rows": rows, "meta": _plain(meta)}


# =============================================================================
# Arm builder
# =============================================================================

# Field descriptions for the arm builder:
# (field, group, short label, help shown on hover, unit, typical min, typical max, log slider).
# Display information only (slider ranges); validation is done by ArmParams itself.
_FIELDS = [
    ("l1", "Geometry", "Link 1 length", "Shoulder A to elbow B", "m", 0.1, 1.5, False),
    ("l2", "Geometry", "Link 2 length", "Elbow B to TCP C", "m", 0.1, 1.5, False),
    ("lc1", "Geometry", "Link 1 centre of mass", "Distance from the shoulder A to the centre of "
     "mass of link 1", "m", 0.0, 1.5, False),
    ("lc2", "Geometry", "Link 2 centre of mass", "Distance from the elbow B to the centre of "
     "mass of link 2", "m", 0.0, 1.5, False),
    ("m1", "Links", "Link 1 mass", "Mass of link 1 (structure only)", "kg", 0.1, 30.0, False),
    ("Ic1", "Links", "Link 1 inertia", "Inertia of link 1 about its centre of mass", "kg m²",
     0.0, 2.0, False),
    ("m2", "Links", "Link 2 mass", "Mass of link 2 (structure only)", "kg", 0.1, 30.0, False),
    ("Ic2", "Links", "Link 2 inertia", "Inertia of link 2 about its centre of mass", "kg m²",
     0.0, 2.0, False),
    ("m_B", "Actuators", "Elbow actuator mass", "Motor + gearbox at the elbow B, carried by "
     "link 1", "kg", 0.0, 20.0, False),
    ("I_B", "Actuators", "Elbow actuator inertia", "Inertia of the elbow actuator about B",
     "kg m²", 0.0, 0.5, False),
    ("m_C", "Actuators", "Wrist mass", "Wrist actuators / tool at the TCP C, carried by link 2",
     "kg", 0.0, 20.0, False),
    ("I_C", "Actuators", "Wrist inertia", "Inertia of the wrist about C", "kg m²", 0.0, 0.5, False),
    ("m_P", "Payload", "Payload mass", "Point mass at the TCP C", "kg", 0.0, 30.0, False),
    ("I_P", "Payload", "Payload inertia", "Inertia of the payload about C", "kg m²", 0.0, 0.5,
     False),
    ("k1", "Joints", "Shoulder stiffness k1", "Torsional stiffness of the shoulder joint A "
     "(gearbox + structure)", "N m/rad", 1e3, 1e6, True),
    ("k2", "Joints", "Elbow stiffness k2", "Torsional stiffness of the elbow joint B",
     "N m/rad", 1e3, 1e6, True),
    ("d1", "Damping", "Shoulder damping d1", "Viscous damping of the shoulder joint "
     "(path A only)", "N m s/rad", 0.0, 200.0, False),
    ("d2", "Damping", "Elbow damping d2", "Viscous damping of the elbow joint (path A only)",
     "N m s/rad", 0.0, 200.0, False),
    ("g", "Gravity", "Gravity g", "Gravitational acceleration, acting along -y", "m/s²", 0.0,
     9.81, False),
]


def presets():
    """{name: {"label": ..., "params": {...}}} for every preset of n1.params."""
    out = {}
    for name in PRESETS:
        p = preset(name)
        out[name] = {"label": p.name, "params": _plain(p.to_dict())}
    return out


def field_specs():
    """Every ArmParams field (except name) for the builder, in display order."""
    default = preset("A").to_dict()
    specs = []
    for name, group, label, help_text, unit, low, high, log in _FIELDS:
        specs.append({"name": name, "group": group, "label": label, "help": help_text, "unit": unit,
                      "default": default[name], "min": low, "max": high, "log": log})
    missing = set(ArmParams.field_names()) - {s["name"] for s in specs} - {"name"}
    if missing:                        # a new field in ArmParams: shown in an "Other" group
        specs += [{"name": n, "group": "Other", "label": n, "help": "", "unit": "", "default": default.get(n),
                   "min": 0.0, "max": 1.0, "log": False} for n in sorted(missing)]
    return _plain(specs)


def check_arm(params):
    """Builds ArmParams. Returns {"ok": True, "params": {every field}, "summary": {...}} or
    {"ok": False, "errors": {field: message}, "message": full text}."""
    try:
        p = _arm(params)
    except (ValueError, TypeError) as err:
        text = str(err)
        errors = {}
        # ArmParams messages look like "ArmParams 'x': m1 must be ...; k2 must be ..."
        for part in text.split(": ", 1)[-1].split("; "):
            match = re.match(r"(\w+) must", part)
            if match:
                errors[match.group(1)] = part
        return {"ok": False, "errors": errors, "message": text}
    a1, a2, a3 = p.inertia_coeffs
    A, B = p.gravity_coeffs
    summary = {"total_moving_mass": p.total_moving_mass, "a1": a1, "a2": a2, "a3": a3,
               "A": A, "B": B, "gA_over_k1": p.g * A / p.k1, "gB_over_k2": p.g * B / p.k2,
               "reach": p.l1 + p.l2}
    return {"ok": True, "params": _plain(p.to_dict()), "summary": _plain(summary)}


# =============================================================================
# Arm view
# =============================================================================

def pose_state(params, q1_deg, q2_deg, sag_scale=1.0):
    """Everything the arm view shows at the equilibrium pose q = (q1, q2) [deg].
    sag_scale: exaggeration of the static deflection for the "sag" overlay (the arm drawn at
    theta + sag_scale * (q - theta), theta = motor angles)."""
    p = _arm(params)
    q = np.radians([q1_deg, q2_deg])
    dq = static_deflection(q, p)                          # q - theta
    theta = q - dq
    positions = joint_positions(q, p)                     # base, elbow, TCP (3, 2)
    rigid = joint_positions(theta, p)                     # arm at the motor angles
    state = {
        "q_deg": [q1_deg, q2_deg],
        "positions": positions,
        "rigid_positions": rigid,
        "sag_positions": joint_positions(theta + sag_scale * dq, p),
        "deflection_deg": np.degrees(dq),
        "sag": positions[2] - rigid[2],                   # TCP(q) - TCP(theta) [m]
        "M": mass_matrix(q, p),
        "k": [p.k1, p.k2],
        "reach": p.l1 + p.l2,
    }
    try:
        f, phi = modal_analysis(q, p)
    except RuntimeError:                                  # K0 not positive definite: buckling
        state["stable"] = False
        return _plain(state)
    kin = kinetic_energy_share(q, phi, p)
    c_max, c_min, angle = compliance_ellipse(static_compliance(q, p))
    state.update({
        "stable": True,
        "f": f,
        "phi": phi,                                       # columns = modes
        "U": tcp_mode_shape(q, phi, p),                   # TCP mode shapes [m/rad], columns
        "strain_share": strain_energy_share(phi, p),      # [joint][mode]
        "kinetic_share": kin,                             # body -> [mode]
        "compliance": {"C_max": c_max, "C_min": c_min, "angle_deg": np.degrees(angle)},
    })
    return _plain(state)


def mode_frames(params, q1_deg, q2_deg, mode, amplitude_deg, n_frames=48):
    """Positions of base, elbow and TCP over one period of mode `mode` (1 or 2):
    q(t) = q + a phi_r sin(2 pi t / T), scaled so that the largest joint swing is amplitude_deg.
    Returns {"frames": [[[x, y] x 3] x n_frames], "period": T [s]} (no frames if not stable)."""
    p = _arm(params)
    q = np.radians([q1_deg, q2_deg])
    try:
        f, phi = modal_analysis(q, p)
    except RuntimeError:
        return {"frames": [], "period": None}
    shape = phi[:, mode - 1] / np.max(np.abs(phi[:, mode - 1]))
    swing = np.radians(amplitude_deg) * shape
    phases = 2 * np.pi * np.arange(n_frames) / n_frames
    frames = [joint_positions(q + np.sin(t) * swing, p) for t in phases]
    return _plain({"frames": frames, "period": 1.0 / f[mode - 1]})


# =============================================================================
# Figures
# =============================================================================

_sweep = None                          # n1.sweeps.sweep, set by load_figures()


def load_figures():
    """Second loading stage: imports n1.sweeps (and pandas)."""
    global _sweep
    from n1.sweeps import sweep
    _sweep = sweep
    return {"ok": True}


def run_figure(figure_id, params, settings):
    """Runs the sweep of one figure. M1: F1 only (all figures in M2).
    settings = {"q2": {"start", "stop", "num"}, "m_P": [...]}"""
    if _sweep is None:
        load_figures()
    if figure_id != "F1":
        raise ValueError(f"figure {figure_id!r} is not available yet")
    p = _arm(params)
    q2 = settings["q2"]
    df = _sweep(p, q2=np.linspace(q2["start"], q2["stop"], int(q2["num"])), m_P=settings["m_P"])
    return _table(df, {"figure": figure_id, "arm": p.to_dict(), "settings": settings})


# =============================================================================
# Entry point
# =============================================================================

FUNCTIONS = {
    "presets": presets,
    "field_specs": field_specs,
    "check_arm": check_arm,
    "pose_state": pose_state,
    "mode_frames": mode_frames,
    "load_figures": load_figures,
    "run_figure": run_figure,
}


def handle(request_json):
    """Entry point used by worker.js: '{"fn": ..., "args": {...}}' -> JSON string."""
    request = json.loads(request_json)
    result = FUNCTIONS[request["fn"]](**request.get("args", {}))
    return json.dumps(result)
