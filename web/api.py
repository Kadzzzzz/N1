"""Thin JSON layer between the browser and the n1 package.

The web worker calls handle(request_json) with '{"fn": name, "args": {...}}' and gets a JSON
string back. Every function here only converts JSON <-> ArmParams / DataFrame and calls n1:
no physics in this file.

Loading is done in two stages so that the arm view is usable early in the browser:
  - this module imports only n1.params, n1.model, n1.modal (numpy + scipy.linalg/optimize);
  - load_figures() imports n1.sweeps (pandas, ~4 s in the browser), called once after start-up;
  - n1.simulate (scipy.integrate + scipy.signal, ~3 s) will be imported on the first path-A run.

Cache: ArmParams is frozen (hashable), so results are cached on (arm, pose, settings) with
functools.lru_cache: going back to an arm or a pose already seen costs nothing. Cached results
are JSON-ready dicts and are never modified after they are built.
"""
import json
import math
import re
from collections import OrderedDict
from functools import lru_cache

import numpy as np

from n1.params import ArmParams, PRESETS, preset
from n1.model import joint_positions, static_deflection, mass_matrix
from n1.modal import (modal_analysis, tcp_mode_shape, strain_energy_share,
                      kinetic_energy_share, static_compliance, compliance_ellipse)
from n1.kinematics import inverse_kinematics, point_on_link, arm_shape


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
        if value.dtype.kind == "f" and np.isfinite(value).all():
            return value.tolist()                         # fast path: nothing to replace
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

def pose_state(params, q1_deg, q2_deg, exaggeration=20.0):
    """Everything the arm view shows at the equilibrium pose q = (q1, q2) [deg].
    exaggeration E: the commanded rigid pose is drawn at q + E (theta - q), theta = motor angles
    (dashed arm "commanded theta (sag x E)")."""
    return _pose_state(_arm(params), float(q1_deg), float(q2_deg), float(exaggeration))


@lru_cache(maxsize=512)
def _pose_state(p, q1_deg, q2_deg, exaggeration):
    q = np.radians([q1_deg, q2_deg])
    dq = static_deflection(q, p)                          # q - theta
    theta = q - dq
    positions = joint_positions(q, p)                     # base, elbow, TCP (3, 2)
    rigid = joint_positions(theta, p)                     # arm at the motor angles
    com = [point_on_link(q, p, link, lc).tolist() if lc <= length else None
           for link, lc, length in ((1, p.lc1, p.l1), (2, p.lc2, p.l2))]
    state = {
        "q_deg": [q1_deg, q2_deg],
        "positions": positions,
        "rigid_positions": rigid,
        "commanded_positions": joint_positions(q - exaggeration * dq, p),
        "com": com,                                       # centres of mass of the links (or None)
        "lengths": [p.l1, p.l2],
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
    c_max, c_min, angle = compliance_ellipse(static_compliance(q, p))
    state.update({
        "stable": True,
        "f": f,
        "phi": phi,                                       # columns = modes
        "U": tcp_mode_shape(q, phi, p),                   # TCP mode shapes [m/rad], columns
        "strain_share": strain_energy_share(phi, p),      # [joint][mode]
        "kinetic_share": kinetic_energy_share(q, phi, p), # body -> [mode]
        "compliance": {"C_max": c_max, "C_min": c_min, "angle_deg": np.degrees(angle)},
    })
    return _plain(state)


def mode_frames(params, q1_deg, q2_deg, mode, amplitude_deg, n_frames=48, n_per_link=21):
    """One period of mode `mode` (1 or 2), drawn as in FE post-processing: n_per_link points
    per link (n1.kinematics.arm_shape), each moved by its linearised displacement
    u(s) = J_s alpha, alpha = a phi_r sin(2 pi t / T), with a such that the largest joint
    swing is amplitude_deg.
    Returns {"rest": points (2n, 2), "frames": (n_frames, 2n, 2) [m],
             "magnitude": |u| of each point / its largest value (colour of the links),
             "max_displacement": largest |u| [m], "period": T [s]}; no frames if not stable."""
    return _mode_frames(_arm(params), float(q1_deg), float(q2_deg), int(mode),
                        float(amplitude_deg), int(n_frames), int(n_per_link))


@lru_cache(maxsize=256)
def _mode_frames(p, q1_deg, q2_deg, mode, amplitude_deg, n_frames, n_per_link):
    q = np.radians([q1_deg, q2_deg])
    try:
        f, phi = modal_analysis(q, p)
    except RuntimeError:
        return {"frames": [], "period": None}
    shape = phi[:, mode - 1] / np.max(np.abs(phi[:, mode - 1]))
    swing = np.radians(amplitude_deg) * shape
    geom = arm_shape(q, p, swing, n=n_per_link)           # xy (2n, 2), disp (2n, 2) [m]
    magnitude = np.linalg.norm(geom["disp"], axis=1)
    largest = magnitude.max()
    phases = 2 * np.pi * np.arange(n_frames) / n_frames
    frames = geom["xy"] + np.sin(phases)[:, None, None] * geom["disp"]   # (n_frames, 2n, 2)
    return _plain({"rest": geom["xy"], "frames": frames,
                   "magnitude": magnitude / largest if largest > 0 else magnitude,
                   "max_displacement": largest, "period": 1.0 / f[mode - 1],
                   "n_per_link": n_per_link})


def pose_from_tcp(params, x, y, elbow_up):
    """Joint angles [deg] placing the TCP at (x, y) [m] (n1.kinematics.inverse_kinematics),
    on the elbow-up (q2 <= 0) or elbow-down branch. Outside the reachable annulus, the TCP goes
    to the nearest reachable point and reachable is False."""
    q, reachable = inverse_kinematics((x, y), _arm(params), elbow_up=bool(elbow_up))
    return {"q_deg": _plain(np.degrees(q)), "reachable": bool(reachable)}


# =============================================================================
# Figures
# =============================================================================

# Each figure runs the same sweeps as main.py (one function per figure below). The settings
# come from figures.js: a range is {"start", "stop", "num", "log"}, a list is [values], a
# number is a value. The tables are the sweep DataFrames unchanged (same columns as the CSV of
# main.py); "extras" holds what the chart needs besides the table: map grids, and the lines
# that n1.plots draws (computed with the same n1 functions).

_n1 = {}                               # n1.sweeps functions, set by load_figures()
_SWEEPS = OrderedDict()                # sweep cache: (arm, name, arguments) -> DataFrame
_SWEEP_CACHE_SIZE = 24
_seconds_per_point = 0.002             # time per point of a sweep, measured by load_figures()
_seconds_per_sweep = 0.02              # fixed cost of one sweep (DataFrame), idem


def load_figures():
    """Second loading stage: imports n1.sweeps (and pandas), measures the time of one point."""
    import time
    from n1.sweeps import sweep, relative_to
    _n1.update(sweep=sweep, relative_to=relative_to)
    global _seconds_per_point, _seconds_per_sweep
    sweep(preset("A"), q2=np.linspace(-150, 150, 10))          # warm-up, not timed
    timings = []
    for n in (20, 60):                     # two sizes: fixed cost and cost per point apart
        start = time.perf_counter()
        sweep(preset("A"), q2=np.linspace(-150, 150, n))
        timings.append(time.perf_counter() - start)
    _seconds_per_point = max((timings[1] - timings[0]) / 40, 1e-5)
    _seconds_per_sweep = max(timings[0] - 20 * _seconds_per_point, 0.0)
    return {"ok": True, "seconds_per_point": _seconds_per_point, "seconds_per_sweep": _seconds_per_sweep}


def _values(setting):
    """Setting -> numbers: range {"start", "stop", "num", "log"} -> array, list -> array,
    number -> float."""
    if isinstance(setting, dict):
        space = np.geomspace if setting.get("log") else np.linspace
        return space(float(setting["start"]), float(setting["stop"]), int(setting["num"]))
    if isinstance(setting, (list, tuple)):
        return np.asarray(setting, dtype=float)
    return float(setting)


def _key(p, kwargs):
    return (p, p.name, json.dumps({k: np.atleast_1d(v).tolist() for k, v in kwargs.items()},
                                  sort_keys=True))


def _sweep(p, **kwargs):
    """n1.sweeps.sweep with a cache. The DataFrame returned is shared: copy before changing it."""
    key = _key(p, kwargs)
    if key in _SWEEPS:
        _SWEEPS.move_to_end(key)
        return _SWEEPS[key]
    df = _n1["sweep"](p, **kwargs)
    _SWEEPS[key] = df
    if len(_SWEEPS) > _SWEEP_CACHE_SIZE:
        _SWEEPS.popitem(last=False)
    return df


def _timed_sweep(p, kwargs):
    """_sweep, and the time per point of a sweep that is really computed updates the estimate
    of estimate_cost (the first measure, at start-up, is pessimistic: code not warmed up)."""
    global _seconds_per_point
    if _key(p, kwargs) in _SWEEPS:
        return _sweep(p, **kwargs)
    import time
    start = time.perf_counter()
    df = _sweep(p, **kwargs)
    if len(df) >= 200:                     # large sweeps only: the fixed cost is small there
        measured = max(time.perf_counter() - start - _seconds_per_sweep, 0.0) / len(df)
        _seconds_per_point = 0.5 * _seconds_per_point + 0.5 * measured
    return df


def _plan(figure_id, p, s):
    """Sweeps of a figure, as in main.py: list of (arm, sweep arguments)."""
    if figure_id in ("F1", "F2a", "F2b"):           # F2a and F2b use the data of F1
        return [(p, dict(q2=_values(s["q2"]), m_P=_values(s["m_P"])))]
    if figure_id == "F3a":
        return [(p, dict(q2=_values(s["q2"])))]
    if figure_id == "F3b":
        return [(p, dict(q2=_values(s["q2"]), m_P=_values(s["m_P"])))]
    if figure_id == "F4":
        return [(p, dict(mass_factor=_values(s["mass_factor"]),
                         stiffness_factor=_values(s["stiffness_factor"]), m_P=_values(s["m_P"])))]
    if figure_id == "F5":
        grid = (p, dict(q1=_values(s["q1"]), q2=_values(s["q2"])))
        return [grid] + [(p, dict(q1=float(a), q2=float(b))) for a, b in s["arms"]]
    if figure_id == "G1":
        grid = dict(q1=_values(s["q1"]), q2=_values(s["q2"]),
                    stiffness_factor=_values(s["stiffness_factor"]))
        return [(p, grid), (p.with_(g=0.0), grid)]   # with and without gravity
    if figure_id == "F6a":
        return [(p, dict(k2=p.k1 * _values(s["ratio"]), m_P=_values(s["m_P"])))]
    if figure_id == "F6b":
        k = _values(s["k"])
        return [(p, dict(k1=k, k2=k))]
    if figure_id in ("C1", "C2"):
        return _custom_plan(figure_id, p, s)
    raise ValueError(f"unknown figure {figure_id!r}")


def _points(kwargs):
    sizes = [np.atleast_1d(v).size for v in kwargs.values()]
    return int(np.prod(sizes)) if sizes else 1


def estimate_cost(figure_id, params, settings):
    """Number of points still to compute (cached sweeps cost nothing) and estimated time [s]."""
    p = _arm(params)
    plan = _plan(figure_id, p, settings)
    total = sum(_points(kw) for _, kw in plan)
    missing = [kw for arm, kw in plan if _key(arm, kw) not in _SWEEPS]
    todo = sum(_points(kw) for kw in missing)
    seconds = todo * _seconds_per_point + len(missing) * _seconds_per_sweep
    return {"points": total, "points_to_compute": todo, "seconds": seconds}


def _grid(df, x, y, z):
    """Regular grid of column z over (x, y) for a map: {"x": [...], "y": [...], "z": [[...]]},
    z[i][j] at (x[j], y[i]); NaN -> None."""
    table = df.pivot(index=y, columns=x, values=z)
    return _plain({"x": table.columns.to_numpy(dtype=float), "y": table.index.to_numpy(dtype=float),
                   "z": table.to_numpy(dtype=float)})


def _value_text(column, value):
    """Panel title, as plots._value_text without LaTeX: 'payload m_P = 16 kg'."""
    names = {"m_P": ("payload m_P", "kg"), "q2_deg": ("elbow angle q2", "deg")}
    name, unit = names.get(column, (column, ""))
    return f"{name} = {value:g} {unit}".strip()


def _figure_F1(p, s, sweeps):
    return {"main": sweeps[0]}, {}


def _figure_F2a(p, s, sweeps):
    """One-joint law of plots.inertia_collapse (mode 1, shoulder): f = one_joint_frequency(k1, J)
    on the inertia range of the data, one line per value of k1."""
    from n1.modal import one_joint_frequency
    df = sweeps[0]
    J = df["M11"].to_numpy()
    J_line = np.geomspace(J.min() / 1.1, J.max() * 1.1, 200)
    laws = [{"k": k, "J": J_line, "f": one_joint_frequency(k, J_line)} for k in np.unique(df["k1"])]
    return {"main": df}, {"laws": laws}


def _figure_F2b(p, s, sweeps):
    """Axes and bounds of plots.first_mode_bounds: x = f_el / f_sh, y = f1 / min(f_sh, f_el),
    lower bound modal.dunkerley_bound(x), upper bound 1."""
    from n1.modal import dunkerley_bound
    df = sweeps[0]
    x = (df["f_el"] / df["f_sh"]).to_numpy()
    y = (df["f1"] / np.minimum(df["f_sh"], df["f_el"])).to_numpy()
    x_line = np.geomspace(min(x.min(), 0.5) / 1.2, max(x.max(), 2.0) * 1.2, 300)
    return {"main": df}, {"x": x, "y": y, "x_line": x_line, "lower": dunkerley_bound(x_line)}


def _figure_F3a(p, s, sweeps):
    return {"main": sweeps[0]}, {}


def _figure_F3b(p, s, sweeps):
    df = sweeps[0]
    return {"main": df}, {"grid": _grid(df, "q2_deg", "m_P", "e11")}


def _figure_F4(p, s, sweeps):
    """f1 / f1 nominal per payload (sweeps.relative_to) and the reading of plots.iso_frequency:
    on the line mass_factor = mark_x, the stiffness factor that keeps f1 (np.interp)."""
    df = sweeps[0]
    relative = _n1["relative_to"](df, "f1", {"mass_factor": 1.0, "stiffness_factor": 1.0}, by="m_P")
    mark_x = float(s["mark_x"])
    panels = []
    for value, sub in df.groupby("m_P"):
        ratio = df.loc[sub.index].assign(relative=relative.loc[sub.index],
                                         change=relative.loc[sub.index] - 1.0)
        line = ratio[np.isclose(ratio["mass_factor"], mark_x)].sort_values("stiffness_factor")
        reading = None
        if len(line):
            reading = float(np.interp(1.0, line["relative"], line["stiffness_factor"]))
        panels.append({"title": _value_text("m_P", value), "m_P": value,
                       "grid": _grid(ratio, "mass_factor", "stiffness_factor", "relative"),
                       # f1 change (-0.05 = -5 %): labelled lines of plots.iso_frequency
                       "change": _grid(ratio, "mass_factor", "stiffness_factor", "change"),
                       "mark_x": mark_x, "reading": reading})
    return {"main": df}, {"relative": relative.to_numpy(), "panels": panels}


def _figure_F5(p, s, sweeps):
    """Map of f1 over the TCP positions (grid in (q1, q2), drawn on the TCP plane) and the arms
    of plots.workspace: compliance ellipse (largest = 12 % of the reach) and mode-1 arrow."""
    import pandas as pd
    df = sweeps[0]
    arms = pd.concat(sweeps[1:], ignore_index=True)
    grid = {"a": np.unique(df["q1_deg"]), "b": np.unique(df["q2_deg"])}
    for column, name in (("x_tcp", "x"), ("y_tcp", "y"), ("f1", "z")):
        grid[name] = df.pivot(index="q2_deg", columns="q1_deg", values=column).to_numpy()
    reach = np.hypot(df["x_tcp"], df["y_tcp"]).max()
    scale = 0.12 * reach / arms["C_max"].max()
    t = np.linspace(0, 2 * np.pi, 73)
    shapes = []
    for _, row in arms.iterrows():
        angle = np.radians(row.C_angle_deg)
        a, b = scale * row.C_max, scale * row.C_min
        ex = row.x_tcp + a * np.cos(t) * np.cos(angle) - b * np.sin(t) * np.sin(angle)
        ey = row.y_tcp + a * np.cos(t) * np.sin(angle) + b * np.sin(t) * np.cos(angle)
        u = np.array([row.Ux1, row.Uy1]) / np.hypot(row.Ux1, row.Uy1)
        half = 0.07 * reach * u
        shapes.append({"arm": [[0.0, 0.0], [row.x_elbow, row.y_elbow], [row.x_tcp, row.y_tcp]],
                       "ellipse": np.stack([ex, ey], axis=1),
                       "arrow": [[row.x_tcp - half[0], row.y_tcp - half[1]],
                                 [row.x_tcp + half[0], row.y_tcp + half[1]]]})
    return {"main": df, "arms": arms}, {"grid": grid, "shapes": shapes}


def _figure_G1(p, s, sweeps):
    """As main.py: f1 with gravity / f1 without gravity, row by row (same grid, same order)."""
    df_g, df_0 = sweeps
    df = df_g.copy()
    df["f1_gravity_ratio"] = df_g["f1"] / df_0["f1"]
    return {"main": df}, {"grid": _grid(df, "q1_deg", "k1", "f1_gravity_ratio")}


def _figure_F6a(p, s, sweeps):
    df = sweeps[0]
    return {"main": df}, {"ratio": (df["k2"] / df["k1"]).to_numpy()}


def _figure_F6b(p, s, sweeps):
    """Map of f1 over (k1, k2) as plots.stiffness_map: iso-f levels at round values, e11 = 0.5
    boundary, nominal arm, cobot stiffness box."""
    df = sweeps[0]
    f = df["f1"]
    nice = [1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200]
    levels = [v for v in nice if f.min() < v < f.max()]
    # colour on log10(f1) (logarithmic colour scale of plots.stiffness_map), lines on f1
    logf = df.assign(log_f1=np.log10(df["f1"]))
    return {"main": df}, {"grid": _grid(df, "k1", "k2", "f1"), "grid_log": _grid(logf, "k1", "k2", "log_f1"),
                          "e11": _grid(df, "k1", "k2", "e11"),
                          "levels": levels, "nominal": [p.k1, p.k2], "box": s["box"]}


_FIGURES = {"F1": _figure_F1, "F2a": _figure_F2a, "F2b": _figure_F2b, "F3a": _figure_F3a,
            "F3b": _figure_F3b, "F4": _figure_F4, "F5": _figure_F5, "G1": _figure_G1,
            "F6a": _figure_F6a, "F6b": _figure_F6b}


def run_figure(figure_id, params, settings):
    """Runs the sweeps of one figure -> {"tables": {name: table}, "extras": {...}, "meta": {...}}."""
    p = _arm(params)
    # ArmParams ignores its name when compared: the name is part of the key for the metadata
    return _run_figure(figure_id, p, p.name, json.dumps(settings, sort_keys=True))


@lru_cache(maxsize=16)
def _run_figure(figure_id, p, name, settings_json):
    if not _n1:
        load_figures()
    if figure_id not in _FIGURES:
        raise ValueError(f"unknown figure {figure_id!r}")
    settings = json.loads(settings_json)
    sweeps = [_timed_sweep(arm, kwargs) for arm, kwargs in _plan(figure_id, p, settings)]
    tables, extras = _FIGURES[figure_id](p, settings, sweeps)
    meta = {"figure": figure_id, "arm": p.to_dict(), "settings": settings}
    return {"tables": {k: _table(df, meta) for k, df in tables.items()},
            "extras": _plain(extras), "meta": _plain(meta)}


# =============================================================================
# Custom figures (C1 curve, C2 map): any sweep of one or two parameters
# =============================================================================

_SWEEPABLE_EXTRA = ["q1", "q2", "mass_factor", "stiffness_factor"]


def custom_options():
    """What a custom figure can sweep (q1, q2 [deg], ArmParams fields, factors) and plot
    (numeric columns of sweeps.evaluate)."""
    if not _n1:
        load_figures()
    fields = [f for f in ArmParams.field_names() if f != "name"]
    df = _n1["sweep"](preset("A"), q2=90.0)
    # is_numeric_dtype works with pandas 2 (venv) and 3 (Pyodide, where text columns have a
    # string dtype that np.issubdtype does not understand)
    from pandas.api.types import is_numeric_dtype, is_bool_dtype
    columns = [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]
    return {"params": _SWEEPABLE_EXTRA[:2] + fields + _SWEEPABLE_EXTRA[2:], "columns": columns}


def _column_of(param):
    """Column of the table that holds a swept parameter: q1 -> q1_deg, others: same name."""
    return {"q1": "q1_deg", "q2": "q2_deg"}.get(param, param)


def _custom_plan(figure_id, p, s):
    if figure_id == "C1":
        kwargs = {s["x"]["name"]: _values(s["x"])}
        if s.get("by") and s["by"].get("name"):
            kwargs[s["by"]["name"]] = _values(s["by"]["values"])
    else:
        kwargs = {s["x"]["name"]: _values(s["x"]), s["y"]["name"]: _values(s["y"])}
    if len(set(kwargs)) < (2 if figure_id == "C2" or len(kwargs) == 2 else 1):
        raise ValueError("custom figure: choose two different parameters")
    return [(p, kwargs)]


def _figure_C1(p, s, sweeps):
    df = sweeps[0]
    missing = [c for c in s["columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"unknown column(s) {missing}")
    by = s.get("by") or {}
    return {"main": df}, {"x": _column_of(s["x"]["name"]), "y": s["columns"],
                          "by": _column_of(by["name"]) if by.get("name") else None,
                          "logx": bool(s["x"].get("log"))}


def _figure_C2(p, s, sweeps):
    df = sweeps[0]
    if s["z"] not in df.columns:
        raise ValueError(f"unknown column {s['z']!r}")
    x, y = _column_of(s["x"]["name"]), _column_of(s["y"]["name"])
    return {"main": df}, {"x": x, "y": y, "z": s["z"], "grid": _grid(df, x, y, s["z"]),
                          "logx": bool(s["x"].get("log")), "logy": bool(s["y"].get("log"))}


_FIGURES.update({"C1": _figure_C1, "C2": _figure_C2})


# =============================================================================
# Verification, path A (V1, V2, V3): the computations of verification.py
# =============================================================================
# The page runs one simulation per request (verification_point), so that it can show the
# progress and cancel between two simulations, then assembles the table
# (verification_table). Grids: "full" = verification.py, "quick" = reduced (< 1 min).

_CONFIGS_FULL = [(q2, m) for m in (0, 16) for q2 in (0, 90, 150)]   # (elbow angle [deg], payload [kg])
_CONFIGS_QUICK = [(0, 16), (150, 16)]
SHOULDER_MAX_SPEED = np.radians(120)                                # UR16e datasheet, 120 deg/s


def _config_name(q2, m):
    return f"q2 = {q2} deg, {m} kg"


def verification_plan(kind, grid):
    """List of the simulations of V1, V2 or V3 ("quick" or "full" grid), in the order of
    verification.py."""
    if kind == "V1":
        q1s, q2s, payloads = (([-45, 0, 45], np.linspace(-150, 150, 13), [0, 8, 16]) if grid == "full"
                              else ([0], np.linspace(-150, 150, 13), [16]))
        tasks = [{"q1": float(a), "q2": float(b), "m_P": float(m)}
                 for a in q1s for b in q2s for m in payloads]          # order of sweep()
    elif kind == "V2":
        configs = _CONFIGS_FULL if grid == "full" else _CONFIGS_QUICK
        tasks = [{"q2": q2, "m_P": m, "amplitude_mm": a} for q2, m in configs for a in (1, 3, 10, 30, 100)]
    elif kind == "V3":
        configs = _CONFIGS_FULL if grid == "full" else _CONFIGS_QUICK
        ratios = (0.02, 0.05, 0.1, 0.2, 0.3) if grid == "full" else (0.05, 0.1, 0.3)
        tasks = [{"q2": q2, "m_P": m, "ratio": r} for q2, m in configs for r in ratios]
    else:
        raise ValueError(f"unknown verification {kind!r}")
    return {"tasks": tasks}


def verification_point(kind, params, task):
    """One simulation of V1, V2 or V3 -> one row (same columns as verification.py)."""
    from n1.modal import tcp_mode_shape
    from n1.simulate import nonlinear_frequencies, rotating_frequencies
    p = _arm(params)
    if kind == "V1":
        def fft_frequencies(arm, q):
            _, phi = modal_analysis(q, arm)
            f = nonlinear_frequencies(q, arm, qd0=0.02 * (phi[:, 0] + phi[:, 1]))
            return {"f1_fft": f[0], "f2_fft": f[1]}
        if not _n1:
            load_figures()
        df = _n1["sweep"](p, q1=task["q1"], q2=task["q2"], m_P=task["m_P"], extra=fft_frequencies)
        return _plain(df.iloc[0].to_dict())
    q2, m = task["q2"], task["m_P"]
    if kind == "V2":
        arm, q = p.with_(m_P=m), np.radians([0.0, q2])
        f, phi = modal_analysis(q, arm)
        U1 = np.linalg.norm(tcp_mode_shape(q, phi, arm)[:, 0])
        alpha0 = task["amplitude_mm"] * 1e-3 / U1 * phi[:, 0]
        fA = nonlinear_frequencies(q, arm, alpha0=alpha0, n_modes=1)[0]
        return _plain({"config": _config_name(q2, m), "amplitude_mm": task["amplitude_mm"],
                       "error_f1": abs(fA / f[0] - 1)})
    if kind == "V3":
        arm = p.with_(m_P=m, g=0.0)
        f, _ = modal_analysis(np.radians([0.0, q2]), arm)
        omega_1 = 2 * np.pi * f[0]
        fA = rotating_frequencies(np.radians(q2), arm, task["ratio"] * omega_1)
        return _plain({"config": _config_name(q2, m), "speed_ratio": task["ratio"], "omega_1": omega_1,
                       "error_f1": abs(fA[0] / f[0] - 1), "error_f2": abs(fA[1] / f[1] - 1)})
    raise ValueError(f"unknown verification {kind!r}")


def _verification_figure(kind, df):
    """Table and chart data of V1, V2, V3 from the rows (computed or loaded from a CSV)."""
    if kind == "V1":
        extras = {"pairs": [{"name": name, "ref": df[ref].to_numpy(), "check": df[chk].to_numpy(),
                             "error": (np.abs(df[chk] - df[ref]) / np.abs(df[ref])).to_numpy()}
                            for ref, chk, name in (("f1", "f1_fft", "mode 1"), ("f2", "f2_fft", "mode 2"))]}
        return df, extras
    if kind == "V3" and "error_max" not in df:
        df = df.copy()
        df["error_max"] = df[["error_f1", "error_f2"]].max(axis=1)
    x, y = ("amplitude_mm", "error_f1") if kind == "V2" else ("speed_ratio", "error_max")
    extras = {"x": x, "y": y, "y_plot": np.clip(df[y].to_numpy(), 1e-9, None), "threshold": 0.01}
    if kind == "V3":
        real = SHOULDER_MAX_SPEED / df["omega_1"].min()
        extras["band"] = [0.02, real]
        extras["band_label"] = f"UR16e shoulder <= 120 deg/s (<= {real:.2f})"
    return df, extras


def verification_table(kind, params, rows, grid="full"):
    """Rows of verification_point -> {"tables", "extras", "meta"} like run_figure."""
    import pandas as pd
    df, extras = _verification_figure(kind, pd.DataFrame(rows))
    meta = {"figure": kind, "arm": _arm(params).to_dict(), "settings": {"grid": grid}}
    return {"tables": {"main": _table(df, meta)}, "extras": _plain(extras), "meta": _plain(meta)}


# =============================================================================
# Results loaded from a CSV (computed elsewhere: main.py, verification.py, later N2/N3)
# =============================================================================

REQUIRED = {
    "F1": ["q2_deg", "m_P", "f1", "f2"], "F2a": ["M11", "f1", "e11", "k1"],
    "F2b": ["f1", "f_sh", "f_el", "e11"], "F3a": ["q2_deg", "f1", "e11", "e21"],
    "F3b": ["q2_deg", "m_P", "e11"], "F4": ["mass_factor", "stiffness_factor", "m_P", "f1"],
    "F5": ["q1_deg", "q2_deg", "x_tcp", "y_tcp", "f1"], "G1": ["q1_deg", "k1", "f1_gravity_ratio"],
    "F6a": ["k1", "k2", "m_P", "f1", "f2", "f_sh", "f_el"], "F6b": ["k1", "k2", "f1", "e11"],
    "V1": ["f1", "f2", "f1_fft", "f2_fft"], "V2": ["config", "amplitude_mm", "error_f1"],
    "V3": ["config", "speed_ratio", "omega_1", "error_f1", "error_f2"],
}


def load_results(figure_id, csv_text, params, settings):
    """Draws a figure from a CSV file: the columns of REQUIRED[figure_id] must be present.
    Comment lines starting with # (written by the CSV export) are skipped."""
    import io
    import pandas as pd
    df = pd.read_csv(io.StringIO(csv_text), comment="#")
    missing = [c for c in REQUIRED.get(figure_id, []) if c not in df.columns]
    if missing:
        raise ValueError(f"the file lacks the column(s) {missing} needed by {figure_id}")
    p = _arm(params)
    meta = {"figure": figure_id, "arm": p.to_dict(), "settings": settings, "source": "csv"}
    if figure_id in ("V1", "V2", "V3"):
        df, extras = _verification_figure(figure_id, df)
        tables = {"main": df}
    elif figure_id == "G1":
        tables, extras = {"main": df}, {"grid": _grid(df, "q1_deg", "k1", "f1_gravity_ratio")}
    else:
        if not _n1:
            load_figures()
        tables, extras = _FIGURES[figure_id](p, settings, [df])
    return {"tables": {k: _table(v, meta) for k, v in tables.items()}, "extras": _plain(extras),
            "meta": _plain(meta)}


# =============================================================================
# Exports: CSV with a header, thesis figure drawn by n1.plots
# =============================================================================

def _frame(table):
    import pandas as pd
    return pd.DataFrame(table["rows"], columns=table["columns"])


def export_csv(figure_id, question, table, meta):
    """The table as CSV, after comment lines (date, figure, arm, settings) so that the figure
    can be reproduced from the file alone. load_results skips these lines."""
    import datetime
    header = [f"# N1 Arm Explorer export, {datetime.datetime.now().isoformat(timespec='seconds')}",
              f"# figure: {figure_id} - {question}",
              f"# arm: {json.dumps(meta.get('arm'))}",
              f"# settings: {json.dumps(meta.get('settings'))}"]
    return "\n".join(header) + "\n" + _frame(table).to_csv(index=False)


def thesis_figure(figure_id, tables, params, settings, fmt="png"):
    """The figure drawn by n1.plots with the same call as main.py / verification.py, as PNG or
    PDF bytes in base64 (the worker loads matplotlib before the first call)."""
    import base64
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from n1 import plots
    plots.use_style()
    df = _frame(tables["main"])
    p = _arm(params)
    s = settings or {}
    if figure_id == "F1":
        fig = plots.lines(df, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
    elif figure_id == "F2a":
        fig = plots.inertia_collapse(df, mode=1, joint=1)
    elif figure_id == "F2b":
        fig = plots.first_mode_bounds(df)
    elif figure_id == "F3a":
        fig = plots.energy_budget(df, mode=1, label_column="q2_deg")
    elif figure_id == "F3b":
        fig = plots.colormap(df, "q2_deg", "m_P", "e11", contours=[0.5], cmap="PuOr", vmin=0, vmax=1,
                             zlabel="shoulder share of the strain energy of mode 1 [-]")
    elif figure_id == "F4":
        fig = plots.iso_frequency(df, by="m_P", mark_x=float(s.get("mark_x", 0.8)))
    elif figure_id == "F5":
        arms = _frame(tables["arms"]) if "arms" in tables else None
        fig = plots.workspace(df, f="f1", arms=arms)
    elif figure_id == "F6a":
        fig = plots.stiffness_curves(df, by="m_P")
    elif figure_id == "F6b":
        fig = plots.stiffness_map(df, f="f1", nominal=(p.k1, p.k2), box=tuple(s.get("box", (6e3, 1e5))))
    elif figure_id == "G1":
        fig = plots.colormap(df, "q1_deg", "k1", "f1_gravity_ratio", cmap="RdBu", center=1.0,
                             vmin=0.5, vmax=1.5, contours=[0.9, 0.99, 1.01, 1.1], logy=True,
                             zlabel=r"$f_1$ with gravity / $f_1$ without gravity [-]")
    elif figure_id == "V1":
        fig = plots.parity(df, [("f1", "f1_fft"), ("f2", "f2_fft")], names=["mode 1", "mode 2"],
                           xlabel="modal analysis (path B) [Hz]", ylabel="simulation + FFT (path A) [Hz]")
    elif figure_id == "V2":
        fig = plots.validity(df, "amplitude_mm", "error_f1", by="config",
                             xlabel="vibration amplitude at the TCP [mm]",
                             title="Small-vibration assumption (mode 1)")
    elif figure_id == "V3":
        if "error_max" not in df:
            df["error_max"] = df[["error_f1", "error_f2"]].max(axis=1)
        real = SHOULDER_MAX_SPEED / df["omega_1"].min()
        fig = plots.validity(df, "speed_ratio", "error_max", by="config", band=(0.02, real),
                             band_label=f"UR16e shoulder <= 120 deg/s (<= {real:.2f})",
                             xlabel=r"shoulder speed / $\omega_1$ [-]",
                             title="Frozen-configuration assumption (worst of modes 1, 2)")
    elif figure_id == "C1":
        by = s.get("by") or {}
        fig = plots.lines(df, _column_of(s["x"]["name"]), s["columns"],
                          by=_column_of(by["name"]) if by.get("name") else None, logx=bool(s["x"].get("log")))
    elif figure_id == "C2":
        fig = plots.colormap(df, _column_of(s["x"]["name"]), _column_of(s["y"]["name"]), s["z"],
                             logy=bool(s["y"].get("log")))
    else:
        raise ValueError(f"no thesis figure for {figure_id!r}")
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, bbox_inches="tight")
    plt.close(fig)
    return {"base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "mime": "application/pdf" if fmt == "pdf" else "image/png"}


# =============================================================================
# Entry point
# =============================================================================

FUNCTIONS = {
    "presets": presets,
    "field_specs": field_specs,
    "check_arm": check_arm,
    "pose_state": pose_state,
    "mode_frames": mode_frames,
    "pose_from_tcp": pose_from_tcp,
    "load_figures": load_figures,
    "run_figure": run_figure,
    "estimate_cost": estimate_cost,
    "custom_options": custom_options,
    "verification_plan": verification_plan,
    "verification_point": verification_point,
    "verification_table": verification_table,
    "load_results": load_results,
    "export_csv": export_csv,
    "thesis_figure": thesis_figure,
}


def handle(request_json):
    """Entry point used by worker.js: '{"fn": ..., "args": {...}}' -> JSON string."""
    request = json.loads(request_json)
    result = FUNCTIONS[request["fn"]](**request.get("args", {}))
    return json.dumps(result)
