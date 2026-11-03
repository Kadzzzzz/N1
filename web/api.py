"""Thin JSON layer between the browser and the n1 package.

The web worker calls handle(request_json) with '{"fn": name, "args": {...}}' and gets a JSON
string back. Every function here only converts JSON <-> ArmParams / DataFrame and calls n1:
no physics in this file.

M0 (feasibility): only what is needed to draw F1 and to time one path-A simulation.
"""
import json
import math
import time

import numpy as np

from n1.params import ArmParams, preset
from n1.sweeps import sweep
# n1.simulate (path A) is imported inside the functions that need it: it pulls in
# scipy.integrate and scipy.signal, ~3 s of import in the browser, not needed for path B.


# =============================================================================
# Conversions
# =============================================================================

def _arm(params):
    """'A' / 'B' (preset name) or a dict of ArmParams fields -> ArmParams."""
    if isinstance(params, str):
        return preset(params)
    return ArmParams(**params)


def _plain(value):
    """numpy scalar -> Python scalar; NaN / inf -> None (JSON has no NaN)."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _table(df, meta):
    """DataFrame -> {"columns": [...], "rows": [[...], ...], "meta": {...}}."""
    rows = [[_plain(v) for v in row] for row in df.itertuples(index=False, name=None)]
    return {"columns": list(df.columns), "rows": rows, "meta": meta}


# =============================================================================
# Functions called by the UI
# =============================================================================

def run_figure(figure_id, params, settings):
    """Runs the sweep of one figure. M0: F1 only.
    settings = {"q2": {"start", "stop", "num"}, "m_P": [...]}"""
    if figure_id != "F1":
        raise ValueError(f"figure {figure_id!r} is not available yet")
    p = _arm(params)
    q2 = settings["q2"]
    df = sweep(p, q2=np.linspace(q2["start"], q2["stop"], q2["num"]), m_P=settings["m_P"])
    return _table(df, {"figure": figure_id, "arm": p.to_dict(), "settings": settings})


def time_free_vibration(params, q_deg, alpha0_deg, t_end):
    """One path-A run (n1.simulate.free_vibration) from a small initial deflection.
    Returns the measured Python-side time and a few samples of q (to check the result)."""
    from n1.simulate import free_vibration
    p = _arm(params)
    start = time.perf_counter()
    t, q, _, _ = free_vibration(np.radians(q_deg), p, alpha0=np.radians(alpha0_deg), t_end=t_end)
    elapsed = time.perf_counter() - start
    return {"seconds": elapsed, "n_samples": len(t), "q_end_deg": np.degrees(q[:, -1]).tolist()}


FUNCTIONS = {"run_figure": run_figure, "time_free_vibration": time_free_vibration}


def handle(request_json):
    """Entry point used by worker.js: '{"fn": ..., "args": {...}}' -> JSON string."""
    request = json.loads(request_json)
    result = FUNCTIONS[request["fn"]](**request.get("args", {}))
    return json.dumps(result)
