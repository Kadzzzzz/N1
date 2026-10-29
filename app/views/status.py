"""Status bar at the top of the page (prompt par. 5.1): f1, f2, zeta1, zeta2, shoulder energy
share of mode 1, TCP sag, stability, parameter set. Updated on every state change."""
import numpy as np
import panel as pn

from .. import compute
from ..style import COLORS, ZETA2_WARNING

CSS = """
.n1-status {display:flex; flex-wrap:wrap; gap:6px 18px; align-items:baseline; font-size:0.95em;}
.n1-status .item b {font-variant-numeric: tabular-nums;}
.n1-status .badge {padding:2px 10px; border-radius:10px; color:white; font-weight:600;}
"""


def _item(name, value, color=None):
    style = f" style='color:{color}'" if color else ""
    return f"<span class='item'>{name} <b{style}>{value}</b></span>"


def status_html(state):
    s = compute.status(state.p, compute.key(state.q), state.damping_model, state.zeta)
    if s["stable"]:
        badge = f"<span class='badge' style='background:{COLORS['ok']}'>stable</span>"
    else:
        badge = (f"<span class='badge' style='background:{COLORS['bad']}'>unstable: "
                 f"K0 not positive definite (the arm buckles)</span>")

    def fmt(x, spec):
        return "—" if not np.isfinite(x) else format(x, spec)
    zeta2_color = COLORS["warn"] if s["zeta2"] > ZETA2_WARNING else None
    items = [badge,
             _item("f1", fmt(s["f1"], ".3f") + " Hz", COLORS["mode1"]),
             _item("f2", fmt(s["f2"], ".3f") + " Hz", COLORS["mode2"]),
             _item("ζ1", fmt(100 * s["zeta1"], ".2f") + " %", COLORS["mode1"]),
             _item("ζ2", fmt(100 * s["zeta2"], ".2f") + " %", zeta2_color or COLORS["mode2"]),
             _item("shoulder share of mode 1", fmt(100 * s["e_shoulder_1"], ".0f") + " %"),
             _item("TCP sag", fmt(1e3 * s["tcp_sag"], ".3f") + " mm"),
             _item("set", state.p.name + (" (modified)" if state.base != state.reference else ""))]
    if state.damping_error:
        items.append(f"<span style='color:{COLORS['bad']}'>{state.damping_error}</span>")
    return f"<div class='n1-status'>{''.join(items)}</div>"


def status_bar(state):
    pane = pn.pane.HTML(status_html(state), stylesheets=[CSS], sizing_mode="stretch_width")

    def refresh(*_):
        pane.object = status_html(state)
    state.param.watch(refresh, ["p", "q", "damping_model", "zeta", "damping_error"])
    return pane
