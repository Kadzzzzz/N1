"""Colours, labels, units and widget ranges shared by every view (no physics here)."""
from dataclasses import dataclass

# same colours as scripts/first_figures.py (C1, C2, ACCENT, GREY)
COLORS = {"mode1": "#1f77b4", "mode2": "#d62728", "accent": "#2ca02c",
          "undeformed": "#999999", "ok": "#2ca02c", "bad": "#d62728", "warn": "#e69500"}


@dataclass(frozen=True)
class Field:
    label: str
    unit: str
    kind: str        # length, offset, mass, inertia, stiffness, damping, gravity


FIELDS = {
    "l1": Field("l1 (A-B)", "m", "length"),
    "l2": Field("l2 (B-TCP)", "m", "length"),
    "m1": Field("m1", "kg", "mass"),
    "lc1": Field("lc1 (A-CoM)", "m", "offset"),
    "Ic1": Field("Ic1 (about CoM)", "kg·m²", "inertia"),
    "m2": Field("m2", "kg", "mass"),
    "lc2": Field("lc2 (B-CoM)", "m", "offset"),
    "Ic2": Field("Ic2 (about CoM)", "kg·m²", "inertia"),
    "k1": Field("k1 shoulder", "N·m/rad", "stiffness"),
    "k2": Field("k2 elbow", "N·m/rad", "stiffness"),
    "d1": Field("d1 shoulder", "N·m·s/rad", "damping"),
    "d2": Field("d2 elbow", "N·m·s/rad", "damping"),
    "m_B": Field("m_B (elbow actuator)", "kg", "mass"),
    "I_B": Field("I_B", "kg·m²", "inertia"),
    "m_C": Field("m_C (wrist / tool)", "kg", "mass"),
    "I_C": Field("I_C", "kg·m²", "inertia"),
    "m_P": Field("m_P payload", "kg", "mass"),
    "I_P": Field("I_P", "kg·m²", "inertia"),
    "g": Field("g", "m/s²", "gravity"),
}

SECTIONS = {
    "Geometry": ["l1", "l2"],
    "Link 1": ["m1", "lc1", "Ic1"],
    "Link 2": ["m2", "lc2", "Ic2"],
    "Joints": ["k1", "k2"],
    "Lumped masses": ["m_B", "I_B", "m_C", "I_C"],
    "Payload": ["m_P", "I_P"],
    "Environment": ["g"],
}

STRICTLY_POSITIVE = {"l1", "l2", "m1", "m2", "k1", "k2"}     # as in ArmParams.__post_init__

STIFFNESS_EXP_RANGE = (3.0, 6.0)        # log10 of k [N m/rad], prompt par. 5.2
ZETA_RANGE_PCT = (0.5, 5.0)             # prompt par. 5.2
ZETA2_WARNING = 0.10                    # 'joint' model over-damps mode 2 (prompt par. 5.2)
Q1_RANGE_DEG = (-180.0, 180.0)
Q2_RANGE_DEG = (-150.0, 150.0)          # prompt par. 5.3
SLIDER_SPAN = 3.0                       # slider upper bound = 3 x the preset scale (input is free)

# published link lightweighting factors (prompt par. 5.2)
LINK_MASS_RANGE = (0.15, 1.0)
LINK_MASS_MARKERS = [(0.17, "Hubert 2025b (0.15-0.19)"), (0.71, "Alshihabi"),
                     (0.80, "SureROB -20 %"), (0.84, "Sathuluri")]


def slider_range(name, ref):
    """(start, end, log) of the slider of field `name`, scaled on the preset `ref`.
    Damping has no slider (None)."""
    kind = FIELDS[name].kind
    if kind == "stiffness":
        return (*STIFFNESS_EXP_RANGE, True)
    if kind == "damping":
        return None
    scale = {"length": max(ref.l1, ref.l2), "offset": max(ref.l1, ref.l2),
             "mass": max(ref.m1, ref.m2, ref.m_P), "inertia": max(ref.Ic1, ref.Ic2),
             "gravity": ref.g}[kind] or 1.0
    end = SLIDER_SPAN * scale
    start = end / 200 if name in STRICTLY_POSITIVE else 0.0
    return start, end, False


def label(name):
    f = FIELDS[name]
    return f"{f.label} [{f.unit}]"
