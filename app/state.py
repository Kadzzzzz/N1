"""Central state of the explorer: the single source of truth that every view observes.

    base      ArmParams as edited by the user (link mass factor and damping model not applied)
    p         effective ArmParams used by every computation (read-only for the views):
              scale_link_mass(base, link_mass_factor), then joint dampers from zeta unless
              damping_model == 'manual'
    q         pose [rad];  committed  counter bumped when a slider is released (heavy views)
No physics here: everything goes through n1 (directly or via compute.py).
"""
import json

import numpy as np
import param

from n1.params import ArmParams
from n1.presets import PRESETS, get
from n1.metrics import with_joint_damping
from n1.sweeps import scale_link_mass

from .style import LINK_MASS_RANGE

DAMPING_MODELS = ["joint", "modal", "manual"]
DEFAULT_POSE = (0.0, float(np.radians(90.0)))    # reference pose of scripts/first_figures.py
DEFAULT_ZETA = 0.02                              # default of scripts/first_figures.py --zeta


class AppState(param.Parameterized):
    preset = param.Selector(default="A", objects=list(PRESETS))
    base = param.ClassSelector(class_=ArmParams)
    link_mass_factor = param.Number(1.0, bounds=LINK_MASS_RANGE)
    damping_model = param.Selector(default="joint", objects=DAMPING_MODELS)
    zeta = param.Number(DEFAULT_ZETA, bounds=(0.0, 1.0))
    q_ref = param.NumericTuple(DEFAULT_POSE, length=2, doc="pose where zeta is met [rad]")
    q = param.NumericTuple(DEFAULT_POSE, length=2, doc="current pose [rad]")
    p = param.ClassSelector(class_=ArmParams, doc="effective parameters")
    damping_error = param.String("")
    committed = param.Integer(0)

    def __init__(self, **params):
        params.setdefault("base", get(params.get("preset", "A")))
        super().__init__(**params)

    @param.depends("base", "link_mass_factor", "damping_model", "zeta", "q_ref",
                   watch=True, on_init=True)
    def _update_p(self):
        p = scale_link_mass(self.base, self.link_mass_factor)
        error = ""
        if self.damping_model != "manual":
            try:
                p = with_joint_damping(p, self.zeta, np.array(self.q_ref))
            except RuntimeError as e:
                error = f"Joint dampers not computed (arm unstable at the reference pose): {e}"
        self.damping_error = error
        self.p = p

    # ------------------------------------------------------------------ editing

    @property
    def reference(self):
        """Parameters of the selected preset (reset values)."""
        return get(self.preset)

    @property
    def q_array(self):
        return np.array(self.q, dtype=float)

    def set_field(self, name, value, commit=True):
        """Change one ArmParams field. Returns '' or the validation message (state unchanged)."""
        try:
            new = self.base.with_(**{name: float(value)})
        except (ValueError, TypeError) as e:
            return str(e) if isinstance(e, ValueError) else f"{name}: a number is required"
        if new != self.base:
            self.base = new
        if commit:
            self.commit()
        return ""

    def set_pose(self, q, commit=True):
        self.q = (float(q[0]), float(q[1]))
        if commit:
            self.commit()

    def load_preset(self, name):
        with param.parameterized.batch_call_watchers(self):
            self.preset = name
            self.base = get(name)
        self.commit()

    def commit(self):
        self.committed += 1

    # ------------------------------------------------------------------ JSON

    def to_json(self):
        return json.dumps({"params": self.base.to_dict(), "preset": self.preset,
                           "link_mass_factor": self.link_mass_factor,
                           "damping_model": self.damping_model, "zeta": self.zeta,
                           "q_ref_deg": list(np.degrees(self.q_ref)),
                           "q_deg": list(np.degrees(self.q))}, indent=2)

    def load_json(self, text):
        """Load a file written by to_json (or a bare ArmParams.to_dict()). Raises ValueError
        with a readable message; the state is unchanged on error."""
        try:
            data = json.loads(text)
            fields = data.get("params", data)
            base = ArmParams(**fields)
        except (json.JSONDecodeError, TypeError, AttributeError) as e:
            raise ValueError(f"not a valid N1 parameter file ({e})") from None
        with param.parameterized.batch_call_watchers(self):
            if data.get("preset") in PRESETS:
                self.preset = data["preset"]
            self.base = base
            if "link_mass_factor" in data:
                self.link_mass_factor = float(data["link_mass_factor"])
            if data.get("damping_model") in DAMPING_MODELS:
                self.damping_model = data["damping_model"]
            if "zeta" in data:
                self.zeta = float(data["zeta"])
            if "q_ref_deg" in data:
                self.q_ref = tuple(np.radians(data["q_ref_deg"]))
            if "q_deg" in data:
                self.q = tuple(np.radians(data["q_deg"]))
        self.commit()
