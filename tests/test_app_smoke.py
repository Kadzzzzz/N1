""" Smoke tests of the interface (app/): every view builds, state changes propagate to the
widgets and data, invalid inputs never crash, and the values of scripts/first_figures.py
are found on set A.
"""

import json

import numpy as np
import pytest

pn = pytest.importorskip("panel")

from n1.presets import set_A, get
from n1.metrics import with_joint_damping
from n1.sweeps import scale_link_mass
from app import compute
from app.state import AppState
from app.views.sidebar import sidebar, FieldEditor
from app.views.status import status_html, status_bar
from app.main import build


Q_REF = (0.0, float(np.radians(90.0)))


def test_TS1_page_builds():
    """ The whole page builds without error """
    build(AppState())


def test_TS2_reference_values_set_A():
    """ Status bar = first_figures.py on set A at q = (0, 90 deg): f = 4.602 / 11.606 Hz """
    state = AppState()
    assert state.base == set_A()
    s = compute.status(state.p, Q_REF, "modal", 0.02)
    assert [s["f1"], s["f2"]] == pytest.approx([4.6023, 11.6057], rel=1e-4)
    html = status_html(state)
    assert "4.602 Hz" in html and "11.606 Hz" in html and "stable" in html


def test_TS3_effective_parameters():
    """ p = scale_link_mass(base, factor) + joint dampers, except in 'manual' mode """
    state = AppState()
    assert state.p == with_joint_damping(set_A(), 0.02, np.array(Q_REF))
    state.link_mass_factor = 0.8
    state.zeta = 0.01
    assert state.p == with_joint_damping(scale_link_mass(set_A(), 0.8), 0.01, np.array(Q_REF))
    state.damping_model = "manual"
    state.set_field("d1", 3.0)
    assert (state.p.d1, state.p.d2) == (3.0, 0.0)
    assert state.p.m1 == pytest.approx(0.8 * set_A().m1)


def test_TS4_modal_damping_model():
    """ 'modal': the same zeta on both modes """
    state = AppState(damping_model="modal", zeta=0.03)
    s = compute.status(state.p, state.q, state.damping_model, state.zeta)
    assert [s["zeta1"], s["zeta2"]] == pytest.approx([0.03, 0.03])


def test_TS5_invalid_field_keeps_state():
    """ Negative mass: message returned / shown near the field, last valid state kept """
    state = AppState()
    before = state.base
    assert "m2" in state.set_field("m2", -1.0)
    assert state.base == before
    editor = FieldEditor(state, "m2")
    editor.input.value = -2.0
    assert editor.error.visible and "m2" in editor.error.object
    assert state.base == before
    editor.input.value = 4.0
    assert not editor.error.visible and state.base.m2 == 4.0


def test_TS6_widgets_follow_state():
    """ Sidebar widgets drive the state and follow it back (preset load, slider, log slider) """
    state = AppState()
    side, _ = sidebar(state)
    k1 = FieldEditor(state, "k1")
    k1.slider.value = 5.0                         # log10(k1)
    assert state.p.k1 == pytest.approx(1e5)
    assert k1.input.value == pytest.approx(1e5)
    state.load_preset("B")
    assert state.base == get("B")
    assert k1.input.value == get("B").k1
    k1.reset.clicks += 1
    assert state.base.k1 == get("B").k1


def test_TS7_status_updates_and_unstable_arm():
    """ Status bar follows the state; a buckling arm shows a clear message, no exception """
    state = AppState()
    pane = status_bar(state)
    state.set_field("k1", 2e4)
    assert "4.602 Hz" not in pane.object
    state.set_field("k1", 50.0)                    # gravity torque >> spring: buckles
    assert "unstable" in pane.object
    assert state.damping_error                     # dampers cannot be computed either


def test_TS8_pose_and_commit():
    """ Pose changes propagate; slider release / commit bumps the counter """
    state = AppState()
    n = state.committed
    state.set_pose(np.radians([10.0, -45.0]), commit=False)
    assert state.committed == n
    assert state.q == pytest.approx(tuple(np.radians([10.0, -45.0])))
    state.commit()
    assert state.committed == n + 1


def test_TS9_json_roundtrip():
    """ Save / load JSON gives back the same state; a bad file raises ValueError, state kept """
    state = AppState()
    state.set_field("k2", 3.3e4)
    state.link_mass_factor = 0.71
    state.set_pose(np.radians([5.0, 60.0]))
    text = state.to_json()
    other = AppState(preset="B")
    other.load_json(text)
    assert other.base == state.base and other.p == state.p
    assert other.q == pytest.approx(state.q)
    bare = AppState()
    bare.load_json(json.dumps(get("B").to_dict()))
    assert bare.base == get("B")
    before = bare.base
    with pytest.raises(ValueError):
        bare.load_json('{"params": {"l1": 1.0}}')
    with pytest.raises(ValueError):
        bare.load_json(json.dumps(dict(get("A").to_dict(), m1=-1.0)))
    assert bare.base == before


def test_TS10_derived_quantities():
    """ Derived values come from ArmParams properties """
    d = compute.derived(set_A())
    assert d["a1 [kg·m²]"] == pytest.approx(set_A().inertia_coeffs[0])
    assert d["moving mass [kg]"] == pytest.approx(set_A().total_moving_mass)
