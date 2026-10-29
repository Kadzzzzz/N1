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


# ----------------------------------------------------------------------------- tab Arm & modes

from bokeh.events import Tap
from n1.dynamics import tcp_position, tcp_jacobian
from n1.metrics import mode_table, hammer_response_linear, modal_damping
from n1.modal import modal_analysis
from app.views.arm import ArmTab, MODE_OPTIONS


def make_tab(**state_params):
    state = AppState(**state_params)
    side, shared = sidebar(state)
    return state, ArmTab(state, shared), shared


def test_TS11_mode_table_matches_first_figures():
    """ Mode table of the tab = n1 mode_table (first_figures, modal zeta = 0.02) """
    state, tab, _ = make_tab(damping_model="modal")
    ref = mode_table(np.array(Q_REF), set_A(), "modal", 0.02)
    df = tab.table.value
    assert df["f [Hz]"].to_numpy() == pytest.approx(ref["f [Hz]"].to_numpy(), rel=1e-12)
    assert df["E shoulder [%]"].to_numpy() == pytest.approx(100 * ref["e_shoulder"].to_numpy())
    assert df["m_eff/m y [%]"].to_numpy() == pytest.approx(100 * ref["meff_ratio_y"].to_numpy())
    assert "4.602 Hz" in tab.readout.object


@pytest.mark.parametrize("mode", list(MODE_OPTIONS))
@pytest.mark.parametrize("scale", ["True scale", "Auto"])
def test_TS12_every_animation_builds(mode, scale):
    """ Every mode / scale combination gives frames; the loop advances without error """
    state, tab, _ = make_tab()
    tab.scale.value = scale
    tab.mode.value = mode
    fr = tab.arm.frames
    assert fr is not None and fr["n"] >= 10 and fr["max"] > 0
    before = dict(tab.arm.segs.data)
    for _ in range(3):
        tab._tick()
    assert not np.allclose(before["x0"], tab.arm.segs.data["x0"])
    tab.real_ratio.value = True
    tab.mult.value = 5.0


def test_TS13_true_scale_and_hammer_values():
    """ Hammer plot = tcp_displacement of hammer_response_linear (F12 data); True-scale
    colour bar in mm, peak of the replay = peak of the response """
    state, tab, _ = make_tab()
    p, q = state.p, np.array(Q_REF)
    f, phi = modal_analysis(q, p)
    z = modal_damping(f, phi, p, "joint")
    df = tab.hammer_data
    t = df["t [s]"].to_numpy()
    alpha, _ = hammer_response_linear(q, p, [0.0, -1.0], t, z)
    u = tcp_jacobian(q, p) @ alpha
    assert df["tcp_x [mm]"].to_numpy() == pytest.approx(1e3 * u[0], abs=1e-9)
    assert df["tcp_y [mm]"].to_numpy() == pytest.approx(1e3 * u[1], abs=1e-9)
    tab.scale.value = "True scale"
    tab.mode.value = "Hammer replay"
    assert "mm" in tab.arm.colorbar.title
    assert tab.arm.frames["max"] == pytest.approx(1e3 * np.linalg.norm(u, axis=0).max(), rel=0.02)


def test_TS14_nonlinear_check():
    """ Exact non-linear simulation: small gap for a 1 N s blow, overlay filled """
    state, tab, _ = make_tab()
    tab._on_nonlinear(None)
    assert len(tab.nl_src.data["t"]) > 100
    assert "Max gap" in tab.nl_info.object


def test_TS15_drag_tap_probe_freeze():
    """ Dragging the TCP sets the pose by inverse kinematics; tap places a probe;
    freeze shows a second animated arm """
    state, tab, shared = make_tab()
    target = (0.5, 0.3)
    shared["elbow"].value = "elbow down"
    tab.arm.handle.data = {"x": [target[0]], "y": [target[1]]}
    assert tcp_position(state.q_array, state.p) == pytest.approx(target, abs=1e-9)
    assert state.q[1] > 0
    shared["elbow"].value = "elbow up"                       # flip branch, same TCP
    assert state.q[1] < 0
    assert tcp_position(state.q_array, state.p) == pytest.approx(target, abs=1e-9)
    B = tab.arm.frames["xy0"][40]                             # elbow
    tab._on_tap(Tap(model=tab.arm.fig, x=float(B[0]), y=float(B[1])))
    assert tab.arm.probe_index is not None and tab.h_probe.visible
    assert np.isfinite(tab.hammer_data["probe_x [mm]"]).all()
    tab._on_freeze(None)
    assert tab.cmp_box.visible and tab.cmp.frames is not None
    tab._tick()
    tab._on_unfreeze(None)
    assert not tab.cmp_box.visible


def test_TS16_unstable_arm_in_tab():
    """ Buckling arm: clear message, no exception; back to normal afterwards """
    state, tab, _ = make_tab()
    state.set_field("k1", 50.0)
    assert tab.message.visible and tab.arm.frames is None
    tab._tick()
    state.set_field("k1", 1e4)
    assert not tab.message.visible and tab.arm.frames is not None


# ----------------------------------------------------------------------------- tabs Configuration, Stiffness & mass

from n1.sweeps import sweep
from n1.metrics import tornado
from app.views.configuration import ConfigurationTab
from app.views.stiffness_mass import StiffnessMassTab, TORNADO_DEFAULT


def test_TS17_configuration_tab_values():
    """ Curves vs q2 = sweeps.sweep (F01 values at q2 = 0 and 90 deg); statistics and
    workspace map filled; family option; click on a curve sets q2 """
    state = AppState()
    tab = ConfigurationTab(state)
    tab.set_active(True)
    df = tab.data["f_vs_q2"]
    ref = sweep(set_A(), [np.radians([0.0, b]) for b in np.arange(-150, 151, 5.0)])
    assert df["f1"].to_numpy() == pytest.approx(ref["f1"].to_numpy(), rel=1e-12)
    row90 = df[df.q2_deg.round(6) == 90.0].iloc[0]
    assert [row90.f1, row90.f2] == pytest.approx([4.6023, 11.6057], rel=1e-4)
    row0 = df[df.q2_deg.round(6) == 0.0].iloc[0]
    assert [row0.f1, row0.f2] == pytest.approx([3.389, 38.850], rel=1e-3)
    assert len(tab.data["workspace_map"]) > 1000 and len(tab.stats.value) == 3
    assert tab.contours                                         # contour renderers created
    tab.family.value = "payloads"
    assert len(tab.fam_src.data["xs"]) == 10
    tab._on_tap_q2(Tap(model=tab.fig_f, x=45.0, y=5.0))
    assert np.degrees(state.q[1]) == pytest.approx(45.0)


def test_TS18_stiffness_mass_tab_values():
    """ Tornado = n1.tornado (F11 order), sensitivities table, map, cursors """
    state = AppState()
    tab = StiffnessMassTab(state)
    tab.set_active(True)
    ref = tornado(set_A(), np.array(Q_REF), TORNADO_DEFAULT, spread=0.2)
    assert tab.data["tornado"]["parameter"].tolist() == ref["parameter"].tolist()
    assert tab.data["tornado"]["f_low"].to_numpy() == pytest.approx(ref["f_low"].to_numpy())
    from app.style import FIELDS
    assert tab.fig_t.y_range.factors[-1] == FIELDS[ref["parameter"].iloc[0]].label   # largest on top
    assert len(tab.sens.value) == len(tab.data["sensitivities"]) > 10
    assert tab.contour is not None and len(tab.data["map_f1_k1_k2"]) == 1600
    ks = tab.data["f_vs_k_factor"]
    assert ks["f1 [Hz]"].iloc[20] == pytest.approx(4.6023, rel=1e-4)       # factor 1
    state.link_mass_factor = 0.8
    assert tab.cur_lm.location == 0.8


def test_TS19_hidden_tabs_do_not_compute():
    """ A hidden tab only marks itself dirty, and catches up when shown """
    state = AppState()
    tab = ConfigurationTab(state)
    state.set_field("k1", 2e4)
    assert "f_vs_q2" not in tab.data
    tab.set_active(True)
    assert tab.data["f_vs_q2"]["k1"].iloc[0] == 2e4


def test_TS20_unstable_in_analysis_tabs():
    """ Buckling arm: tabs keep working (NaN curves, no exception) """
    state = AppState()
    tabs = [ConfigurationTab(state), StiffnessMassTab(state)]
    for t in tabs:
        t.set_active(True)
    state.set_field("k1", 50.0)
    state.commit()
    assert "unstable" in tabs[0].note.object


# ----------------------------------------------------------------------------- tab TCP response

from n1.metrics import frf_tcp, frf_max_singular_value, operating_deflection
from app.views.tcp_response import TcpResponseTab, FRF_RANGE, FRF_POINTS


def test_TS21_frf_matches_n1():
    """ FRF data = frf_tcp on the F07 grid (0.2-80 Hz), largest singular value, phases;
    peaks annotated at f1, f2 """
    state = AppState(damping_model="modal")
    tab = TcpResponseTab(state)
    tab.set_active(True)
    df = tab.data["frf_tcp"]
    freqs = np.linspace(*FRF_RANGE, FRF_POINTS)
    H = frf_tcp(np.array(Q_REF), state.p, freqs, 0.02)
    assert df["max_sv [m/N]"].to_numpy() == pytest.approx(frf_max_singular_value(H), rel=1e-12)
    assert df["|H_xy| [m/N]"].to_numpy() == pytest.approx(np.abs(H[:, 0, 1]), rel=1e-12)
    assert df["phase_H_yy [deg]"].to_numpy() == pytest.approx(np.degrees(np.angle(H[:, 1, 1])))
    assert tab.peak_src.data["text"] == ["mode 1: 4.602 Hz", "mode 2: 11.606 Hz"]


def test_TS22_operating_deflection_view():
    """ ODS starts at f1; data = operating_deflection; frequency slider and play work """
    state = AppState(damping_model="modal")
    tab = TcpResponseTab(state)
    tab.set_active(True)
    assert tab.freq.value == pytest.approx(4.6023, rel=1e-4)
    tab.freq.value = 8.0
    alpha = operating_deflection(np.array(Q_REF), state.p, 8.0, [0.0, -1.0], 0.02)
    ods = tab.data["ods"].set_index("quantity")
    assert ods.loc["alpha1 [rad]", "real"] == pytest.approx(alpha[0].real, abs=1e-15)
    assert ods.loc["alpha2 [rad]", "imag"] == pytest.approx(alpha[1].imag, abs=1e-15)
    before = dict(tab.arm.segs.data)
    tab._tick()
    assert not np.allclose(before["x0"], tab.arm.segs.data["x0"])
    tab.scale.value = "True scale"
    assert "mm" in tab.arm.colorbar.title


def test_TS23_frozen_map_ellipses():
    """ Frozen FRF overlay, |H|max map, compliance ellipses (F08 poses + current) """
    state = AppState()
    tab = TcpResponseTab(state)
    tab.set_active(True)
    tab._on_freeze(None)
    state.set_field("m_P", 5.0)
    tab._on_freeze(None)
    assert len(tab.frozen_src.data["xs"]) == 2
    tab._on_clear(None)
    assert len(tab.frozen_src.data["xs"]) == 0
    assert tab.data["frf_map"].shape[0] > 10000
    ell = tab.data["compliance_ellipses"]
    assert len(ell) == 7
    row = ell.iloc[3]                                         # pose (0, 90 deg) of F08
    from n1.metrics import compliance_ellipse, static_compliance
    cmax, _, _ = compliance_ellipse(static_compliance(np.array(Q_REF), state.p))
    assert row["C_max [m/N]"] == pytest.approx(cmax)
    tab.f_max.value = 30.0
    assert tab.freq.end == 30.0 and tab.data["frf_tcp"]["f [Hz]"].iloc[-1] == 30.0


# ----------------------------------------------------------------------------- tab Motion

from n1.motion import point_to_point
from app.views.motion import MotionTab


def test_TS24_motion_matches_point_to_point():
    """ Run = point_to_point (F13 motion q2 30 -> 90 deg in 1 s, band 0.5 mm); replay frames,
    spectrum, modal split and f along the path filled """
    state = AppState()
    tab = MotionTab(state)
    tab.set_active(True)
    tab._on_run()
    r = point_to_point(state.p, np.radians([0, 30]), np.radians([0, 90]), 1.0, t_after=3.0, band=5e-4)
    assert tab.result.residual == pytest.approx(r.residual, rel=1e-9)
    assert tab.data["motion_time_history"]["dev_norm [m]"].to_numpy() == pytest.approx(
        np.linalg.norm(r.deviation, axis=0), abs=1e-12)
    for name in ("residual_spectrum", "residual_modal", "f_along_motion"):
        assert len(tab.data[name]) > 10
    assert tab.arm.frames["n"] > 100
    tab._tick()
    assert "T·f1 = 4.602" in tab.results.object


def test_TS25_residual_vs_duration_and_invalidation():
    """ Residual vs T sweep (format of residual_vs_duration); parameter change flagged """
    state = AppState()
    tab = MotionTab(state)
    tab.set_active(True)
    tab.n_T.value = 3
    tab._on_sweep(None)
    df = tab.data["residual_vs_duration"]
    assert list(df.columns) == ["T [s]", "f1_end [Hz]", "T*f1 [-]", "residual [m]", "settling_time [s]"]
    assert len(df) == 3
    tab._on_run()
    state.set_field("k2", 2e4)
    assert tab.status.alert_type == "warning"
