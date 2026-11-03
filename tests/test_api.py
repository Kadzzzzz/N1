""" Unit tests for web/api.py (the JSON layer used by the browser interface)
Each function is checked against a direct call to n1, through handle() as the worker uses it
"""

import json

import numpy as np
import pytest

from n1.params import set_A, set_B, ArmParams
from n1.model import joint_positions, static_deflection
from n1.modal import (modal_analysis, strain_energy_share, kinetic_energy_share,
                      static_compliance, compliance_ellipse)
from n1.kinematics import arm_shape, point_on_link
from n1.sweeps import sweep
from web import api


def call(fn, **args):
    """Same path as the browser: JSON request -> handle -> JSON answer."""
    return json.loads(api.handle(json.dumps({"fn": fn, "args": args})))


def deg(*angles):
    return np.radians(angles)


F1_SETTINGS = {"q2": {"start": -150, "stop": 150, "num": 61}, "m_P": [0, 4, 8, 12, 16]}


# ---------------------------------------------------------------------------
# presets, field_specs
# ---------------------------------------------------------------------------

def test_T1_presets():
    """ Every preset of n1, with the same parameters """
    out = call("presets")
    assert set(out) == {"A", "B"}
    assert out["A"]["params"] == set_A().to_dict()
    assert out["B"]["params"] == set_B().to_dict()
    assert out["A"]["label"] == set_A().name


def test_T2_field_specs_cover_every_field():
    """ One spec per ArmParams field (except name), default = preset A """
    specs = call("field_specs")
    names = [s["name"] for s in specs]
    assert sorted(names) == sorted(set(ArmParams.field_names()) - {"name"})
    p = set_A().to_dict()
    for s in specs:
        assert s["default"] == pytest.approx(p[s["name"]])
        assert s["min"] <= s["max"]
    assert {s["name"] for s in specs if s["log"]} == {"k1", "k2"}


# ---------------------------------------------------------------------------
# check_arm
# ---------------------------------------------------------------------------

def test_T3_check_arm_valid():
    """ Valid arm: summary = ArmParams properties """
    p = set_A()
    out = call("check_arm", params=p.to_dict())
    assert out["ok"]
    assert out["params"] == p.to_dict()
    a1, a2, a3 = p.inertia_coeffs
    assert (out["summary"]["a1"], out["summary"]["a2"], out["summary"]["a3"]) == \
        pytest.approx((a1, a2, a3))
    assert out["summary"]["total_moving_mass"] == pytest.approx(p.total_moving_mass)


def test_T4_check_arm_invalid_messages_per_field():
    """ Invalid fields: the ArmParams message, attached to each field """
    params = set_A().to_dict() | {"k1": -1.0, "m2": 0.0}
    out = call("check_arm", params=params)
    assert not out["ok"]
    assert set(out["errors"]) == {"k1", "m2"}
    assert "k1 must be strictly positive" in out["errors"]["k1"]


def test_T5_check_arm_ignores_unknown_keys():
    """ A saved arm file with an extra key still loads; a missing optional field gets its default """
    params = set_A().to_dict() | {"comment": "x"}
    del params["d1"]
    out = call("check_arm", params=params)
    assert out["ok"]
    assert out["params"]["d1"] == 0.0


# ---------------------------------------------------------------------------
# pose_state, mode_frames
# ---------------------------------------------------------------------------

def test_T6_pose_state_reference_frequencies():
    """ Preset A, q = (0, 90 deg): f1 = 4.6023 Hz, f2 = 11.6057 Hz (as main.py) """
    out = call("pose_state", params="A", q1_deg=0, q2_deg=90)
    assert out["stable"]
    assert out["f"] == pytest.approx([4.6023, 11.6057], abs=1e-4)


def test_T7_pose_state_matches_n1():
    """ Every quantity of pose_state against the n1 function that computes it """
    p, q = set_A(), deg(20, 120)
    out = call("pose_state", params=p.to_dict(), q1_deg=20, q2_deg=120, exaggeration=10.0)
    f, phi = modal_analysis(q, p)
    dq = static_deflection(q, p)
    assert np.array(out["positions"]) == pytest.approx(joint_positions(q, p))
    assert np.array(out["rigid_positions"]) == pytest.approx(joint_positions(q - dq, p))
    assert np.array(out["commanded_positions"]) == pytest.approx(joint_positions(q - 10 * dq, p))
    assert out["com"][0] == pytest.approx(point_on_link(q, p, 1, p.lc1))
    assert out["lengths"] == pytest.approx([p.l1, p.l2])
    assert out["deflection_deg"] == pytest.approx(np.degrees(dq))
    assert out["f"] == pytest.approx(f)
    assert np.array(out["phi"]) == pytest.approx(phi)
    assert np.array(out["strain_share"]) == pytest.approx(strain_energy_share(phi, p))
    kin = kinetic_energy_share(q, phi, p)
    assert out["kinetic_share"]["payload"] == pytest.approx(kin["payload"])
    c_max, c_min, angle = compliance_ellipse(static_compliance(q, p))
    assert out["compliance"]["C_max"] == pytest.approx(c_max)
    assert out["compliance"]["angle_deg"] == pytest.approx(np.degrees(angle))


def test_T8_pose_state_buckling():
    """ Very soft joints, arm pointing up: no stable equilibrium, no crash """
    out = call("pose_state", params=set_A(k1=10.0, k2=10.0).to_dict(), q1_deg=80, q2_deg=0)
    assert out["stable"] is False
    assert "f" not in out
    assert len(out["positions"]) == 3


def test_T9_mode_frames():
    """ One period, starts at rest, quarter period = rest + displacement of arm_shape for a
    largest joint swing equal to the amplitude """
    p, q = set_A(), deg(0, 90)
    out = call("mode_frames", params="A", q1_deg=0, q2_deg=90, mode=2, amplitude_deg=5.0,
               n_frames=8, n_per_link=11)
    f, phi = modal_analysis(q, p)
    shape = phi[:, 1] / np.max(np.abs(phi[:, 1]))
    geom = arm_shape(q, p, np.radians(5.0) * shape, n=11)
    assert len(out["frames"]) == 8
    assert out["period"] == pytest.approx(1 / f[1])
    assert np.array(out["rest"]) == pytest.approx(geom["xy"])
    assert np.array(out["frames"][0]) == pytest.approx(geom["xy"])
    assert np.array(out["frames"][2]) == pytest.approx(geom["xy"] + geom["disp"])   # sin = 1
    magnitude = np.linalg.norm(geom["disp"], axis=1)
    assert out["max_displacement"] == pytest.approx(magnitude.max())
    assert out["magnitude"] == pytest.approx(magnitude / magnitude.max())


def test_T9b_mode_frames_buckling():
    out = call("mode_frames", params=set_A(k1=10.0, k2=10.0).to_dict(), q1_deg=80, q2_deg=0,
               mode=1, amplitude_deg=5.0)
    assert out["frames"] == []


def test_T9c_pose_from_tcp():
    """ Inverse kinematics: the TCP of the returned pose is the requested point """
    p = set_A()
    target = (0.5, 0.3)
    for elbow_up in (True, False):
        out = call("pose_from_tcp", params="A", x=target[0], y=target[1], elbow_up=elbow_up)
        assert out["reachable"]
        q = np.radians(out["q_deg"])
        assert joint_positions(q, p)[2] == pytest.approx(target)
        assert (q[1] <= 0) == elbow_up
    assert not call("pose_from_tcp", params="A", x=5.0, y=0.0, elbow_up=True)["reachable"]


def test_T9d_cache():
    """ Same arm and pose twice: second answer from the cache, identical """
    api._pose_state.cache_clear()
    first = call("pose_state", params="A", q1_deg=10, q2_deg=45)
    second = call("pose_state", params=set_A().to_dict(), q1_deg=10, q2_deg=45)
    assert first == second
    assert api._pose_state.cache_info().hits == 1


# ---------------------------------------------------------------------------
# run_figure
# ---------------------------------------------------------------------------

def test_T10_run_figure_F1_same_table_as_sweep():
    """ F1: same columns and values as the sweep of main.py """
    out = call("run_figure", figure_id="F1", params="A", settings=F1_SETTINGS)
    df = sweep(set_A(), q2=np.linspace(-150, 150, 61), m_P=[0, 4, 8, 12, 16])
    assert out["columns"] == list(df.columns)
    assert len(out["rows"]) == len(df)
    i = out["columns"].index("f1")
    assert [r[i] for r in out["rows"]] == pytest.approx(df["f1"].to_list())


def test_T11_unknown_figure():
    with pytest.raises(ValueError):
        api.run_figure("F99", "A", {})
