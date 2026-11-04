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
# run_figure: same sweeps as main.py, same columns as its CSV files
# ---------------------------------------------------------------------------

Q2 = {"start": -150, "stop": 150, "num": 61}
SETTINGS = {
    "F1": {"q2": Q2, "m_P": [0, 4, 8, 12, 16]},
    "F3a": {"q2": [0, 90, 150]},
    "F4": {"mass_factor": {"start": 0.5, "stop": 1.2, "num": 15},
           "stiffness_factor": {"start": 0.8, "stop": 1.2, "num": 41}, "m_P": [0, 16], "mark_x": 0.8},
    "F5": {"q1": {"start": -90, "stop": 90, "num": 7}, "q2": {"start": 0, "stop": 150, "num": 6},
           "arms": [[-60, 90], [0, 30]]},
    "G1": {"q1": {"start": -90, "stop": 90, "num": 7}, "q2": 0,
           "stiffness_factor": {"start": 0.01, "stop": 10, "num": 7, "log": True}},
    "F6a": {"ratio": {"start": 0.05, "stop": 100, "num": 9, "log": True}, "m_P": [0, 16]},
    "F6b": {"k": {"start": 1e3, "stop": 1e6, "num": 7, "log": True}, "box": [6e3, 1e5]},
}


def column(table, name):
    i = table["columns"].index(name)
    return np.array([np.nan if r[i] is None else r[i] for r in table["rows"]], dtype=float)


def test_T10_run_figure_F1_same_table_as_sweep():
    """ F1: same columns and values as the sweep of main.py """
    out = call("run_figure", figure_id="F1", params="A", settings=SETTINGS["F1"])
    df = sweep(set_A(), q2=np.linspace(-150, 150, 61), m_P=[0, 4, 8, 12, 16])
    table = out["tables"]["main"]
    assert table["columns"] == list(df.columns)
    assert len(table["rows"]) == len(df)
    assert column(table, "f1") == pytest.approx(df["f1"].to_numpy())


def test_T11_unknown_figure():
    with pytest.raises(ValueError):
        api.run_figure("F99", "A", {})


def test_T12_F2a_law_is_one_joint_frequency():
    """ F2a: dashed line = one_joint_frequency(k1, J) over the inertia range of the data """
    from n1.modal import one_joint_frequency
    out = call("run_figure", figure_id="F2a", params="A", settings=SETTINGS["F1"])
    law = out["extras"]["laws"][0]
    assert law["k"] == set_A().k1
    assert law["f"] == pytest.approx(one_joint_frequency(law["k"], np.array(law["J"])))
    M11 = column(out["tables"]["main"], "M11")
    assert law["J"][0] < M11.min() and law["J"][-1] > M11.max()


def test_T13_F2b_axes_and_bounds():
    """ F2b: x = f_el / f_sh, y = f1 / min(f_sh, f_el), lower line = dunkerley_bound """
    from n1.modal import dunkerley_bound
    out = call("run_figure", figure_id="F2b", params="A", settings=SETTINGS["F1"])
    t, ex = out["tables"]["main"], out["extras"]
    f_sh, f_el, f1 = column(t, "f_sh"), column(t, "f_el"), column(t, "f1")
    assert ex["x"] == pytest.approx(f_el / f_sh)
    assert ex["y"] == pytest.approx(f1 / np.minimum(f_sh, f_el))
    assert ex["lower"] == pytest.approx(dunkerley_bound(np.array(ex["x_line"])))


def test_T14_F4_relative_frequency_and_reading():
    """ F4: f1 / f1 nominal per payload; reading at mass factor 0.8: x0.80 without payload,
    x0.96 with 16 kg (the values of the figure in the thesis notes) """
    from n1.sweeps import relative_to
    out = call("run_figure", figure_id="F4", params="A", settings=SETTINGS["F4"])
    df = sweep(set_A(), mass_factor=np.linspace(0.5, 1.2, 15),
               stiffness_factor=np.linspace(0.8, 1.2, 41), m_P=[0, 16])
    rel = relative_to(df, "f1", {"mass_factor": 1.0, "stiffness_factor": 1.0}, by="m_P")
    assert out["extras"]["relative"] == pytest.approx(rel.to_numpy())
    readings = [panel["reading"] for panel in out["extras"]["panels"]]
    assert readings == pytest.approx([0.80, 0.96], abs=0.005)


def test_T15_F5_grid_and_arms():
    """ F5: map grid in (q1, q2) carried to the TCP plane; one drawn arm per pose """
    out = call("run_figure", figure_id="F5", params="A", settings=SETTINGS["F5"])
    grid = out["extras"]["grid"]
    assert len(grid["a"]) == 7 and len(grid["b"]) == 6
    assert np.array(grid["x"]).shape == (6, 7)
    p = set_A()
    q = np.radians([grid["a"][2], grid["b"][3]])
    assert [grid["x"][3][2], grid["y"][3][2]] == pytest.approx(joint_positions(q, p)[2])
    assert len(out["tables"]["arms"]["rows"]) == 2 and len(out["extras"]["shapes"]) == 2


def test_T16_G1_ratio_as_main():
    """ G1: f1 with gravity / f1 without gravity, row by row, as in main.py """
    out = call("run_figure", figure_id="G1", params="A", settings=SETTINGS["G1"])
    grid = dict(q1=np.linspace(-90, 90, 7), q2=0.0, stiffness_factor=np.geomspace(0.01, 10, 7))
    df_g, df_0 = sweep(set_A(), **grid), sweep(set_A(g=0.0), **grid)
    ratio = column(out["tables"]["main"], "f1_gravity_ratio")
    assert ratio == pytest.approx((df_g["f1"] / df_0["f1"]).to_numpy(), nan_ok=True)


def test_T17_F6a_F6b():
    """ F6a: k2 = k1 x ratio; F6b: square (k1, k2) grid, levels inside the data range """
    out = call("run_figure", figure_id="F6a", params="A", settings=SETTINGS["F6a"])
    assert np.unique(np.round(out["extras"]["ratio"], 9)) == pytest.approx(np.geomspace(0.05, 100, 9))
    out = call("run_figure", figure_id="F6b", params="A", settings=SETTINGS["F6b"])
    f1 = column(out["tables"]["main"], "f1")
    assert all(f1.min() < v < f1.max() for v in out["extras"]["levels"])
    assert out["extras"]["nominal"] == [set_A().k1, set_A().k2]


def test_T18_estimate_cost_and_cache():
    """ Points of the sweeps; a sweep already computed costs nothing """
    api._SWEEPS.clear()
    first = call("estimate_cost", figure_id="F3a", params="A", settings=SETTINGS["F3a"])
    assert first["points"] == 3 and first["points_to_compute"] == 3
    call("run_figure", figure_id="F3a", params="A", settings=SETTINGS["F3a"])
    again = call("estimate_cost", figure_id="F3a", params="A", settings=SETTINGS["F3a"])
    assert again["points_to_compute"] == 0 and again["seconds"] == 0
    g1 = call("estimate_cost", figure_id="G1", params="A", settings=SETTINGS["G1"])
    assert g1["points"] == 2 * 7 * 7                          # with and without gravity


# ---------------------------------------------------------------------------
# Custom figures
# ---------------------------------------------------------------------------

def test_T19_custom_curve_and_map():
    """ C1: sweep of one parameter (+ a family); C2: map over two parameters """
    s1 = {"x": {"name": "k2", "start": 5e3, "stop": 5e4, "num": 5, "log": True},
          "by": {"name": "m_P", "values": [0, 16]}, "columns": ["f1", "f2"]}
    out = call("run_figure", figure_id="C1", params="A", settings=s1)
    df = sweep(set_A(), k2=np.geomspace(5e3, 5e4, 5), m_P=[0, 16])
    assert column(out["tables"]["main"], "f1") == pytest.approx(df["f1"].to_numpy())
    assert out["extras"]["x"] == "k2" and out["extras"]["by"] == "m_P"
    s2 = {"x": {"name": "q1", "start": -90, "stop": 90, "num": 5},
          "y": {"name": "q2", "start": 0, "stop": 150, "num": 4}, "z": "f1"}
    out = call("run_figure", figure_id="C2", params="A", settings=s2)
    assert np.array(out["extras"]["grid"]["z"]).shape == (4, 5)
    with pytest.raises(ValueError):
        api.run_figure("C1", "A", {**s1, "columns": ["nope"]})
    options = call("custom_options")
    assert "k1" in options["params"] and "f1" in options["columns"]


# ---------------------------------------------------------------------------
# Verification (path A), one simulation per request
# ---------------------------------------------------------------------------

def test_T20_verification_plans():
    """ Full grids = verification.py (117, 30, 30 simulations); quick grids smaller """
    counts = {(k, g): len(call("verification_plan", kind=k, grid=g)["tasks"])
              for k in ("V1", "V2", "V3") for g in ("quick", "full")}
    assert counts == {("V1", "quick"): 13, ("V1", "full"): 117, ("V2", "quick"): 10,
                      ("V2", "full"): 30, ("V3", "quick"): 6, ("V3", "full"): 30}
    tasks = call("verification_plan", kind="V1", grid="full")["tasks"]
    assert tasks[:2] == [{"q1": -45.0, "q2": -150.0, "m_P": 0.0}, {"q1": -45.0, "q2": -150.0, "m_P": 8.0}]


def test_T21_verification_points_as_verification_py():
    """ One simulation of V1 and V2: same numbers as the code of verification.py """
    from n1.modal import tcp_mode_shape
    from n1.simulate import nonlinear_frequencies
    row = call("verification_point", kind="V1", params="A", task={"q1": 0.0, "q2": 90.0, "m_P": 16.0})
    assert row["f1_fft"] == pytest.approx(row["f1"], rel=1e-5)
    assert row["f1"] == pytest.approx(4.6023, abs=1e-4)
    row = call("verification_point", kind="V2", params="A", task={"q2": 150, "m_P": 16, "amplitude_mm": 30})
    arm, q = set_A(m_P=16), np.radians([0.0, 150])
    f, phi = modal_analysis(q, arm)
    U1 = np.linalg.norm(tcp_mode_shape(q, phi, arm)[:, 0])
    fA = nonlinear_frequencies(q, arm, alpha0=30e-3 / U1 * phi[:, 0], n_modes=1)[0]
    assert row == {"config": "q2 = 150 deg, 16 kg", "amplitude_mm": 30, "error_f1": pytest.approx(abs(fA / f[0] - 1))}


def test_T22_verification_table_V3():
    """ error_max = worst of the two modes; real-speed band from the lowest omega_1 """
    rows = [{"config": "a", "speed_ratio": 0.1, "omega_1": 20.0, "error_f1": 1e-3, "error_f2": 2e-3},
            {"config": "b", "speed_ratio": 0.1, "omega_1": 50.0, "error_f1": 3e-4, "error_f2": 1e-4}]
    out = call("verification_table", kind="V3", params="A", rows=rows)
    assert column(out["tables"]["main"], "error_max") == pytest.approx([2e-3, 3e-4])
    assert out["extras"]["band"] == pytest.approx([0.02, np.radians(120) / 20.0])


# ---------------------------------------------------------------------------
# CSV export / load, thesis figure
# ---------------------------------------------------------------------------

def test_T23_csv_export_and_load_round_trip():
    """ Exported CSV (with its comment lines) loads back into the same table """
    out = call("run_figure", figure_id="F1", params="A", settings=SETTINGS["F1"])
    text = call("export_csv", figure_id="F1", question="q?", table=out["tables"]["main"], meta=out["meta"])
    assert text.startswith("# N1 Arm Explorer export")
    back = call("load_results", figure_id="F1", csv_text=text, params="A", settings=SETTINGS["F1"])
    assert back["tables"]["main"]["columns"] == out["tables"]["main"]["columns"]
    assert column(back["tables"]["main"], "f1") == pytest.approx(column(out["tables"]["main"], "f1"))
    with pytest.raises(ValueError, match="lacks the column"):
        api.load_results("F4", text, "A", {})


def test_T24_thesis_figure_identical_to_plots():
    """ PNG of thesis_figure = PNG of the same n1.plots call (as main.py) """
    import base64, io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from n1 import plots
    out = call("run_figure", figure_id="F1", params="A", settings=SETTINGS["F1"])
    png = base64.b64decode(call("thesis_figure", figure_id="F1", tables=out["tables"], params="A",
                                settings=SETTINGS["F1"], fmt="png")["base64"])
    plots.use_style()
    df = sweep(set_A(), q2=np.linspace(-150, 150, 61), m_P=[0, 4, 8, 12, 16])
    fig = plots.lines(df, "q2_deg", ["f1", "f2"], by="m_P", ylabel="natural frequency [Hz]")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    assert png == buffer.getvalue()
