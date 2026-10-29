"""Left sidebar: parameter editor ('Arm parameters', prompt par. 5.2) and pose
('Configuration', par. 5.3). Every widget writes to the AppState and follows it back."""
import io

import numpy as np
import panel as pn

from n1.presets import PRESETS
from n1.dynamics import tcp_position
from n1.kinematics import inverse_kinematics

from .. import compute
from ..style import (FIELDS, SECTIONS, COLORS, ZETA_RANGE_PCT, ZETA2_WARNING, Q1_RANGE_DEG,
                     Q2_RANGE_DEG, LINK_MASS_RANGE, LINK_MASS_MARKERS, slider_range, label)


class FieldEditor:
    """Numeric input + slider (log10 for the stiffnesses) + reset for one ArmParams field.
    Invalid input: the ValueError message is shown under the field, the state keeps the last
    valid parameters."""

    def __init__(self, state, name, with_slider=True):
        self.state, self.name = state, name
        self._syncing = False
        value = getattr(state.base, name)
        self.input = pn.widgets.FloatInput(label=label(name), value=value, sizing_mode="stretch_width")
        self.reset = pn.widgets.Button(label="↺", width=36, align="end", color="light",
                                       description="Back to the preset value")
        self.error = pn.pane.Alert("", alert_type="danger", visible=False, margin=(0, 5))
        self.slider = None
        self.log = False
        rng = slider_range(name, state.reference) if with_slider else None
        if rng is not None:
            start, end, self.log = rng
            self.slider = pn.widgets.FloatSlider(start=start, end=end, step=(end - start) / 300,
                                                 value=self._to_slider(value), show_value=False,
                                                 sizing_mode="stretch_width", margin=(0, 10))
            self.slider.param.watch(self._on_slider, "value")
            self.slider.param.watch(lambda e: state.commit(), "value_throttled")
        self.input.param.watch(self._on_input, "value")
        self.reset.on_click(self._on_reset)
        state.param.watch(self._on_state, "base")
        state.param.watch(self._on_preset, "preset")
        items = [pn.Row(self.input, self.reset, sizing_mode="stretch_width")]
        if self.slider is not None:
            items.append(self.slider)
        self.panel = pn.Column(*items, self.error, sizing_mode="stretch_width", margin=(0, 0, 6, 0))

    def _to_slider(self, value):
        if not self.log:
            return value
        return float(np.log10(value)) if value > 0 else self.slider.start

    def _from_slider(self, x):
        return float(10 ** x) if self.log else x

    def _show_error(self, message):
        self.error.object = message
        self.error.visible = bool(message)

    def _set_widgets(self, value):
        self._syncing = True
        try:
            self.input.value = value
            if self.slider is not None:
                x = self._to_slider(value)
                if not self.log:
                    self.slider.end = max(self.slider.end, x)
                self.slider.value = min(max(x, self.slider.start), self.slider.end)
        finally:
            self._syncing = False

    def _on_slider(self, event):
        if self._syncing:
            return
        value = self._from_slider(event.new)
        self._show_error(self.state.set_field(self.name, value, commit=False))
        self._syncing = True
        self.input.value = value
        self._syncing = False

    def _on_input(self, event):
        if self._syncing:
            return
        message = self.state.set_field(self.name, event.new)
        self._show_error(message)
        if not message:
            self._set_widgets(event.new)

    def _on_reset(self, _):
        self._show_error(self.state.set_field(self.name, getattr(self.state.reference, self.name)))

    def _on_state(self, event):
        value = getattr(event.new, self.name)
        if value != self.input.value:
            self._set_widgets(value)
            self._show_error("")

    def _on_preset(self, _):
        if self.slider is not None and not self.log:
            start, end, _ = slider_range(self.name, self.state.reference)
            self.slider.param.update(start=start, end=end, step=(end - start) / 300)
            self._set_widgets(getattr(self.state.base, self.name))


# ----------------------------------------------------------------------------- sections

def _file_section(state):
    preset = pn.widgets.Select(label="Parameter set", options=list(PRESETS), value=state.preset)
    preset.param.watch(lambda e: state.load_preset(e.new), "value")
    state.param.watch(lambda e: setattr(preset, "value", e.new), "preset")
    name = pn.pane.Markdown(margin=(0, 10))

    def show_name(*_):
        modified = state.base != state.reference
        name.object = f"*{state.reference.name}*" + (" — **modified**" if modified else "")
    state.param.watch(show_name, "base")
    show_name()

    save = pn.widgets.FileDownload(callback=lambda: io.BytesIO(state.to_json().encode()),
                                   filename="n1_parameters.json", label="Save JSON",
                                   color="default", sizing_mode="stretch_width")
    upload = pn.widgets.FileInput(accept=".json", sizing_mode="stretch_width")
    message = pn.pane.Alert("", alert_type="danger", visible=False)

    def load(event):
        if not event.new:
            return
        try:
            state.load_json(event.new.decode())
            message.visible = False
        except (ValueError, UnicodeDecodeError) as e:
            message.object, message.visible = f"Load failed: {e}", True
    upload.param.watch(load, "value")
    return pn.Column(preset, name, save, pn.pane.Markdown("Load JSON:", margin=(0, 10)), upload,
                     message, sizing_mode="stretch_width")


def _gravity_switch(state):
    switch = pn.widgets.Switch(value=state.base.g > 0, align="center")

    def toggle(event):
        if event.new != (state.base.g > 0):
            state.set_field("g", state.reference.g if event.new else 0.0)
    switch.param.watch(toggle, "value")
    state.param.watch(lambda e: setattr(switch, "value", e.new.g > 0), "base")
    return pn.Row(pn.pane.Markdown("Gravity on / off", margin=(0, 10)), switch)


def _damping_section(state):
    model = pn.widgets.RadioButtonGroup(options=["joint", "modal", "manual"],
                                        value=state.damping_model, color="default",
                                        sizing_mode="stretch_width")
    model.param.watch(lambda e: setattr(state, "damping_model", e.new), "value")
    zeta = pn.widgets.FloatSlider(label="ζ [%]", start=ZETA_RANGE_PCT[0], end=ZETA_RANGE_PCT[1],
                                  step=0.05, value=100 * state.zeta, sizing_mode="stretch_width")
    zeta.param.watch(lambda e: setattr(state, "zeta", e.new / 100), "value")
    zeta.param.watch(lambda e: state.commit(), "value_throttled")
    q1_ref = pn.widgets.FloatInput(label="q1_ref [deg]", value=float(np.degrees(state.q_ref[0])), width=110)
    q2_ref = pn.widgets.FloatInput(label="q2_ref [deg]", value=float(np.degrees(state.q_ref[1])), width=110)

    def set_ref(*_):
        state.q_ref = (float(np.radians(q1_ref.value or 0.0)), float(np.radians(q2_ref.value or 0.0)))
        state.commit()
    q1_ref.param.watch(set_ref, "value")
    q2_ref.param.watch(set_ref, "value")
    use_pose = pn.widgets.Button(label="Use current pose", sizing_mode="stretch_width")

    def use_current(_):
        q1_ref.value, q2_ref.value = (float(np.degrees(x)) for x in state.q)
    use_pose.on_click(use_current)
    ref_row = pn.Row(q1_ref, q2_ref)
    d_editors = [FieldEditor(state, "d1", with_slider=False), FieldEditor(state, "d2", with_slider=False)]
    manual = pn.Column(*(e.panel for e in d_editors), sizing_mode="stretch_width")
    help_text = pn.pane.Markdown(margin=(0, 10))
    readout = pn.pane.HTML(margin=(0, 10), sizing_mode="stretch_width")

    def refresh(*_):
        m = state.damping_model
        zeta.visible = m != "manual"
        ref_row.visible = use_pose.visible = m != "manual"
        manual.visible = m == "manual"
        help_text.object = {
            "joint": "Joint dampers d_i = 2ζ k_i / ω₁(q_ref) (`with_joint_damping`): "
                     "ζ is met by mode 1 at q_ref.",
            "modal": "Same ζ for every mode (linear responses). The non-linear simulation "
                     "uses the joint dampers computed as in *joint*.",
            "manual": "d1, d2 entered directly; ζ_r follow from them."}[m]
        p = state.p
        lines = [f"d1 = {p.d1:.4g} N·m·s/rad, d2 = {p.d2:.4g} N·m·s/rad"]
        try:
            z = compute.zetas(p, compute.key(state.q), m, state.zeta)
            lines.append(f"current pose: ζ1 = {100 * z[0]:.2f} %, ζ2 = {100 * z[1]:.2f} %")
            if z[1] > ZETA2_WARNING:
                lines.append(f"<span style='color:{COLORS['warn']}'>⚠ ζ2 &gt; "
                             f"{100 * ZETA2_WARNING:.0f} %: the joint model over-damps mode 2</span>")
        except RuntimeError:
            lines.append(f"<span style='color:{COLORS['bad']}'>unstable pose: no modal damping</span>")
        if state.damping_error:
            lines.append(f"<span style='color:{COLORS['bad']}'>{state.damping_error}</span>")
        readout.object = "<br>".join(lines)
    state.param.watch(refresh, ["p", "q", "damping_model", "zeta", "damping_error"])
    refresh()
    return pn.Column(model, zeta, help_text, ref_row, use_pose, manual, readout,
                     sizing_mode="stretch_width")


def _link_mass_section(state):
    slider = pn.widgets.FloatSlider(label="Link mass factor [×]", start=LINK_MASS_RANGE[0],
                                    end=LINK_MASS_RANGE[1], step=0.01, value=state.link_mass_factor,
                                    sizing_mode="stretch_width")
    slider.param.watch(lambda e: setattr(state, "link_mass_factor", e.new), "value")
    slider.param.watch(lambda e: state.commit(), "value_throttled")
    state.param.watch(lambda e: setattr(slider, "value", e.new), "link_mass_factor")
    buttons = []
    for value, name in LINK_MASS_MARKERS + [(1.0, "nominal")]:
        b = pn.widgets.Button(label=f"×{value:g} {name}", color="light", margin=(2, 5),
                              sizing_mode="stretch_width")
        b.on_click(lambda _, v=value: (setattr(state, "link_mass_factor", v), state.commit()))
        buttons.append(b)
    note = pn.pane.Markdown("Scales m1, Ic1, m2, Ic2 together (`scale_link_mass`); "
                            "the fields above show the unscaled values.", margin=(0, 10))
    return pn.Column(slider, *buttons, note, sizing_mode="stretch_width")


def _derived_section(state):
    table = pn.pane.HTML(sizing_mode="stretch_width")

    def refresh(*_):
        rows = "".join(f"<tr><td>{k}</td><td style='text-align:right'>{v:.4g}</td></tr>"
                       for k, v in compute.derived(state.p).items())
        table.object = f"<table style='width:100%;font-size:0.9em'>{rows}</table>"
    state.param.watch(refresh, "p")
    refresh()
    return table


def _pose_section(state):
    q1 = pn.widgets.EditableFloatSlider(label="q1 shoulder [deg]", start=Q1_RANGE_DEG[0],
                                        end=Q1_RANGE_DEG[1], step=0.5, fixed_start=-360,
                                        fixed_end=360, value=float(np.degrees(state.q[0])),
                                        sizing_mode="stretch_width")
    q2 = pn.widgets.EditableFloatSlider(label="q2 elbow, relative [deg]", start=Q2_RANGE_DEG[0],
                                        end=Q2_RANGE_DEG[1], step=0.5, fixed_start=-180,
                                        fixed_end=180, value=float(np.degrees(state.q[1])),
                                        sizing_mode="stretch_width")
    syncing = [False]

    def on_slider(event):
        if not syncing[0]:
            state.set_pose(np.radians([q1.value, q2.value]), commit=False)
    for w in (q1, q2):
        w.param.watch(on_slider, "value")
        w.param.watch(lambda e: state.commit(), "value_throttled")

    def on_state(event):
        syncing[0] = True
        q1.value, q2.value = (round(float(np.degrees(x)), 6) for x in event.new)
        syncing[0] = False
    state.param.watch(on_state, "q")
    elbow = pn.widgets.RadioButtonGroup(options=["elbow up", "elbow down"],
                                        value="elbow up" if state.q[1] < 0 else "elbow down",
                                        color="default", sizing_mode="stretch_width",
                                        description="Elbow branch (up: q2 < 0). Switching keeps the TCP.")

    def flip_branch(event):
        if syncing[0]:
            return
        want_up = event.new == "elbow up"
        if (state.q[1] < 0) != want_up and state.q[1] != 0.0:
            q, _ = inverse_kinematics(tcp_position(state.q_array, state.p), state.p, elbow_up=want_up)
            state.set_pose(q)
    elbow.param.watch(flip_branch, "value")

    def follow_branch(event):
        if event.new[1] != 0.0:
            syncing[0] = True
            elbow.value = "elbow up" if event.new[1] < 0 else "elbow down"
            syncing[0] = False
    state.param.watch(follow_branch, "q")
    tcp = pn.pane.Markdown(margin=(0, 10))

    def show_tcp(*_):
        x, y = tcp_position(state.q_array, state.p)
        tcp.object = f"TCP: x = {1e3 * x:.1f} mm, y = {1e3 * y:.1f} mm"
    state.param.watch(show_tcp, ["q", "p"])
    show_tcp()
    payload = FieldEditor(state, "m_P")
    return pn.Column(q1, q2, tcp, elbow, payload.panel, sizing_mode="stretch_width"), elbow


def sidebar(state):
    """Returns (sidebar column, widgets other views need: {'elbow': RadioButtonGroup})."""
    pose, elbow = _pose_section(state)
    cards = [pn.Card(_file_section(state), title="Parameter set", collapsed=False),
             pn.Card(pose, title="Configuration", collapsed=False)]
    for section, names in SECTIONS.items():
        items = [FieldEditor(state, n).panel for n in names]
        if section == "Joints":
            items.append(pn.pane.Markdown("**Damping**", margin=(5, 10, 0, 10)))
            items.append(_damping_section(state))
        if section == "Environment":
            items.insert(0, _gravity_switch(state))
        cards.append(pn.Card(*items, title=section, collapsed=section not in ("Joints",),
                             sizing_mode="stretch_width"))
    cards.append(pn.Card(_link_mass_section(state), title="Link mass factor", collapsed=True))
    cards.append(pn.Card(_derived_section(state), title="Derived quantities", collapsed=True))
    for c in cards:
        c.sizing_mode = "stretch_width"
    return pn.Column(*cards, sizing_mode="stretch_width"), {"elbow": elbow}
