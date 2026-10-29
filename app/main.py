"""N1 explorer: assembles the page, nothing else.
    panel serve app/main.py --show --autoreload
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 'app' importable from panel serve

import panel as pn

from app.state import AppState
from app.style import COLORS
from app.views.sidebar import sidebar
from app.views.status import status_bar
from app.views.arm import arm_tab
from app.views.configuration import configuration_tab
from app.views.stiffness_mass import stiffness_mass_tab
from app.views.tcp_response import tcp_response_tab
from app.views.motion import motion_tab

pn.extension("tabulator", notifications=True)


def build(state=None):
    state = state or AppState()
    side, shared = sidebar(state)
    views = [("Arm & modes", arm_tab(state, shared)), ("Configuration", configuration_tab(state)),
             ("Stiffness & mass", stiffness_mass_tab(state)), ("TCP response", tcp_response_tab(state)),
             ("Motion", motion_tab(state))]
    tabs = pn.Tabs(*views, dynamic=True, sizing_mode="stretch_both")

    def show(event):                     # only the visible tab computes
        for i, (_, view) in enumerate(views):
            view.set_active(i == event.new)
    tabs.param.watch(show, "active")
    for i, (_, view) in enumerate(views):
        view.set_active(i == tabs.active)
    template = pn.template.FastListTemplate(
        title="N1 explorer — planar 2-link arm with elastic joints",
        sidebar=[side], main=[status_bar(state), tabs], sidebar_width=380,
        accent=COLORS["accent"], header_background=COLORS["accent"])
    return template


if __name__.startswith("bokeh") or __name__ == "__main__":
    build().servable()
