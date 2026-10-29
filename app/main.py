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

pn.extension("tabulator", notifications=True)


def build(state=None):
    state = state or AppState()
    side, _shared = sidebar(state)
    tabs = pn.Tabs(("Arm & modes", pn.pane.Markdown("*Step 4: arm view, mode table, animation.*")),
                   dynamic=True, sizing_mode="stretch_both")
    template = pn.template.FastListTemplate(
        title="N1 explorer — planar 2-link arm with elastic joints",
        sidebar=[side], main=[status_bar(state), tabs], sidebar_width=380,
        accent=COLORS["accent"], header_background=COLORS["accent"])
    return template


if __name__.startswith("bokeh") or __name__ == "__main__":
    build().servable()
