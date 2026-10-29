"""Common machinery of the analysis tabs.

Three update levels (prompt par. 4, performance):
    update_live       every state change (cursors, current-point markers): < few ms
    update_heavy      curves; throttled to HEAVY_PERIOD while a slider moves, forced on release
    update_committed  maps and families; only on release / commit, with a loading indicator
A tab computes only while it is the visible tab; it catches up when shown again.
Each view stores the DataFrame it plots in self.data[name] (CSV export, matplotlib registry).
"""
import time

import numpy as np
import panel as pn
from bokeh.models import HoverTool, Span

from ..style import COLORS

HEAVY_PERIOD = 0.25     # s


def run_later(fn):
    """Run fn on the next server tick (so that a loading indicator set before is displayed);
    immediately outside a server session (tests, scripts)."""
    doc = pn.state.curdoc
    if doc is not None and doc.session_context is not None:
        doc.add_next_tick_callback(fn)
    else:
        fn()


def cursor(fig, color=None):
    """Vertical line marking the current value on a figure."""
    span = Span(location=0, dimension="height", line_color=color or COLORS["accent"],
                line_width=2, line_dash="dashed")
    fig.add_layout(span)
    return span


def hover(fig, renderers, tooltips):
    fig.add_tools(HoverTool(renderers=renderers, tooltips=tooltips))


def finite_or_none(x):
    return float(x) if np.isfinite(x) else None


class TabView(pn.viewable.Viewer):
    WATCH = ("p", "q", "damping_model", "zeta")

    def __init__(self, state, **params):
        super().__init__(**params)
        self.state = state
        self.active = False
        self._dirty = True
        self._last_heavy = 0.0
        self.data = {}
        state.param.watch(lambda e: self.refresh(), list(self.WATCH))
        state.param.watch(lambda e: self.refresh(force=True), "committed")

    # subclasses override
    def update_live(self):
        pass

    def update_heavy(self):
        pass

    def update_committed(self):
        pass

    def loading_panes(self):
        return []

    def set_active(self, active):
        self.active = active
        if active and self._dirty:
            self.refresh(force=True)

    def refresh(self, force=False):
        if not self.active:
            self._dirty = True
            return
        self._dirty = False
        self.update_live()
        now = time.perf_counter()
        if force or now - self._last_heavy > HEAVY_PERIOD:
            self._last_heavy = now
            self.update_heavy()
        if force:
            panes = self.loading_panes()
            for pane in panes:
                pane.loading = True

            def job():
                try:
                    self.update_committed()
                finally:
                    for pane in panes:
                        pane.loading = False
            run_later(job)


def run_chain(n, step, progress=None, done=None):
    """Run step(0) ... step(n - 1), one per server tick so that a progress bar (0-100) is
    displayed between steps; then done(). Synchronous outside a server session."""
    def job(i):
        if i >= n:
            if progress is not None:
                progress.visible = False
            if done is not None:
                done()
            return
        step(i)
        if progress is not None:
            progress.value = int(100 * (i + 1) / n)
        run_later(lambda: job(i + 1))
    if progress is not None:
        progress.value, progress.visible = 0, True
    run_later(lambda: job(0))
