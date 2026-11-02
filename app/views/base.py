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

from .. import export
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
        self.data = DataStore()
        self._export = None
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

    def export_card(self, prefix, arm=None, title="Export"):
        if self._export is None:
            self._export = export_card(self.data, prefix, arm, title)
        return self._export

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


class DataStore(dict):
    """dict of the DataFrames a view plots; notifies listeners when an entry changes."""

    def __init__(self):
        super().__init__()
        self.listeners = []

    def _notify(self):
        for f in self.listeners:
            f()

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._notify()

    def pop(self, key, *default):
        out = super().pop(key, *default)
        self._notify()
        return out


def export_card(data, prefix, arm=None, title="Export"):
    """'Data (CSV)' and 'Figure' (matplotlib PNG / SVG / PDF via export.REGISTRY) for every view
    of a tab, plus the animation (GIF, MP4 when ffmpeg exists) if an ArmFigure is given."""
    w = pn.widgets
    select = w.Select(label="Figure / data", options=sorted(data), width=230)
    fmt = w.Select(label="Format", options=list(export.FORMATS), value="PNG", width=80)

    def csv():
        return export.csv_bytes(data[select.value]) if select.value in data else None

    def fig():
        if select.value not in data:
            return None
        return export.figure_bytes(select.value, data[select.value], fmt.value)
    csv_btn = w.FileDownload(callback=csv, label="Data (CSV)", filename=f"{prefix}.csv", width=130,
                             align="end", embed=False)
    fig_btn = w.FileDownload(callback=fig, label="Figure", filename=f"{prefix}.png", width=110,
                             align="end", embed=False)

    def sync(*_):
        names = sorted(data)
        if select.options != names:
            select.options = names
        if select.value not in names and names:
            select.value = names[0]
        name = select.value or prefix
        csv_btn.filename = f"{prefix}_{name}.csv"
        fig_btn.filename = f"{prefix}_{name}.{export.FORMATS[fmt.value]}"
        fig_btn.disabled = name in export.TABLES
        csv_btn.disabled = select.value is None
    data.listeners.append(sync)
    select.param.watch(sync, "value")
    fmt.param.watch(sync, "value")
    sync()
    items = [pn.Row(select, fmt, csv_btn, fig_btn)]
    if arm is not None:
        def reach():
            return arm.fig.x_range.end / 1.15

        def gif():
            return None if arm.frames is None else export.animation_gif(arm.frames, reach(), arm.fig.title.text)
        anim = [w.FileDownload(callback=gif, label="Animation (GIF)", filename=f"{prefix}_animation.gif",
                               width=160, embed=False)]
        if export.HAS_FFMPEG:
            def mp4():
                return None if arm.frames is None else export.animation_mp4(arm.frames, reach(),
                                                                           arm.fig.title.text)
            anim.append(w.FileDownload(callback=mp4, label="Animation (MP4)",
                                       filename=f"{prefix}_animation.mp4", width=160, embed=False))
        items.append(pn.Row(*anim))
    items.append(pn.pane.Markdown("Figures: matplotlib, thesis style (`app/export.py` registry). "
                                  "Each plot's toolbar also saves a PNG of the on-screen view.",
                                  styles={"font-size": "0.8em"}))
    return pn.Card(*items, title=title, collapsed=True, sizing_mode="stretch_width")
