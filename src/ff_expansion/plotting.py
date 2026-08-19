"""matplotlib charts for expansion analysis.

Colors come from a validated categorical palette used in its documented slot
order (blue, orange, aqua, yellow) — the order is the colorblind-safety
mechanism, so slots are assigned by role and never cycled. Every chart is
theme-aware: pass ``theme=DARK`` for the dark-surface steps of the same hues.

Each plotting function returns the :class:`~matplotlib.axes.Axes` it drew on, so
notebooks can annotate further. The DataFrames in
:mod:`ff_expansion.reporting` are the table view of every chart here.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .baselines import Baselines
from .pipeline import ScenarioOutcome
from .reporting import (
    compare_scenarios,
    grid_frame,
    losses_frame,
    team_value_frame,
)
from .teams import TeamValuation

__all__ = [
    "DARK",
    "LIGHT",
    "VizTheme",
    "expansion_dashboard",
    "plot_bench_tier_comparison",
    "plot_expansion_vs_existing",
    "plot_free_agent_bench_comparison",
    "plot_league_landscape",
    "plot_losses",
    "plot_positional_starter_values",
    "plot_scenario_comparison",
    "plot_scenario_grid",
    "plot_starter_bench_baselines",
    "plot_starter_bench_values",
    "plot_team_values",
    "plot_value_lost",
    "plot_value_with_extras",
    "save_figure",
]


@dataclass(frozen=True, slots=True)
class VizTheme:
    """Surface, ink and series colors for one light/dark mode."""

    surface: str
    text_primary: str
    text_secondary: str
    text_muted: str
    grid: str
    series: tuple[str, ...]
    """Categorical slots, in their validated order."""
    sequential: tuple[str, ...]
    """One-hue ramp, light to dark, for magnitude encoding."""
    de_emphasis: str
    positive: str
    negative: str


LIGHT = VizTheme(
    surface="#fcfcfb",
    text_primary="#0b0b0b",
    text_secondary="#52514e",
    text_muted="#78776f",
    grid="#e6e5e1",
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100"),
    sequential=("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"),
    de_emphasis="#c8c7c1",
    positive="#1baf7a",
    negative="#e34948",
)

DARK = VizTheme(
    surface="#1a1a19",
    text_primary="#ffffff",
    text_secondary="#c3c2b7",
    text_muted="#93928a",
    grid="#333330",
    series=("#3987e5", "#d95926", "#199e70", "#c98500"),
    sequential=("#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"),
    de_emphasis="#4a4a46",
    positive="#199e70",
    negative="#e66767",
)

_BAR_HEIGHT = 0.62
_SEGMENT_GAP = 1.6  # points of surface showing between stacked segments

# A standard 16:9 PowerPoint slide, inches. Every figure in this module is
# sized to drop into a single column of a slide this shape without
# PowerPoint rescaling it on paste.
_SLIDE_WIDTH = 13.333
_SLIDE_HEIGHT = 7.5

# A figure that claimed the whole slide would leave no room for a title
# placeholder or slide margins, so figures are capped well short of the
# slide itself: 80% of slide width, 75% of slide height.
MAX_WIDTH = 0.80 * _SLIDE_WIDTH  # ~10.6in
MAX_HEIGHT = 0.75 * _SLIDE_HEIGHT  # ~5.6in

# save_figure writes with bbox_inches="tight", which grows the saved image
# past the figure size to fit anything hanging outside the canvas -- the
# axes-relative panel titles, mostly, which the layout engine does not size
# around. The file is what actually lands on the slide, so the drawing box is
# held this much under the cap and the saved PNG comes in under it too.
_SAVE_BLEED = 0.35


#: Settings applied when writing SVG, which is the format to hand to anyone who
#: has to restyle a chart for a deck.
#:
#: ``svg.fonttype: "none"`` is the one that matters. By default matplotlib
#: converts every string to glyph outlines, which renders identically anywhere
#: but leaves a design tool with a pile of anonymous paths -- no text to
#: retype, recolour or reflow. ``"none"`` keeps them as real ``<text>``
#: elements, at the cost of needing the font available when the file is
#: opened; the charts here use the matplotlib default family, so a substituted
#: font shifts metrics slightly rather than breaking the file.
#:
#: ``svg.hashsalt`` fixes the element ids, which are otherwise seeded per
#: process -- without it, re-running a notebook rewrites every id and the
#: report directory shows a diff on files that did not actually change.
_SVG_RC = {"svg.fonttype": "none", "svg.hashsalt": "ff-expansion"}


def save_figure(
    target: Axes | Sequence[Axes] | Figure,
    path: str | Path,
    *,
    dpi: int = 150,
) -> Path:
    """Write whatever a plotting function returned to ``path``.

    Every chart here returns an ``Axes`` or a sequence of them; this takes any
    of those (or a bare ``Figure``) and saves the figure they belong to,
    creating parent directories as needed. The theme's surface colour is
    carried through, so a dark-theme chart does not land on a white page.

    The format comes from the suffix. ``.svg`` gets the vector treatment
    described on ``_SVG_RC`` -- editable text and stable ids -- and an undated
    header, so re-running a notebook rewrites byte-identical files instead of
    showing every chart as changed. (Saving one *already drawn* figure twice
    can still differ in the last decimal place: the layout solver runs again
    on each save and settles fractionally differently.)
    """
    if isinstance(target, Figure):
        fig = target
    elif isinstance(target, Axes):
        fig = target.figure
    else:
        fig = next(iter(target)).figure

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_svg = path.suffix.lower() == ".svg"
    # Matplotlib stamps the SVG with the time it was written; that alone would
    # make every file in the report directory look modified on every run.
    metadata = {"Date": None} if is_svg else None
    with plt.rc_context(_SVG_RC if is_svg else {}):
        fig.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            metadata=metadata,
        )
    return path


def _new_axes(
    ax: Axes | None, theme: VizTheme, *, figsize: tuple[float, float]
) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    # Constrained layout (not tight_layout -- see the module note above
    # plot_team_values) sizes the axes box itself around titles, category
    # labels and legends, so a single call up front is enough; nothing below
    # needs a closing layout call.
    fig, new_ax = plt.subplots(figsize=figsize, layout="constrained")
    fig.patch.set_facecolor(theme.surface)
    return fig, new_ax


def _style(
    ax: Axes,
    theme: VizTheme,
    *,
    xgrid: bool = False,
    ygrid: bool = True,
    max_ticks: int = 6,
    integer_ticks: bool = False,
) -> None:
    """Recessive axes: no chart junk, grid behind the marks.

    The charts here are vertical bars, so the value axis is y and that is where
    the grid and the thousands formatting go. Tick counts are capped because
    thousands-separated labels are wide — in a narrow facet the default density
    runs them into each other.
    """
    ax.set_facecolor(theme.surface)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=theme.text_secondary, length=0, labelsize=9)
    ax.xaxis.label.set_color(theme.text_secondary)
    ax.yaxis.label.set_color(theme.text_secondary)
    if xgrid:
        ax.xaxis.grid(True, color=theme.grid, linewidth=0.8)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=max_ticks, integer=integer_ticks))
    if ygrid:
        ax.yaxis.grid(True, color=theme.grid, linewidth=0.8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=max_ticks, integer=integer_ticks))
    ax.set_axisbelow(True)


def _title(ax: Axes, theme: VizTheme, title: str, subtitle: str = "") -> None:
    """Title and optional subtitle stacked above the axes, left-aligned.

    Drawn as axes text rather than ``set_title`` so the two never land on top
    of each other regardless of figure height.
    """
    ax.set_title("")
    ax.text(
        0.0,
        1.075 if subtitle else 1.02,
        title,
        transform=ax.transAxes,
        color=theme.text_primary,
        fontsize=12,
        va="bottom",
        ha="left",
    )
    if subtitle:
        ax.text(
            0.0,
            1.02,
            subtitle,
            transform=ax.transAxes,
            color=theme.text_secondary,
            fontsize=9,
            va="bottom",
            ha="left",
        )


def _legend(ax: Axes, theme: VizTheme, **kwargs) -> None:
    legend = ax.legend(
        frameon=False, fontsize=9, labelcolor=theme.text_secondary, **kwargs
    )
    for text in legend.get_texts():
        text.set_color(theme.text_secondary)


def _fmt(value: float) -> str:
    return f"{value:,.0f}"


#: Fallback width of one character at the 9pt tick-label size, in inches, for
#: when a backend cannot hand over a renderer to measure with. Deliberately
#: generous: over-estimating only costs a rotation that was not strictly
#: needed, while under-estimating puts two team names on top of each other.
_CHAR_WIDTH_IN = 0.08

#: Fraction of the figure width the axes box itself ends up occupying, after
#: the value-axis tick labels and margins take their share. Measured off a
#: laid-out figure with six-figure tick labels (the widest case here, ~0.93)
#: and rounded down, since the real value is not known until constrained
#: layout runs -- which is after this has to decide.
_AXES_WIDTH_FRACTION = 0.92


def _widest_label_inches(fig: Figure, labels: Sequence[str]) -> float:
    """Rendered width of the longest label, in inches.

    Measured rather than estimated from the character count, because the
    fit is usually decided by a margin thinner than the error in a
    per-character guess -- proportional glyph widths vary enough that
    "Buddha Dynasty" and a same-length name differ by a visible fraction of
    a bar slot. Falls back to the estimate if the backend has no renderer.
    """
    try:
        renderer = fig.canvas.get_renderer()
    except AttributeError:
        return max((len(label) for label in labels), default=0) * _CHAR_WIDTH_IN
    text = fig.text(0, 0, "", fontsize=9)
    try:
        widest = 0.0
        for label in labels:
            text.set_text(label)
            extent = text.get_window_extent(renderer=renderer)
            widest = max(widest, extent.width / fig.dpi)
    finally:
        text.remove()
    return widest


def _labels_fit_horizontally(ax: Axes, labels: Sequence[str]) -> bool:
    """Whether every label fits, unrotated, inside its own bar slot.

    Compares the widest label against the width one category gets, with a
    small gap so neighbours do not end up touching.
    """
    if not labels:
        return True
    widest = _widest_label_inches(ax.figure, labels)
    slot = ax.figure.get_size_inches()[0] * _AXES_WIDTH_FRACTION / len(labels)
    return widest <= slot * 0.9


def _category_axis(
    ax: Axes,
    positions: Sequence[float],
    names: Sequence[str],
    *,
    show_labels: bool = True,
) -> None:
    """Team (or category) names along the x axis, angled only when they must be.

    Rotated labels cost height, and height is the scarce dimension once panels
    are stacked: a 35-degree label eats roughly half an inch, which on a panel
    a sixth of a slide tall is most of the bars. So names are set horizontally
    whenever the widest one fits in the space a single bar slot gets, and
    rotated only when it does not -- long team names, or a lot of them.
    """
    labels = list(names) if show_labels else [""] * len(names)
    if _labels_fit_horizontally(ax, labels):
        ax.set_xticks(list(positions), labels)
    else:
        ax.set_xticks(list(positions), labels, rotation=35, ha="right")
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    ax.set_xlim(-0.7, (max(positions) if positions else 0) + 0.7)


#: Accent hues for expansion teams in the grouped positional chart, so two new
#: teams are told apart without reaching into the sequential ramp the existing
#: teams use.
_ACCENTS = (lambda t: t.series[2], lambda t: t.series[3])


def _expansion_extras(team: TeamValuation, expansion_ids: Collection[int]) -> float:
    """Value held outside the roster, counted for expansion teams only.

    An existing team's taxi squad and pick stock dwarf a handful of development
    assets, so including theirs would answer a different question than the one
    being asked.
    """
    return team.extra_value if team.roster_id in expansion_ids else 0.0


def _legend_inside(ax: Axes, theme: VizTheme) -> None:
    """Legend in the axes' top-right corner, for a single reference rule.

    Every bar chart here is sorted tallest-first from the left, so the top
    right is the one region guaranteed to be empty and a legend can sit there
    without a leader line or a reserved margin. That matters most on the
    stacked charts: a panel roughly a sixth of a slide tall has no room to
    give up below the axes, where the rotated category labels already are.
    """
    _legend(ax, theme, ncols=1, loc="upper right", borderaxespad=0.2)


def _legend_below(ax: Axes, theme: VizTheme, *, ncols: int = 2) -> None:
    """Legend under the axes, clear of the angled category labels.

    The offset has to sit below the rotated tick labels, which are far taller
    than a horizontal label would be — anchoring at the axes edge puts the
    legend straight through the team names. Relies on the figure's layout
    engine being ``"constrained"`` (see the module note above
    :func:`plot_team_values`): a fixed axes-fraction offset like this one is
    only reliably clear of the labels because constrained layout treats the
    legend as one more decoration of the axes to size around, the same as it
    does the labels themselves -- it does not assume a fraction that clears
    a short label also clears a longer one.
    """
    _legend(
        ax,
        theme,
        ncols=ncols,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
    )


# Fraction of the figure height constrained layout is allowed to fill with
# axes -- see _figure_header. Empirically sized, not derived analytically:
# it just needs to leave enough of a margin above for a title row and a
# legend row at fixed font sizes, and that margin barely shrinks as a
# fraction even though the figures it is used on range from 5.0in to 5.6in
# tall (see _PANEL_HEIGHTS), so one constant covers both.
_HEADER_TOP = 0.82


def _reserve_header(fig: Figure) -> None:
    """Shrink constrained layout's axes region to leave a header margin.

    Confines the constrained-layout solver to the bottom ``_HEADER_TOP``
    fraction of the figure, leaving the rest as clean, unclaimed space for
    :func:`_figure_header` to place a title and legend into. Call once, right
    after creating the figure and axes.
    """
    fig.get_layout_engine().set(rect=(0, 0, 1, _HEADER_TOP))


def _figure_header(
    fig: Figure,
    theme: VizTheme,
    title: str,
    *,
    legend_ncols: int | None = None,
    legend_handles: Sequence[Patch] | None = None,
) -> None:
    """Chart title and an optional colour legend, stacked in their own
    header band above the panels (see :func:`_reserve_header`).

    Deliberately not drawn via ``fig.suptitle`` / ``fig.legend(loc="outside
    ...")``: empirically, constrained layout does not coordinate the two of
    them against each other -- each claims space in the margin above the
    axes on its own, so a wide legend and a long title can still land on top
    of each other even though each alone would fit. Both are placed at
    fixed, rendering-verified positions instead. ``legend_handles=None``
    with ``legend_ncols`` set collects handles from every axes on the
    figure (matching ``fig.legend()``'s own default), for callers whose
    bars are already labelled rather than built from explicit handles.
    """
    fig.text(
        0.01, 0.97, title, fontsize=13, color=theme.text_primary, ha="left", va="top"
    )
    if legend_ncols is None:
        return
    kwargs = {} if legend_handles is None else {"handles": legend_handles}
    legend = fig.legend(
        **kwargs,
        ncols=legend_ncols,
        loc="center",
        bbox_to_anchor=(0.5, 0.90),
        bbox_transform=fig.transFigure,
        frameon=False,
        fontsize=9,
        labelcolor=theme.text_secondary,
    )
    for text in legend.get_texts():
        text.set_color(theme.text_secondary)


# Figure height by stacked-panel count, inches. A ceiling divided between
# panels rather than a per-panel allowance -- see _figsize. Every value here
# is <= MAX_HEIGHT.
_PANEL_HEIGHTS: dict[int, float] = {1: 4.0, 2: 5.0, 3: 5.25}


def _figsize(n_categories: int, *, panels: int = 1) -> tuple[float, float]:
    """Figure size that fits inside one slide column, whatever the shape.

    Every chart here is meant to be pasted straight onto a 16:9 slide
    (``_SLIDE_WIDTH`` x ``_SLIDE_HEIGHT``) and sit in a single column without
    PowerPoint rescaling it, so both dimensions are capped at ``MAX_WIDTH``
    and ``MAX_HEIGHT`` no matter how many bars or panels a chart needs.

    Width grows with the bar count -- category labels need somewhere to go --
    until it hits the slide limit, then stops growing. The floor is high
    enough that a typical league lands in a narrow band just short of the
    limit: figures that share a width sit consistently across a deck, and the
    extra room is what lets :func:`_category_axis` set team names horizontally
    instead of spending panel height rotating them.

    Height is *not* a per-panel allowance that grows with ``panels``. Every
    multi-panel chart in this module stacks its panels as rows in one
    column (N rows x 1 column) rather than placing them side by side, so
    they all share one figure height; adding a panel means each one gets a
    thinner slice of that same fixed ceiling, not a taller figure. The
    ceiling for a given panel count is looked up in ``_PANEL_HEIGHTS``;
    anything with more panels than is mapped there is simply held at
    ``MAX_HEIGHT``, the most the slide box allows.
    """
    width = min(MAX_WIDTH - _SAVE_BLEED, max(8.6, 0.62 * n_categories + 4.6))
    height = min(MAX_HEIGHT - _SAVE_BLEED, _PANEL_HEIGHTS.get(panels, MAX_HEIGHT))
    return (width, height)


@dataclass(frozen=True, slots=True)
class _AnonymousLabels:
    """Output of :func:`_anonymous_labels`: labels plus the draw order."""

    labels: list[str]
    """``Rank N`` per row, aligned to the input order."""
    order: list[int]
    """Row indices descending by value — left-to-right draw order for vertical
    bars, so the tallest is leftmost."""


def _anonymous_labels(values: Sequence[float]) -> _AnonymousLabels:
    """``Rank N`` labels, ranked by value across every row.

    Rank 1 is the single highest value on the chart regardless of group —
    current and expansion teams share one ranking, so the number alone
    carries no hint of which group a bar belongs to; colour is the only
    thing that distinguishes them.
    """
    n = len(values)
    order = sorted(range(n), key=lambda i: -values[i])
    rank = {idx: position + 1 for position, idx in enumerate(order)}
    labels = [f"Rank {rank[i]}" for i in range(n)]
    return _AnonymousLabels(labels=labels, order=order)


# ---------------------------------------------------------------------------
# Every figure below uses matplotlib's "constrained" layout engine (passed
# at ``plt.subplots(..., layout="constrained")`` time) rather than a closing
# ``fig.tight_layout()`` call. The two are not interchangeable here:
# tight_layout treats a legend positioned via ``bbox_to_anchor`` as a fixed
# *fraction* of the axes to leave clear, so on a short, stacked panel it
# resizes the axes to keep that fraction just barely on-figure -- which
# means asking for a bigger fraction does not reliably buy more clearance,
# since the (fixed font-size) rotated category labels grow into it right
# along with the shrinking axes. Constrained layout instead solves for every
# axes' decorations (titles, tick labels, an axes-level legend positioned
# via ``bbox_to_anchor`` -- see :func:`_legend_below`) as real constraints
# simultaneously, so it reserves however much room a legend or a long
# rotated label actually needs, and most charts below need nothing more
# than the ``layout="constrained"`` passed to ``plt.subplots``.
#
# The exception is a chart with one legend shared across every panel
# (:func:`plot_value_with_extras`, :func:`plot_scenario_grid`): empirically,
# constrained layout does *not* coordinate ``fig.suptitle`` against a
# figure-level ``fig.legend(loc="outside ...")`` -- each claims space above
# the axes independently of the other, so a long title and a wide legend can
# still land on top of each other even though each alone would fit. Those
# two use :func:`_reserve_header` / :func:`_figure_header` instead, which
# place both at fixed, rendering-verified positions in a manually reserved
# margin.


def plot_team_values(
    valuations: Sequence[TeamValuation],
    *,
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
    title: str = "Team value by component",
    expansion_roster_ids: Collection[int] | None = None,
    anonymize: bool = False,
) -> Axes:
    """Stacked horizontal bars: starters and bench per team.

    Part-to-whole across two components, so two categorical slots are used in
    order. ``total_value`` is the normalized top-N roster only (taxi players,
    picks and any trimmed surplus are excluded — see
    :attr:`~ff_expansion.teams.TeamValuation.full_value` for everything a team
    owns), so the bar total equals ``total_value`` exactly. No value is drawn
    over a bar; a team's total is read off the y axis instead. ``anonymize``
    only affects the category axis: each bar is labelled by its rank there
    rather than its team name.
    """
    df = team_value_frame(valuations)
    anon = _anonymous_labels(df["total_value"].tolist())
    df = df.iloc[anon.order].reset_index(drop=True)
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )
    _fig, ax = _new_axes(ax, theme, figsize=_figsize(len(df)))

    components = [
        ("starter_value", "Starters", theme.series[0]),
        ("bench_value", "Bench", theme.series[1]),
    ]
    x = list(range(len(df)))
    bottom = [0.0] * len(df)
    for column, label, color in components:
        values = df[column].tolist()
        ax.bar(
            x,
            values,
            bottom=bottom,
            width=_BAR_HEIGHT,
            color=color,
            label=label,
            edgecolor=theme.surface,
            linewidth=_SEGMENT_GAP,
        )
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]

    span = max(bottom) if bottom else 1.0
    _category_axis(ax, x, names)
    ax.set_ylim(0, span * 1.05)
    _style(ax, theme)
    _title(ax, theme, title, "Trade value, fantasycalc dynasty units")
    # Legend below the plot, consistent with the other stacked-bar charts here.
    _legend_below(ax, theme)
    return ax


def plot_starter_bench_values(
    valuations: Sequence[TeamValuation],
    *,
    expansion_roster_ids: Collection[int] | None = None,
    baselines: Baselines | None = None,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "Starter and bench value by team",
    anonymize: bool = False,
) -> Sequence[Axes]:
    """Starters and bench as two separate panels, expansion teams highlighted.

    The same two-panel shape as :func:`plot_starter_bench_baselines`, but for a
    mixed league: expansion teams carry the accent hue and the existing teams
    sit in the de-emphasis gray, the "context vs point" convention used
    throughout. Splitting the two halves apart is what makes them readable —
    stacking them in one bar (:func:`plot_team_values`) compares totals well
    but hides where a team's value actually sits.

    Pass ``baselines`` to draw the same reference rule the pre-expansion chart
    uses, so a post-draft roster can be read against the bar it was calibrated
    against.
    """
    if axes is None:
        # Deliberately NOT sharex: each panel ranks teams by its own metric, so
        # a shared categorical axis would put one panel's bars against the
        # other panel's labels. Stacked rows (2 x 1) rather than side-by-side
        # facets so each panel keeps the full figure width.
        fig, created = plt.subplots(
            2, 1, figsize=_figsize(len(valuations), panels=2), layout="constrained"
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    expansion_ids = set(expansion_roster_ids or ())
    panels = (
        ("Starters", lambda v: v.starter_value, "starter_baseline"),
        ("Bench", lambda v: v.bench_value, "bench_baseline"),
    )

    for ax, (label, getter, baseline_attr) in zip(axes, panels, strict=True):
        values_all = [getter(v) for v in valuations]
        anon = _anonymous_labels(values_all)
        ordered = [valuations[i] for i in anon.order]
        values = [values_all[i] for i in anon.order]
        names = (
            [anon.labels[i] for i in anon.order]
            if anonymize
            else [v.team_name for v in ordered]
        )
        colors = [
            theme.series[0] if v.roster_id in expansion_ids else theme.de_emphasis
            for v in ordered
        ]
        x = list(range(len(ordered)))
        ax.bar(x, values, width=_BAR_HEIGHT, color=colors)
        if baselines is not None:
            baseline = getattr(baselines, baseline_attr)
            ax.axhline(
                baseline,
                color=theme.series[1],
                linewidth=2,
                linestyle=(0, (4, 3)),
                label=f"baseline {_fmt(baseline)}",
            )
        span = max([*values, *([baseline] if baselines is not None else [])]) or 1.0
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.05)
        _style(ax, theme)
        _title(ax, theme, label)
        if baselines is not None:
            _legend_inside(ax, theme)

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    return axes


def plot_value_with_extras(
    valuations: Sequence[TeamValuation],
    *,
    expansion_roster_ids: Collection[int] | None = None,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "Team values - after expansion",
    anonymize: bool = False,
) -> Sequence[Axes]:
    """Starters and total, each with taxi players and picks stacked on top.

    The development slot hands the expansion teams assets that deliberately sit
    outside the active roster, so they never reach starter or bench value. This
    is where they show up: the solid bar is the roster, the lighter segment on
    top is what the new team holds beside it. No value is drawn over the bars;
    the two segments are read off the y axis.

    Only the expansion teams' extras are counted. The existing teams are shown
    on their rosters alone, because the question is what the new teams gained,
    not how deep an established taxi squad and a decade of picks run — stacking
    those on would swamp the comparison rather than inform it.

    Bars are ordered and ranked (for ``anonymize``) by the roster value alone,
    not roster-plus-extras — extras are a bonus layered on top of that ranking,
    not a thing that should let a team jump the queue.
    """
    panels = (
        ("Starters + extras", "starter_value"),
        ("Total + extras", "total_value"),
    )
    if axes is None:
        # Stacked rows (2 x 1) so each panel keeps the full figure width.
        fig, created = plt.subplots(
            2, 1, figsize=_figsize(len(valuations), panels=2), layout="constrained"
        )
        fig.patch.set_facecolor(theme.surface)
        # Both panels share one colour scheme, so the legend explaining it
        # is drawn once, in a header band above them -- see _figure_header.
        _reserve_header(fig)
        axes = list(created)
    else:
        fig = axes[0].figure

    expansion_ids = set(expansion_roster_ids or ())

    for ax, (label, base_attr) in zip(axes, panels, strict=True):
        base_all = [getattr(v, base_attr) for v in valuations]
        # Ranked and ordered on the roster value alone — extras are a bonus
        # shown on top, not part of what decides who ranks where.
        anon = _anonymous_labels(base_all)
        ordered = [valuations[i] for i in anon.order]
        names = (
            [anon.labels[i] for i in anon.order]
            if anonymize
            else [v.team_name for v in ordered]
        )
        base = [getattr(v, base_attr) for v in ordered]
        extras = [_expansion_extras(v, expansion_ids) for v in ordered]
        totals = [b + e for b, e in zip(base, extras, strict=True)]
        x = list(range(len(ordered)))

        # The roster segment carries the expansion/existing distinction; the
        # extras segment is the same lighter tone, so the eye reads "roster,
        # then what sits beside it" rather than four separate series.
        for values, bottom, color, series_label in (
            (base, [0.0] * len(ordered), None, "Roster"),
            (extras, base, theme.sequential[0], "Extras"),
        ):
            colors = (
                [
                    theme.series[0]
                    if v.roster_id in expansion_ids
                    else theme.de_emphasis
                    for v in ordered
                ]
                if color is None
                else color
            )
            ax.bar(
                x,
                values,
                bottom=bottom,
                width=_BAR_HEIGHT,
                color=colors,
                label=series_label,
                edgecolor=theme.surface,
                linewidth=_SEGMENT_GAP,
            )

        span = max(totals) if totals else 1.0
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.05)
        _style(ax, theme, max_ticks=5)
        _title(ax, theme, label)

    # Built by hand: the roster bars carry one colour per team, so
    # matplotlib's own handle would show whichever team happens to be
    # leftmost and label it "Roster".
    _figure_header(
        fig,
        theme,
        title,
        legend_ncols=3,
        legend_handles=[
            Patch(facecolor=theme.de_emphasis, label="Current team roster"),
            Patch(facecolor=theme.series[0], label="Expansion team roster"),
            Patch(
                facecolor=theme.sequential[0],
                label="Development assets (taxi / picks)",
            ),
        ],
    )
    return axes


def plot_positional_starter_values(
    df: pd.DataFrame,
    *,
    positions: Sequence[str] | None = None,
    baselines: Baselines | None = None,
    phase: str | None = None,
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
    title: str = "Average starter value by position",
    anonymize: bool = False,
) -> Axes:
    """Grouped bars: one group per position, sorted tallest-first inside it.

    Built for :func:`~ff_expansion.reporting.positional_starter_frame` and
    :func:`~ff_expansion.reporting.positional_starter_comparison`. Grouping by
    position rather than by team is what makes the chart answer "who is thin at
    tight end" at a glance.

    Colour carries one distinction only — existing team or expansion team — and
    every group is sorted largest to smallest independently. Naming eight teams
    in a legend and then asking a reader to track a shade across four groups
    costs more than it explains; the shape of each group is the point.

    ``phase`` selects one side of a before/after frame — draw the pre-draft and
    post-draft pictures as two charts rather than doubling the bars.

    Pass ``baselines`` to mark each position's floor: a short rule across that
    group only, since the floors differ by position and one line across the
    whole chart would be meaningless. The legend also carries what those floors
    sum to — the price of one starter at every position, which is what a single
    original team is being asked to put up, not a league-wide figure. It is
    summed over the positions drawn, so filtering ``positions`` keeps the
    legend honest rather than quoting a total for bars that are not there.

    ``anonymize`` is accepted for symmetry with the other charts but does
    nothing: no team is named here to begin with.
    """
    if phase is not None:
        df = df[df["phase"] == phase]
    elif "phase" in df.columns and df["phase"].nunique() > 1:
        raise ValueError(
            "frame carries several phases; pass phase='before' or phase='after'"
        )
    positions = list(positions or df["position"].drop_duplicates())
    n_teams = df["roster_id"].nunique()

    # Every team's bar within every position group counts toward the category
    # count, so a wide grouped chart still grows width before hitting the cap.
    _fig, ax = _new_axes(ax, theme, figsize=_figsize(len(positions) * max(n_teams, 1)))

    width = 0.86 / max(n_teams, 1)
    span = float(df["avg_value"].max() or 1.0)
    if baselines is not None and baselines.positional_starter_averages:
        span = max(span, *baselines.positional_starter_averages.values())

    for group, position in enumerate(positions):
        # Each group ranks on its own: a team strong at QB may be weakest at TE,
        # and holding a fixed team order would bury that.
        rows = (
            df[df["position"] == position]
            .sort_values("avg_value", ascending=False)
            .reset_index(drop=True)
        )
        offsets = [
            group + (slot - (len(rows) - 1) / 2) * width for slot in range(len(rows))
        ]
        colors = [
            theme.series[0] if is_expansion else theme.de_emphasis
            for is_expansion in rows["is_expansion"]
        ]
        ax.bar(offsets, rows["avg_value"].tolist(), width=width * 0.9, color=colors)

    floor_total = 0.0
    if baselines is not None:
        for group, position in enumerate(positions):
            floor = baselines.positional_starter_averages.get(position)
            if floor is None:
                continue
            floor_total += floor
            ax.plot(
                [group - 0.46, group + 0.46],
                [floor, floor],
                color=theme.series[1],
                linewidth=2,
                linestyle=(0, (4, 3)),
                zorder=5,
            )

    handles = [Patch(facecolor=theme.de_emphasis, label="Current teams")]
    # The pre-draft chart has no expansion teams in it; a legend entry for a
    # colour that never appears is just noise.
    if df["is_expansion"].any():
        handles.append(Patch(facecolor=theme.series[0], label="Expansion teams"))
    if baselines is not None:
        # The rules mark each position's floor; the number is what they add up
        # to, which is the ask itself -- one starter at every position is what
        # a single team has to put up, so the label says whose total it is
        # rather than leaving "total" to be read as the league's.
        #
        # Stated in the legend rather than ruled across the chart because a
        # total is not comparable to any one position's average: drawn as a
        # line it would sit above every bar and rescale the chart to say
        # nothing.
        handles.append(
            Line2D(
                [],
                [],
                color=theme.series[1],
                linewidth=2,
                linestyle=(0, (4, 3)),
                label=(
                    f"positional baseline · {_fmt(floor_total)} "
                    "to supply per original team"
                ),
            )
        )
    ax.set_xticks(range(len(positions)), positions)
    ax.set_xlim(-0.6, len(positions) - 0.4)
    ax.set_ylim(0, span * 1.1)
    _style(ax, theme)
    _title(ax, theme, title, "Mean starter value per position for each team")
    _legend(
        ax,
        theme,
        handles=handles,
        ncols=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
    )
    return ax


def plot_free_agent_bench_comparison(
    df: pd.DataFrame,
    *,
    value_column: str = "bench_value",
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
    title: str = "All-free-agent bench vs existing benches",
    subtitle: str = "10-player bench built entirely from the free-agent pool",
    anonymize: bool = False,
) -> Axes:
    """Single-series horizontal bars: one value per team, free agency vs real.

    Built for :func:`~ff_expansion.reporting.free_agent_bench_frame` (a
    ``source`` column of ``"free_agency"``/``"existing"`` and a value column),
    but takes the value column as a parameter so it works for any single-value
    per-team comparison shaped that way. Free-agency rows carry the accent hue;
    existing teams sit in the de-emphasis gray, the same "context vs point"
    convention :func:`plot_expansion_vs_existing` uses.
    """
    anon = _anonymous_labels(df[value_column].tolist())
    df = df.iloc[anon.order].reset_index(drop=True)
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )
    colors = [
        theme.series[0] if s == "free_agency" else theme.de_emphasis
        for s in df["source"]
    ]

    _fig, ax = _new_axes(ax, theme, figsize=_figsize(max(len(df), 1)))

    values = df[value_column].tolist()
    span = max(values) if values else 1.0
    x = list(range(len(values)))
    ax.bar(x, values, width=_BAR_HEIGHT, color=colors)
    _category_axis(ax, x, names)
    ax.set_ylim(0, span * 1.05)
    _style(ax, theme)
    _title(ax, theme, title, subtitle)
    return ax


def plot_bench_tier_comparison(
    df: pd.DataFrame,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "Four free agents vs each existing bench's top/middle/bottom four",
    anonymize: bool = False,
) -> Sequence[Axes]:
    """Three small multiples: the free-agent 4 against every existing team's
    top, middle and bottom bench quartet.

    Built for
    :func:`~ff_expansion.reporting.free_agent_bench_tier_frame`. Every panel
    replots the same free-agency rows (``tier == "free_agent_4"``) alongside
    that panel's existing-team tier, so a reader can see where a 4-player
    waiver-wire haul would slot in against the strongest, middle, and weakest
    quarters of real benches. Each panel ranks its own rows independently, so
    axes are deliberately not shared (a shared categorical axis would put one
    panel's bars against another panel's labels).
    """
    tiers = (
        ("top_4", "Top 4"),
        ("middle_4", "Middle 4 (ranks 4-7)"),
        ("bottom_4", "Bottom 4 (ranks 7-10)"),
    )
    n_rows = int((df["source"] == "existing").sum() / 3) + int(
        (df["source"] == "free_agency").sum()
    )
    if axes is None:
        # Stacked rows (3 x 1) so each panel keeps the full figure width.
        fig, created = plt.subplots(
            3, 1, figsize=_figsize(n_rows, panels=3), layout="constrained"
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    for ax, (tier_key, label) in zip(axes, tiers, strict=True):
        sub = df[(df["tier"] == tier_key) | (df["source"] == "free_agency")]
        sub = sub.reset_index(drop=True)
        anon = _anonymous_labels(sub["value"].tolist())
        sub = sub.iloc[anon.order].reset_index(drop=True)
        names = (
            [anon.labels[i] for i in anon.order]
            if anonymize
            else sub["team_name"].tolist()
        )
        colors = [
            theme.series[0] if s == "free_agency" else theme.de_emphasis
            for s in sub["source"]
        ]
        values = sub["value"].tolist()
        span = max(values) if values else 1.0
        x = list(range(len(sub)))
        ax.bar(x, values, width=_BAR_HEIGHT, color=colors)
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.05)
        _style(ax, theme, max_ticks=5)
        _title(ax, theme, label)

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    return axes


def plot_league_landscape(
    valuations: Sequence[TeamValuation],
    *,
    expansion_roster_ids: Collection[int] | None = None,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "The league as it stands",
    anonymize: bool = False,
) -> Sequence[Axes]:
    """Total, starter and bench value as three panels stacked top to bottom.

    The orientation question this answers is "how far apart is this league, and
    on which axis" — so the three metrics are stacked vertically rather than
    placed side by side. Each panel keeps the full plot width, which is what
    makes the spread between the tallest and shortest bar legible; side-by-side
    facets would compress exactly the distance the chart exists to show.

    Each panel ranks on its own metric, so a team's position moves between
    panels: the deepest bench in the league is rarely the strongest lineup, and
    seeing a bar slide left or right between panels is the point. That does
    mean rows never read straight across — use :func:`plot_team_values` for the
    per-team view.

    Pass ``expansion_roster_ids`` to draw a league that already has new teams
    in it: those carry the accent hue and everyone else drops to the
    de-emphasis gray, the "context vs point" convention used throughout. Left
    out (the default), every bar is one colour — nothing is the point yet,
    which is the pre-expansion case.

    No baseline rule and no bar labels here by design. The chart is meant to be
    read as shape — where the cluster sits, where the outliers are, whether a
    new team lands inside the pack or below it — rather than as a table of
    numbers to look values up in.
    """
    expansion_ids = set(expansion_roster_ids or ())
    panels = (
        ("Total value", lambda v: v.total_value),
        ("Starter value", lambda v: v.starter_value),
        ("Bench value", lambda v: v.bench_value),
    )
    if axes is None:
        # Deliberately NOT sharex: each panel ranks teams by its own metric, so
        # a shared categorical axis would put one panel's bars against another
        # panel's labels.
        fig, created = plt.subplots(
            len(panels),
            1,
            figsize=_figsize(len(valuations), panels=len(panels)),
            layout="constrained",
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    for ax, (label, getter) in zip(axes, panels, strict=True):
        values_all = [getter(v) for v in valuations]
        anon = _anonymous_labels(values_all)
        ordered = [valuations[i] for i in anon.order]
        values = [values_all[i] for i in anon.order]
        names = (
            [anon.labels[i] for i in anon.order]
            if anonymize
            else [v.team_name for v in ordered]
        )
        colors = (
            [
                theme.series[0] if v.roster_id in expansion_ids else theme.de_emphasis
                for v in ordered
            ]
            if expansion_ids
            else theme.series[0]
        )
        x = list(range(len(ordered)))
        ax.bar(x, values, width=_BAR_HEIGHT, color=colors)
        span = max(values) if values else 1.0
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.08)
        _style(ax, theme)
        _title(ax, theme, label)

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    return axes


def plot_starter_bench_baselines(
    valuations: Sequence[TeamValuation],
    baselines: Baselines,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "Starter and bench value vs the expansion baseline",
    anonymize: bool = False,
) -> Sequence[Axes]:
    """Two small multiples with the baseline drawn as a reference rule.

    Single-series each, so one hue plus the de-emphasis gray: bars below the
    baseline are the teams the expansion ask is calibrated against.

    This chart only ever plots pre-expansion teams (the baseline itself is
    derived from them), so ``anonymize`` labels every row ``Rank N`` by its own
    panel's metric.
    """
    if axes is None:
        # Deliberately NOT sharex: each panel ranks teams by its own metric, so
        # a shared categorical axis would put one panel's bars against the
        # other panel's labels. Stacked rows (2 x 1) rather than side-by-side
        # facets so each panel keeps the full figure width.
        fig, created = plt.subplots(
            2, 1, figsize=_figsize(len(valuations), panels=2), layout="constrained"
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    panels = (
        (
            "Starters",
            lambda v: v.starter_value,
            baselines.starter_baseline,
            baselines.min_starter_value,
        ),
        (
            "Bench",
            lambda v: v.bench_value,
            baselines.bench_baseline,
            baselines.min_bench_value,
        ),
    )

    for ax, (label, getter, baseline, league_min) in zip(axes, panels, strict=True):
        values_all = [getter(v) for v in valuations]
        anon = _anonymous_labels(values_all)
        ordered = [valuations[i] for i in anon.order]
        values = [values_all[i] for i in anon.order]
        names = (
            [anon.labels[i] for i in anon.order]
            if anonymize
            else [v.team_name for v in ordered]
        )
        colors = [
            theme.de_emphasis if value <= league_min else theme.series[0]
            for value in values
        ]
        x = list(range(len(ordered)))
        ax.bar(x, values, width=_BAR_HEIGHT, color=colors)
        ax.axhline(
            baseline,
            color=theme.series[1],
            linewidth=2,
            linestyle=(0, (4, 3)),
            label=f"baseline {_fmt(baseline)}",
        )
        span = max([*values, baseline]) or 1.0
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.05)
        _style(ax, theme)
        _title(ax, theme, label)
        _legend_inside(ax, theme)

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    return axes


def plot_value_lost(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
    anonymize: bool = False,
) -> Axes:
    """Value each existing team gave up, worst hit first.

    Magnitude on one axis, so a single-hue sequential encoding: darker bars are
    bigger losses. Every row here is a pre-expansion team (expansion teams have
    nothing to lose yet), so ``anonymize`` labels rows ``Rank N`` by value lost.
    No value is drawn over a bar; the darkness of the ramp and the sort order
    (worst hit leftmost) carry the magnitude instead.
    """
    df = losses_frame(outcome)
    anon = _anonymous_labels(df["value_lost"].tolist())
    df = df.iloc[anon.order].reset_index(drop=True)
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )

    _fig, ax = _new_axes(ax, theme, figsize=_figsize(max(len(df), 1)))

    values = df["value_lost"].tolist()
    top = max(values) if values and max(values) > 0 else 1.0
    ramp = theme.sequential
    colors = [ramp[min(len(ramp) - 1, int(v / top * (len(ramp) - 1)))] for v in values]

    x = list(range(len(values)))
    ax.bar(x, values, width=_BAR_HEIGHT, color=colors)

    _category_axis(ax, x, names)
    ax.set_ylim(0, top * 1.05)
    _style(ax, theme)
    _title(
        ax,
        theme,
        f"Value lost per team — {outcome.name}",
        "Darker bars are bigger losses; sorted worst hit first",
    )
    return ax


def plot_losses(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str | None = None,
    anonymize: bool = False,
) -> Sequence[Axes]:
    """What each existing team gave up: players above, value below.

    Two counts on two scales, so two facets rather than one chart with a second
    axis. Both panels keep the same team order — sorted by value lost — so a row
    reads straight across; anonymized labels follow that same value-lost
    ranking in both panels for the same reason. Every row here is a
    pre-expansion team, so ``anonymize`` labels rows ``Rank N`` by value lost.
    """
    df = losses_frame(outcome)
    anon = _anonymous_labels(df["value_lost"].tolist())
    df = df.iloc[anon.order].reset_index(drop=True)
    if axes is None:
        # Stacked rows (2 x 1) so each panel keeps the full figure width.
        fig, created = plt.subplots(
            2, 1, figsize=_figsize(max(len(df), 1), panels=2), layout="constrained"
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    panels = (
        ("Players lost", "n_players_lost"),
        ("Value lost", "value_lost"),
    )
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )
    y = list(range(len(names)))

    for panel, (label, column) in enumerate(panels):
        values = df[column].astype(float).tolist()
        span = max(values) if values and max(values) > 0 else 1.0
        ramp = theme.sequential
        colors = [
            ramp[min(len(ramp) - 1, int(v / span * (len(ramp) - 1)))] for v in values
        ]
        ax = axes[panel]
        ax.bar(y, values, width=_BAR_HEIGHT, color=colors)
        _category_axis(ax, y, names)
        ax.set_ylim(0, span * 1.05)
        # Player counts are whole numbers; fractional ticks would be nonsense.
        _style(ax, theme, max_ticks=5, integer_ticks=column == "n_players_lost")
        _title(ax, theme, label)

    fig.suptitle(
        title or "What each team gives up",
        color=theme.text_primary,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    return axes


def plot_expansion_vs_existing(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    anonymize: bool = False,
) -> Sequence[Axes]:
    """Where the new teams land against the existing league's spread.

    One facet per metric, each on its own scale — total, starter and bench
    value differ by an order of magnitude, and putting them on one axis (or on
    twin axes) would invite false comparisons. The existing teams are context
    in the de-emphasis gray; the expansion teams are the point, so they carry
    the accent hue.

    The existing-team cloud never carried names to begin with, so ``anonymize``
    only touches the expansion dots: their value labels get a ``Rank N`` prefix,
    ranked among the expansion teams on that panel's own metric (highest is 1).
    """
    metrics = (
        ("Total value", lambda v: v.total_value),
        ("Starter value", lambda v: v.starter_value),
        ("Bench value", lambda v: v.bench_value),
    )
    if axes is None:
        # ONE EXCEPTION to the module's stack-panels-vertically rule: this is a
        # strip/dot chart, and each panel's marks sit at a single x position
        # (see the scatter calls below) rather than spanning the full width a
        # bar would use, so stacking these into rows would waste width instead
        # of gaining legibility. Kept as 1 x 3, sized to the same slide-column
        # box (max width, height <= MAX_HEIGHT) as every other figure here.
        fig, created = plt.subplots(
            1,
            len(metrics),
            figsize=(MAX_WIDTH - _SAVE_BLEED, 4.8),
            layout="constrained",
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    for i, (ax, (label, getter)) in enumerate(zip(axes, metrics, strict=True)):
        existing = sorted(getter(v) for v in outcome.after_existing)
        new = sorted(getter(v) for v in outcome.after_expansion)
        low = min([*existing, *new], default=0.0)
        high = max([*existing, *new], default=1.0)
        span = (high - low) or 1.0

        if existing:
            ax.plot(
                [0, 0],
                [existing[0], existing[-1]],
                color=theme.grid,
                linewidth=3,
                solid_capstyle="round",
                zorder=1,
            )
            ax.scatter(
                [0] * len(existing),
                existing,
                s=44,
                color=theme.de_emphasis,
                zorder=2,
                edgecolor=theme.surface,
                linewidth=1.2,
                label="existing teams" if i == 0 else None,
            )
        ax.scatter(
            [0] * len(new),
            new,
            s=110,
            color=theme.series[0],
            zorder=3,
            edgecolor=theme.surface,
            linewidth=1.6,
            label="expansion teams" if i == 0 else None,
        )
        new_labels = _anonymous_labels(new).labels if anonymize else None
        # Nudge labels apart when two new teams land on nearly the same value.
        last = None
        for idx, value in enumerate(new):
            y = value
            if last is not None and abs(y - last) < span * 0.06:
                y = last + span * 0.06
            last = y
            text = _fmt(value)
            if new_labels is not None:
                text = f"{new_labels[idx]} · {text}"
            ax.text(
                0.06,
                y,
                text,
                va="center",
                fontsize=9,
                color=theme.text_secondary,
            )

        ax.set_xticks([])
        ax.set_xlim(-0.25, 0.6)
        ax.set_ylim(low - span * 0.12, high + span * 0.12)
        _style(ax, theme, xgrid=False, ygrid=True)
        _title(ax, theme, label)
        if i == 0:
            _legend(ax, theme, loc="upper left", bbox_to_anchor=(0.0, -0.02))

    fig.suptitle(
        f"Expansion teams vs the league — {outcome.name}",
        color=theme.text_primary,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    return axes


def plot_scenario_comparison(
    outcomes: Mapping[str, ScenarioOutcome],
    *,
    metrics: Sequence[str] = (
        "expansion_starter_mean",
        "expansion_bench_mean",
        "max_value_lost",
    ),
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
) -> Sequence[Axes]:
    """One small multiple per metric, scenarios on the shared y-axis.

    Deliberately faceted rather than plotted on twin axes — these metrics live
    on different scales and a second y-axis would invite false comparisons.

    Every panel keeps one shared scenario order — sorted by the first metric —
    so a scenario reads straight down the column, and the (often long) scenario
    names are spelled out on the bottom panel only. Repeating a rotated
    forty-character label on all three panels is what pushes a stacked figure
    past its slide-box height; the ranking within each panel is still legible
    from the bar heights.

    No ``anonymize`` parameter: the y-axis is scenario names, not teams, so
    there's no team identity here to anonymize.
    """
    df = compare_scenarios(outcomes).set_index("scenario")
    if axes is None:
        # Stacked rows (N x 1) so each panel keeps the full figure width.
        fig, created = plt.subplots(
            len(metrics),
            1,
            figsize=_figsize(len(df), panels=len(metrics)),
            layout="constrained",
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created) if len(metrics) > 1 else [created]
    else:
        fig = axes[0].figure

    order = df[metrics[0]].sort_values(ascending=False).index if metrics else df.index
    for ax, metric in zip(axes, metrics, strict=True):
        series = df[metric].reindex(order)
        values = series.tolist()
        x = list(range(len(values)))
        ax.bar(x, values, width=_BAR_HEIGHT, color=theme.series[0])
        span = max(values, default=1.0) or 1.0
        _category_axis(ax, x, series.index.tolist(), show_labels=ax is axes[-1])
        ax.set_ylim(0, span * 1.05)
        _style(ax, theme)
        _title(ax, theme, metric.replace("_", " "))

    fig.suptitle(
        "Scenario comparison", color=theme.text_primary, fontsize=13, x=0.01, ha="left"
    )
    return axes


def plot_scenario_grid(
    outcomes: Mapping[tuple[str, str], ScenarioOutcome],
    *,
    metrics: Sequence[str] = (
        "expansion_starter_mean",
        "expansion_bench_mean",
        "max_value_lost",
    ),
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "Exposure rule vs expansion roster target",
) -> Sequence[Axes]:
    """Grouped bars per metric: exposure rules down, roster targets as series.

    The roster targets are the categorical series — an ordered set of three, so
    they take the first three palette slots in fixed order and never cycle. Each
    metric is its own facet because they sit on different scales.

    No ``anonymize`` parameter: rows are exposure/target names, not teams, so
    there's no team identity here to anonymize.
    """
    df = grid_frame(outcomes)
    exposures = list(dict.fromkeys(df["exposure"]))
    targets = list(dict.fromkeys(df["roster_target"]))
    if len(targets) > len(theme.series):
        raise ValueError(
            f"{len(targets)} roster targets exceeds the {len(theme.series)} "
            "categorical slots; facet instead of adding hues"
        )

    if axes is None:
        # Stacked rows (N x 1) so each panel keeps the full figure width. The
        # categorical axis is exposures grouped by target, so the effective
        # category count for width purposes is one bar cluster per exposure.
        fig, created = plt.subplots(
            len(metrics),
            1,
            figsize=_figsize(len(exposures) * len(targets), panels=len(metrics)),
            layout="constrained",
        )
        fig.patch.set_facecolor(theme.surface)
        # Every panel shares one colour scheme, so the legend explaining it
        # is drawn once, in a header band above them -- see _figure_header.
        _reserve_header(fig)
        axes = list(created) if len(metrics) > 1 else [created]
    else:
        fig = axes[0].figure

    height = _BAR_HEIGHT / len(targets)
    for panel, (ax, metric) in enumerate(zip(axes, metrics, strict=True)):
        span = float(df[metric].max()) or 1.0
        for series, target in enumerate(targets):
            subset = df[df["roster_target"] == target].set_index("exposure")
            values = [float(subset.loc[e, metric]) for e in exposures]
            offsets = [
                i + (series - (len(targets) - 1) / 2) * height
                for i in range(len(exposures))
            ]
            ax.bar(
                offsets,
                values,
                width=height * 0.86,
                color=theme.series[series],
                # Labelled on the bottom panel only -- that's where the shared
                # legend is drawn from (see below).
                label=target if panel == len(metrics) - 1 else None,
            )

        # Every panel shows the same exposures in the same order, so only the
        # bottom panel needs the (long, rotated) category labels spelled out;
        # repeating them on every panel is what pushed this stacked layout
        # past its slide-box height ceiling.
        _category_axis(
            ax, list(range(len(exposures))), exposures, show_labels=ax is axes[-1]
        )
        ax.set_ylim(0, span * 1.05)
        _style(ax, theme, max_ticks=4)
        _title(ax, theme, metric.replace("_", " "))

    # Colour coding (roster target) is shared across every panel, so it is
    # drawn once, from the one panel (the bottom one) that labelled its bars
    # above -- ``legend_handles=None`` collects them from there.
    _figure_header(fig, theme, title, legend_ncols=len(targets))
    return axes


@dataclass(slots=True)
class Dashboard:
    """Handles to every figure produced by :func:`expansion_dashboard`."""

    figures: dict[str, Figure] = field(default_factory=dict)

    def savefig(self, directory: str, *, dpi: int = 160) -> list[str]:
        from pathlib import Path

        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, fig in self.figures.items():
            path = out / f"{name}.png"
            fig.savefig(
                path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight"
            )
            paths.append(str(path))
        return paths


def expansion_dashboard(
    outcome: ScenarioOutcome,
    baselines: Baselines,
    *,
    theme: VizTheme = LIGHT,
    anonymize: bool = False,
) -> Dashboard:
    """Render the standard set of charts for a single scenario."""
    dash = Dashboard()
    dash.figures["team_values_before"] = plot_team_values(
        outcome.before,
        theme=theme,
        title="Team value by component — before expansion",
        anonymize=anonymize,
    ).figure
    dash.figures["baselines"] = plot_starter_bench_baselines(
        outcome.before, baselines, theme=theme, anonymize=anonymize
    )[0].figure
    dash.figures["value_lost"] = plot_value_lost(
        outcome, theme=theme, anonymize=anonymize
    ).figure
    dash.figures["losses"] = plot_losses(outcome, theme=theme, anonymize=anonymize)[
        0
    ].figure
    dash.figures["expansion_vs_existing"] = plot_expansion_vs_existing(
        outcome, theme=theme, anonymize=anonymize
    )[0].figure
    return dash
