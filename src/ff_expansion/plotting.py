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
    """
    if isinstance(target, Figure):
        fig = target
    elif isinstance(target, Axes):
        fig = target.figure
    else:
        fig = next(iter(target)).figure

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    return path


def _new_axes(
    ax: Axes | None, theme: VizTheme, *, figsize: tuple[float, float]
) -> tuple[Figure, Axes]:
    if ax is not None:
        return ax.figure, ax
    fig, new_ax = plt.subplots(figsize=figsize)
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


def _category_axis(ax: Axes, positions: Sequence[float], names: Sequence[str]) -> None:
    """Team (or category) names along the x axis, angled so they never collide.

    Angled rather than horizontal because team names are long and a league of
    eight would otherwise overlap at any readable font size.
    """
    ax.set_xticks(list(positions), list(names), rotation=35, ha="right")
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.set_xlim(-0.7, (max(positions) if positions else 0) + 0.7)


def _value_labels(
    ax: Axes,
    positions: Sequence[float],
    values: Sequence[float],
    theme: VizTheme,
    span: float,
    *,
    fontsize: int = 8,
    skip_zero: bool = True,
) -> None:
    """Direct labels sitting just above each bar."""
    for x, value in zip(positions, values, strict=True):
        if skip_zero and value <= 0:
            continue
        ax.text(
            x,
            value + span * 0.02,
            _fmt(value),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=theme.text_secondary,
        )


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


def _legend_below(ax: Axes, theme: VizTheme, *, ncols: int = 2) -> None:
    """Legend under the axes, clear of the angled category labels.

    The offset has to sit below the rotated tick labels, which are far taller
    than a horizontal label would be — anchoring at the axes edge puts the
    legend straight through the team names.
    """
    _legend(
        ax,
        theme,
        ncols=ncols,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
    )


def _bar_figsize(n_categories: int, *, panels: int = 1, height: float = 5.0):
    """Wide enough that angled team labels have somewhere to go."""
    width = max(4.5, 0.62 * n_categories + 2.2) * panels
    return (min(width, 20.0), height)


@dataclass(frozen=True, slots=True)
class _AnonymousLabels:
    """Output of :func:`_anonymous_labels`: labels plus the draw order."""

    labels: list[str]
    """``Current N`` / ``Expansion N`` per row, aligned to the input order."""
    order: list[int]
    """Row indices descending by value — left-to-right draw order for vertical
    bars, so the tallest is leftmost."""


def _anonymous_labels(
    values: Sequence[float], is_expansion: Sequence[bool]
) -> _AnonymousLabels:
    """``Current N`` / ``Expansion N`` labels, ranked by value within each group.

    Rank 1 is the highest value in its group — current and expansion teams are
    ranked separately, so the same real team can carry a different number, or
    switch groups entirely, from one chart to the next. That's intended: it's
    what makes the labelling anonymous rather than a fixed alias.
    """
    n = len(values)
    order = sorted(range(n), key=lambda i: -values[i])
    rank: dict[int, int] = {}
    for group in (False, True):
        members = sorted(
            (i for i in range(n) if is_expansion[i] == group),
            key=lambda i: values[i],
            reverse=True,
        )
        rank.update({i: position + 1 for position, i in enumerate(members)})
    labels = [
        f"Expansion {rank[i]}" if is_expansion[i] else f"Current {rank[i]}"
        for i in range(n)
    ]
    return _AnonymousLabels(labels=labels, order=order)


# ---------------------------------------------------------------------------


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
    owns), so the bar total equals ``total_value`` exactly. Totals are
    direct-labelled at the end of each bar.

    ``expansion_roster_ids`` identifies which rows are expansion teams for
    ``anonymize``; teams not listed (the default: none) are labelled as
    current teams.
    """
    df = team_value_frame(valuations)
    is_expansion = df["roster_id"].isin(set(expansion_roster_ids or ())).tolist()
    anon = _anonymous_labels(df["total_value"].tolist(), is_expansion)
    df = df.iloc[anon.order].reset_index(drop=True)
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )
    fig, ax = _new_axes(ax, theme, figsize=_bar_figsize(len(df)))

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
    _value_labels(ax, x, bottom, theme, span, fontsize=9)
    _category_axis(ax, x, names)
    ax.set_ylim(0, span * 1.12)
    _style(ax, theme)
    _title(ax, theme, title, "Trade value, fantasycalc dynasty units")
    # Legend below the plot, consistent with the other stacked-bar charts here.
    _legend_below(ax, theme)
    fig.tight_layout()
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
        # Deliberately NOT sharey: each panel ranks teams by its own metric, so
        # a shared categorical axis would put one panel's bars against the
        # other panel's labels.
        fig, created = plt.subplots(
            1, 2, figsize=_bar_figsize(len(valuations), panels=2)
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    expansion_ids = set(expansion_roster_ids or ())
    is_expansion = [v.roster_id in expansion_ids for v in valuations]
    panels = (
        ("Starters", lambda v: v.starter_value, "starter_baseline"),
        ("Bench", lambda v: v.bench_value, "bench_baseline"),
    )

    for ax, (label, getter, baseline_attr) in zip(axes, panels, strict=True):
        values_all = [getter(v) for v in valuations]
        anon = _anonymous_labels(values_all, is_expansion)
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
        _value_labels(ax, x, values, theme, span)
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.16)
        _style(ax, theme)
        _title(ax, theme, label)
        if baselines is not None:
            _legend_below(ax, theme, ncols=1)

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return axes


def plot_value_with_extras(
    valuations: Sequence[TeamValuation],
    *,
    expansion_roster_ids: Collection[int] | None = None,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "Value including assets held outside the active roster",
    anonymize: bool = False,
) -> Sequence[Axes]:
    """Starters and total, each with taxi players and picks stacked on top.

    The development slot hands the expansion teams assets that deliberately sit
    outside the active roster, so they never reach starter or bench value. This
    is where they show up: the solid bar is the roster, the lighter segment on
    top is what the new team holds beside it, and the label is the two together.

    Only the expansion teams' extras are counted. The existing teams are shown
    on their rosters alone, because the question is what the new teams gained,
    not how deep an established taxi squad and a decade of picks run — stacking
    those on would swamp the comparison rather than inform it.
    """
    panels = (
        ("Starters + extras", "starter_value"),
        ("Total + extras", "total_value"),
    )
    if axes is None:
        fig, created = plt.subplots(
            1, 2, figsize=_bar_figsize(len(valuations), panels=2)
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    expansion_ids = set(expansion_roster_ids or ())
    is_expansion = [v.roster_id in expansion_ids for v in valuations]

    for ax, (label, base_attr) in zip(axes, panels, strict=True):
        totals_all = [
            getattr(v, base_attr) + _expansion_extras(v, expansion_ids)
            for v in valuations
        ]
        anon = _anonymous_labels(totals_all, is_expansion)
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
        _value_labels(ax, x, totals, theme, span)
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.14)
        _style(ax, theme, max_ticks=5)
        _title(ax, theme, label)
        if ax is axes[0]:
            # Built by hand: the roster bars carry one colour per team, so
            # matplotlib's own handle would show whichever team happens to be
            # leftmost and label it "Roster".
            _legend(
                ax,
                theme,
                handles=[
                    Patch(facecolor=theme.de_emphasis, label="Current team roster"),
                    Patch(facecolor=theme.series[0], label="Expansion team roster"),
                    Patch(
                        facecolor=theme.sequential[0],
                        label="Development assets (taxi / picks)",
                    ),
                ],
                ncols=3,
                loc="upper center",
                # Anchored past the right edge of the left panel so the legend
                # centres under the pair rather than under one of them.
                bbox_to_anchor=(1.05, -0.28),
            )

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
    whole chart would be meaningless.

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

    fig, ax = _new_axes(
        ax,
        theme,
        figsize=(min(16.0, max(9.0, 0.55 * len(positions) * n_teams + 3.0)), 5.6),
    )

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

    if baselines is not None:
        for group, position in enumerate(positions):
            floor = baselines.positional_starter_averages.get(position)
            if floor is None:
                continue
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
        handles.append(
            Line2D(
                [],
                [],
                color=theme.series[1],
                linewidth=2,
                linestyle=(0, (4, 3)),
                label="positional baseline",
            )
        )
    ax.set_xticks(range(len(positions)), positions)
    ax.set_xlim(-0.6, len(positions) - 0.4)
    ax.set_ylim(0, span * 1.1)
    _style(ax, theme)
    _title(ax, theme, title, "Mean value of the starters a team fields there")
    _legend(
        ax,
        theme,
        handles=handles,
        ncols=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.tight_layout()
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
    is_expansion = (df["source"] == "free_agency").tolist()
    anon = _anonymous_labels(df[value_column].tolist(), is_expansion)
    df = df.iloc[anon.order].reset_index(drop=True)
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )
    colors = [
        theme.series[0] if s == "free_agency" else theme.de_emphasis
        for s in df["source"]
    ]

    fig, ax = _new_axes(ax, theme, figsize=_bar_figsize(max(len(df), 1)))

    values = df[value_column].tolist()
    span = max(values) if values else 1.0
    x = list(range(len(values)))
    ax.bar(x, values, width=_BAR_HEIGHT, color=colors)
    _value_labels(ax, x, values, theme, span, fontsize=9)
    _category_axis(ax, x, names)
    ax.set_ylim(0, span * 1.12)
    _style(ax, theme)
    _title(ax, theme, title, subtitle)
    fig.tight_layout()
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
        fig, created = plt.subplots(1, 3, figsize=_bar_figsize(n_rows, panels=3))
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    for ax, (tier_key, label) in zip(axes, tiers, strict=True):
        sub = df[(df["tier"] == tier_key) | (df["source"] == "free_agency")]
        sub = sub.reset_index(drop=True)
        is_expansion = (sub["source"] == "free_agency").tolist()
        anon = _anonymous_labels(sub["value"].tolist(), is_expansion)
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
        _value_labels(ax, x, values, theme, span)
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.16)
        _style(ax, theme, max_ticks=5)
        _title(ax, theme, label)

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
    derived from them), so ``anonymize`` always labels every row ``Current N``
    — there is no expansion group to split out.
    """
    if axes is None:
        # Deliberately NOT sharey: each panel ranks teams by its own metric, so
        # a shared categorical axis would put one panel's bars against the
        # other panel's labels.
        fig, created = plt.subplots(
            1, 2, figsize=_bar_figsize(len(valuations), panels=2)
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
        anon = _anonymous_labels(values_all, [False] * len(valuations))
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
        _value_labels(ax, x, values, theme, span)
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.16)
        _style(ax, theme)
        _title(ax, theme, label)
        _legend_below(ax, theme, ncols=1)

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return axes


def plot_value_lost(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
    show_pct: bool = True,
    title: str | None = None,
    subtitle: str | None = None,
    anonymize: bool = False,
) -> Axes:
    """Value each existing team gave up, worst hit first.

    Magnitude on one axis, so a single-hue sequential encoding: darker bars are
    bigger losses. Every row here is a pre-expansion team (expansion teams have
    nothing to lose yet), so ``anonymize`` always labels rows ``Current N``.

    ``show_pct=False`` labels each bar with the value alone. Use it where a
    rule takes the same number of players from everyone, or where several of
    these charts are read side by side and the extra numbers only get in the
    way of comparing the bars.

    ``title`` and ``subtitle`` override the headings. Both default to
    describing the scenario and the bar labels; pass ``subtitle=""`` to drop
    the second line, and a ``title`` containing a newline to use the space it
    frees for a scenario name too long to sit on one line.
    """
    df = losses_frame(outcome)
    anon = _anonymous_labels(df["value_lost"].tolist(), [False] * len(df))
    df = df.iloc[anon.order].reset_index(drop=True)
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )

    fig, ax = _new_axes(ax, theme, figsize=_bar_figsize(max(len(df), 1)))

    values = df["value_lost"].tolist()
    top = max(values) if values and max(values) > 0 else 1.0
    ramp = theme.sequential
    colors = [ramp[min(len(ramp) - 1, int(v / top * (len(ramp) - 1)))] for v in values]

    x = list(range(len(values)))
    ax.bar(x, values, width=_BAR_HEIGHT, color=colors)
    for pos, (value, pct, n) in zip(
        x, zip(values, df["pct_of_total"], df["n_lost"], strict=True), strict=True
    ):
        label = _fmt(value)
        if show_pct:
            label += f"\n({pct:.1f}% · {int(n)})"
        ax.text(
            pos,
            value + top * 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            color=theme.text_secondary,
        )

    _category_axis(ax, x, names)
    ax.set_ylim(0, top * 1.24)
    _style(ax, theme)
    if subtitle is None:
        subtitle = (
            "Label shows value, share of team total, and assets lost"
            if show_pct
            else "Label shows value lost"
        )
    _title(ax, theme, title or f"Value lost per team — {outcome.name}", subtitle)
    fig.tight_layout()
    return ax


def plot_losses(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str | None = None,
    show_pct: bool = True,
    anonymize: bool = False,
) -> Sequence[Axes]:
    """What each existing team gave up: players on the left, value on the right.

    Two counts on two scales, so two facets rather than one chart with a second
    axis. Both panels keep the same team order — sorted by value lost — so a row
    reads straight across; anonymized labels follow that same value-lost
    ranking in both panels for the same reason. Every row here is a
    pre-expansion team, so ``anonymize`` always labels rows ``Current N``.

    ``show_pct=False`` labels the value bars with the value alone. Worth doing
    when several of these charts are read side by side: the share of a team's
    total is a second number on a second scale, and it competes with the
    comparison the row of charts is there to make.
    """
    df = losses_frame(outcome)
    anon = _anonymous_labels(df["value_lost"].tolist(), [False] * len(df))
    df = df.iloc[anon.order].reset_index(drop=True)
    if axes is None:
        fig, created = plt.subplots(
            1, 2, figsize=_bar_figsize(max(len(df), 1), panels=2)
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    panels = (
        ("Players lost", "n_players_lost", "{:.0f}"),
        ("Value lost", "value_lost", "{:,.0f}"),
    )
    names = (
        [anon.labels[i] for i in anon.order] if anonymize else df["team_name"].tolist()
    )
    y = list(range(len(names)))

    for panel, (label, column, fmt) in enumerate(panels):
        values = df[column].astype(float).tolist()
        span = max(values) if values and max(values) > 0 else 1.0
        ramp = theme.sequential
        colors = [
            ramp[min(len(ramp) - 1, int(v / span * (len(ramp) - 1)))] for v in values
        ]
        ax = axes[panel]
        ax.bar(y, values, width=_BAR_HEIGHT, color=colors)
        _category_axis(ax, y, names)
        for i, value in enumerate(values):
            text = fmt.format(value)
            if show_pct and column == "value_lost":
                text += f"\n({df['pct_of_total'].iloc[i]:.0f}%)"
            ax.text(
                i,
                value + span * 0.02,
                text,
                ha="center",
                va="bottom",
                fontsize=8,
                color=theme.text_secondary,
            )
        ax.set_ylim(0, span * 1.22)
        # Player counts are whole numbers; fractional ticks would be nonsense.
        _style(ax, theme, max_ticks=5, integer_ticks=column == "n_players_lost")
        _title(ax, theme, label)

    fig.suptitle(
        title or f"What each team gives up — {outcome.name}",
        color=theme.text_primary,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
    only touches the expansion dots: their value labels get an ``Expansion N``
    prefix, ranked within that panel's own metric (highest value is 1).
    """
    metrics = (
        ("Total value", lambda v: v.total_value),
        ("Starter value", lambda v: v.starter_value),
        ("Bench value", lambda v: v.bench_value),
    )
    if axes is None:
        fig, created = plt.subplots(1, len(metrics), figsize=(11, 4.8))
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
        new_labels = (
            _anonymous_labels(new, [True] * len(new)).labels if anonymize else None
        )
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
    fig.tight_layout(rect=(0, 0, 1, 0.94))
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

    Every panel keeps the order ``outcomes`` was given in, rather than ranking
    each metric independently. The facets share one categorical axis, so a
    scenario has to sit in the same place in all of them: sorting per panel puts
    the same scenario in three different positions and makes reading across
    them a lookup rather than a glance.

    No ``anonymize`` parameter: the y-axis is scenario names, not teams, so
    there's no team identity here to anonymize.
    """
    df = compare_scenarios(outcomes).set_index("scenario")
    if axes is None:
        fig, created = plt.subplots(
            1,
            len(metrics),
            figsize=_bar_figsize(len(df), panels=len(metrics)),
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created) if len(metrics) > 1 else [created]
    else:
        fig = axes[0].figure

    names = df.index.tolist()
    x = list(range(len(names)))
    for ax, metric in zip(axes, metrics, strict=True):
        values = df[metric].tolist()
        ax.bar(x, values, width=_BAR_HEIGHT, color=theme.series[0])
        span = max(values, default=1.0) or 1.0
        _value_labels(ax, x, values, theme, span)
        _category_axis(ax, x, names)
        ax.set_ylim(0, span * 1.18)
        _style(ax, theme)
        _title(ax, theme, metric.replace("_", " "))

    fig.suptitle(
        "Scenario comparison", color=theme.text_primary, fontsize=13, x=0.01, ha="left"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
        fig, created = plt.subplots(
            1,
            len(metrics),
            figsize=(4.6 * len(metrics), 0.55 * len(exposures) * len(targets) + 2.6),
        )
        fig.patch.set_facecolor(theme.surface)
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
                label=target if panel == 0 else None,
            )
            for x, value in zip(offsets, values, strict=True):
                ax.text(
                    x,
                    value + span * 0.02,
                    _fmt(value),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=theme.text_secondary,
                )

        _category_axis(ax, list(range(len(exposures))), exposures)
        ax.set_ylim(0, span * 1.2)
        _style(ax, theme, max_ticks=4)
        _title(ax, theme, metric.replace("_", " "))
        if panel == 0:
            _legend(
                ax,
                theme,
                ncols=len(targets),
                loc="upper left",
                bbox_to_anchor=(0.0, -0.04),
            )

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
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
