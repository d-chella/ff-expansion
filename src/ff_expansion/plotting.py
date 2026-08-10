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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .baselines import Baselines
from .pipeline import ScenarioOutcome
from .reporting import (
    before_after_frame,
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
    "plot_before_after",
    "plot_expansion_vs_existing",
    "plot_losses",
    "plot_scenario_comparison",
    "plot_scenario_grid",
    "plot_starter_bench_baselines",
    "plot_team_values",
    "plot_value_lost",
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
    xgrid: bool = True,
    ygrid: bool = False,
    max_ticks: int = 6,
    integer_ticks: bool = False,
) -> None:
    """Recessive axes: no chart junk, grid behind the marks.

    Tick counts are capped because thousands-separated labels are wide — in a
    narrow facet the default density runs them into each other.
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


# ---------------------------------------------------------------------------


def plot_team_values(
    valuations: Sequence[TeamValuation],
    *,
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
    title: str = "Team value by component",
) -> Axes:
    """Stacked horizontal bars: starters, bench, taxi and picks per team.

    Part-to-whole across four components, so the four categorical slots are
    used in order. Totals are direct-labelled at the end of each bar.
    """
    df = team_value_frame(valuations).sort_values("total_value")
    fig, ax = _new_axes(ax, theme, figsize=(9, 0.45 * len(df) + 2.0))

    components = [
        ("starter_value", "Starters", theme.series[0]),
        ("bench_value", "Bench", theme.series[1]),
        ("taxi_value", "Taxi", theme.series[2]),
        ("pick_value", "Picks", theme.series[3]),
    ]
    left = [0.0] * len(df)
    for column, label, color in components:
        values = df[column].tolist()
        ax.barh(
            df["team_name"],
            values,
            left=left,
            height=_BAR_HEIGHT,
            color=color,
            label=label,
            edgecolor=theme.surface,
            linewidth=_SEGMENT_GAP,
        )
        left = [a + b for a, b in zip(left, values, strict=True)]

    span = max(left) if left else 1.0
    for y, total in enumerate(left):
        ax.text(
            total + span * 0.01,
            y,
            _fmt(total),
            va="center",
            fontsize=9,
            color=theme.text_secondary,
        )

    ax.set_xlim(0, span * 1.14)
    _style(ax, theme)
    _title(ax, theme, title, "Trade value, fantasycalc dynasty units")
    # Legend below the plot: a 4-series stack has no free corner inside.
    _legend(ax, theme, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return ax


def plot_starter_bench_baselines(
    valuations: Sequence[TeamValuation],
    baselines: Baselines,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str = "Starter and bench value vs the expansion baseline",
) -> Sequence[Axes]:
    """Two small multiples with the baseline drawn as a reference rule.

    Single-series each, so one hue plus the de-emphasis gray: bars below the
    baseline are the teams the expansion ask is calibrated against.
    """
    if axes is None:
        # Deliberately NOT sharey: each panel ranks teams by its own metric, so
        # a shared categorical axis would put one panel's bars against the
        # other panel's labels.
        fig, created = plt.subplots(1, 2, figsize=(12, 0.42 * len(valuations) + 2.4))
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
        ordered = sorted(valuations, key=getter)
        names = [v.team_name for v in ordered]
        values = [getter(v) for v in ordered]
        colors = [
            theme.de_emphasis if value <= league_min else theme.series[0]
            for value in values
        ]
        y = list(range(len(ordered)))
        ax.barh(y, values, height=_BAR_HEIGHT, color=colors)
        ax.set_yticks(y, names)
        ax.set_ylim(-0.8, len(ordered) - 0.2)
        ax.axvline(
            baseline,
            color=theme.series[1],
            linewidth=2,
            linestyle=(0, (4, 3)),
            label=f"baseline {_fmt(baseline)}",
        )
        span = max(values) if values else 1.0
        for i, value in enumerate(values):
            ax.text(
                value + span * 0.015,
                i,
                _fmt(value),
                va="center",
                fontsize=8,
                color=theme.text_secondary,
            )
        ax.set_xlim(0, span * 1.18)
        _style(ax, theme)
        _title(ax, theme, label)
        _legend(ax, theme, loc="lower right", bbox_to_anchor=(1.0, -0.02))

    fig.suptitle(title, color=theme.text_primary, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return axes


def plot_value_lost(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
    show_pct: bool = True,
) -> Axes:
    """Value each existing team gave up, worst hit first.

    Magnitude on one axis, so a single-hue sequential encoding: darker bars are
    bigger losses.
    """
    df = losses_frame(outcome).sort_values("value_lost")
    fig, ax = _new_axes(ax, theme, figsize=(9, 0.42 * max(len(df), 1) + 2.0))

    values = df["value_lost"].tolist()
    top = max(values) if values and max(values) > 0 else 1.0
    ramp = theme.sequential
    colors = [ramp[min(len(ramp) - 1, int(v / top * (len(ramp) - 1)))] for v in values]

    ax.barh(df["team_name"], values, height=_BAR_HEIGHT, color=colors)
    for y, (value, pct, n) in enumerate(
        zip(values, df["pct_of_total"], df["n_lost"], strict=True)
    ):
        label = _fmt(value)
        if show_pct:
            label += f"  ({pct:.1f}% · {int(n)})"
        ax.text(
            value + top * 0.015,
            y,
            label,
            va="center",
            fontsize=9,
            color=theme.text_secondary,
        )

    ax.set_xlim(0, top * 1.25)
    _style(ax, theme)
    _title(
        ax,
        theme,
        f"Value lost per team — {outcome.name}",
        "Label shows value, share of team total, and assets lost",
    )
    fig.tight_layout()
    return ax


def plot_losses(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
    title: str | None = None,
) -> Sequence[Axes]:
    """What each existing team gave up: players on the left, value on the right.

    Two counts on two scales, so two facets rather than one chart with a second
    axis. Both panels keep the same team order — sorted by value lost — so a row
    reads straight across.
    """
    df = losses_frame(outcome).sort_values("value_lost")
    if axes is None:
        fig, created = plt.subplots(
            1, 2, figsize=(11, 0.44 * max(len(df), 1) + 2.4), sharey=True
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created)
    else:
        fig = axes[0].figure

    panels = (
        ("Players lost", "n_players_lost", "{:.0f}"),
        ("Value lost", "value_lost", "{:,.0f}"),
    )
    names = df["team_name"].tolist()
    y = list(range(len(names)))

    for panel, (label, column, fmt) in enumerate(panels):
        values = df[column].astype(float).tolist()
        span = max(values) if values and max(values) > 0 else 1.0
        ramp = theme.sequential
        colors = [
            ramp[min(len(ramp) - 1, int(v / span * (len(ramp) - 1)))] for v in values
        ]
        ax = axes[panel]
        ax.barh(y, values, height=_BAR_HEIGHT, color=colors)
        ax.set_yticks(y, names)
        for i, value in enumerate(values):
            text = fmt.format(value)
            if column == "value_lost":
                text += f"  ({df['pct_of_total'].iloc[i]:.0f}%)"
            ax.text(
                value + span * 0.02,
                i,
                text,
                va="center",
                fontsize=9,
                color=theme.text_secondary,
            )
        ax.set_xlim(0, span * 1.28)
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


def plot_before_after(
    outcome: ScenarioOutcome,
    *,
    metric: str = "total",
    theme: VizTheme = LIGHT,
    ax: Axes | None = None,
) -> Axes:
    """Dumbbell of each existing team before → after the expansion.

    ``metric`` is ``"total"``, ``"starter"`` or ``"bench"``. One hue in two
    shades — the pair is the same measure at two times, not two identities.
    """
    df = before_after_frame(outcome)
    df = df[df["total_before"] > 0].sort_values(f"{metric}_after")
    fig, ax = _new_axes(ax, theme, figsize=(9, 0.42 * max(len(df), 1) + 2.0))

    before = df[f"{metric}_before"].tolist()
    after = df[f"{metric}_after"].tolist()
    names = df["team_name"].tolist()
    y = list(range(len(names)))

    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        ax.plot(
            [b, a],
            [i, i],
            color=theme.grid,
            linewidth=2,
            zorder=1,
            solid_capstyle="round",
        )
    ax.scatter(
        before,
        y,
        s=70,
        color=theme.sequential[1],
        zorder=2,
        label="before",
        edgecolor=theme.surface,
        linewidth=1.5,
    )
    ax.scatter(
        after,
        y,
        s=70,
        color=theme.sequential[4],
        zorder=3,
        label="after",
        edgecolor=theme.surface,
        linewidth=1.5,
    )

    ax.set_yticks(y, names)
    span = max([*before, *after], default=1.0)
    # Deltas go in their own right-hand column, clear of the marks.
    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        delta = a - b
        color = theme.negative if delta < 0 else theme.text_secondary
        ax.text(
            span * 1.06,
            i,
            f"{delta:+,.0f}",
            va="center",
            fontsize=9,
            color=color,
        )
    ax.set_xlim(0, span * 1.26)
    _style(ax, theme)
    _title(
        ax,
        theme,
        f"{metric.capitalize()} value before and after — {outcome.name}",
        "After free-agent replacement; delta at right",
    )
    _legend(ax, theme, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    return ax


def plot_expansion_vs_existing(
    outcome: ScenarioOutcome,
    *,
    theme: VizTheme = LIGHT,
    axes: Sequence[Axes] | None = None,
) -> Sequence[Axes]:
    """Where the new teams land against the existing league's spread.

    One facet per metric, each on its own scale — total, starter and bench
    value differ by an order of magnitude, and putting them on one axis (or on
    twin axes) would invite false comparisons. The existing teams are context
    in the de-emphasis gray; the expansion teams are the point, so they carry
    the accent hue.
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
        # Nudge labels apart when two new teams land on nearly the same value.
        last = None
        for value in new:
            y = value
            if last is not None and abs(y - last) < span * 0.06:
                y = last + span * 0.06
            last = y
            ax.text(
                0.06,
                y,
                _fmt(value),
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
    """
    df = compare_scenarios(outcomes).set_index("scenario")
    if axes is None:
        fig, created = plt.subplots(
            1,
            len(metrics),
            figsize=(4.2 * len(metrics), 0.45 * len(df) + 2.2),
            sharey=True,
        )
        fig.patch.set_facecolor(theme.surface)
        axes = list(created) if len(metrics) > 1 else [created]
    else:
        fig = axes[0].figure

    for ax, metric in zip(axes, metrics, strict=True):
        series = df[metric].sort_values()
        ax.barh(
            series.index.tolist(),
            series.tolist(),
            height=_BAR_HEIGHT,
            color=theme.series[0],
        )
        span = max(series.tolist(), default=1.0) or 1.0
        for y, value in enumerate(series.tolist()):
            ax.text(
                value + span * 0.02,
                y,
                _fmt(value),
                va="center",
                fontsize=8,
                color=theme.text_secondary,
            )
        ax.set_xlim(0, span * 1.25)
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
            ax.barh(
                offsets,
                values,
                height=height * 0.86,
                color=theme.series[series],
                label=target if panel == 0 else None,
            )
            for y, value in zip(offsets, values, strict=True):
                ax.text(
                    value + span * 0.02,
                    y,
                    _fmt(value),
                    va="center",
                    fontsize=7.5,
                    color=theme.text_secondary,
                )

        ax.set_yticks(
            range(len(exposures)), exposures if panel == 0 else [""] * len(exposures)
        )
        ax.set_xlim(0, span * 1.24)
        ax.invert_yaxis()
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
) -> Dashboard:
    """Render the standard set of charts for a single scenario."""
    dash = Dashboard()
    dash.figures["team_values_before"] = plot_team_values(
        outcome.before, theme=theme, title="Team value by component — before expansion"
    ).figure
    dash.figures["baselines"] = plot_starter_bench_baselines(
        outcome.before, baselines, theme=theme
    )[0].figure
    dash.figures["value_lost"] = plot_value_lost(outcome, theme=theme).figure
    dash.figures["before_after"] = plot_before_after(outcome, theme=theme).figure
    dash.figures["expansion_vs_existing"] = plot_expansion_vs_existing(
        outcome, theme=theme
    )[0].figure
    return dash
