"""Chart rendering, anonymisation and dashboard composition for plotting.py."""

from __future__ import annotations

import re

import matplotlib
import pytest
from PIL import Image

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ff_expansion import plotting
from ff_expansion.config import RosterTarget
from ff_expansion.pipeline import run_scenario_grid
from ff_expansion.plotting import DARK, LIGHT, VizTheme
from ff_expansion.scenarios import STANDARD_EXPOSURES, ProtectStrategy

THEMES: tuple[VizTheme, ...] = (LIGHT, DARK)

_RANK_SUFFIX = re.compile(r"^Rank (\d+)$")


@pytest.fixture
def outcome(analysis):
    """A standard scenario: protect starters, expand each new team to 6 players."""
    return analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.of(6)
    )


@pytest.fixture(autouse=True)
def _close_figures():
    """Every test draws at least one figure; don't let them pile up."""
    yield
    plt.close("all")


def _texts(ax) -> list[str]:
    """Every piece of text drawn on an axes: tick labels plus free text artists."""
    return [t.get_text() for t in ax.get_xticklabels() if t.get_text()] + [
        t.get_text() for t in ax.texts if t.get_text()
    ]


def _real_team_names(valuations) -> set[str]:
    return {v.team_name for v in valuations}


def _contains_any(haystacks: list[str], needles: set[str]) -> bool:
    return any(needle in text for text in haystacks for needle in needles)


def _value_label_texts(ax) -> list[str]:
    """Free-text artists drawn over the bars themselves, excluding the title
    and subtitle -- those are always axes-relative (``transform=ax.transAxes``,
    see ``_title``), value labels are always plotted in data coordinates."""
    return [
        t.get_text()
        for t in ax.texts
        if t.get_text() and t.get_transform() != ax.transAxes
    ]


# ---------------------------------------------------------------------------
# Renders in both themes without raising.


@pytest.mark.parametrize("theme", THEMES)
def test_plot_team_values_renders(analysis, theme):
    ax = plotting.plot_team_values(analysis.snapshot.valuations, theme=theme)
    assert ax.figure is not None


@pytest.mark.parametrize("theme", THEMES)
def test_plot_league_landscape_renders(analysis, theme):
    axes = plotting.plot_league_landscape(analysis.snapshot.valuations, theme=theme)
    assert len(axes) == 3


def test_plot_league_landscape_panels_rank_on_their_own_metric(analysis):
    valuations = analysis.snapshot.valuations
    axes = plotting.plot_league_landscape(valuations)
    getters = (
        lambda v: v.total_value,
        lambda v: v.starter_value,
        lambda v: v.bench_value,
    )
    for ax, getter in zip(axes, getters, strict=True):
        names = [t.get_text() for t in ax.get_xticklabels()]
        expected = [v.team_name for v in sorted(valuations, key=getter, reverse=True)]
        assert names == expected


def test_plot_league_landscape_draws_no_baseline_and_no_bar_labels(analysis):
    """The one chart that stays unlabelled even when named: it is read as
    shape, not as a table, so neither a reference rule nor per-bar values
    belong on it."""
    axes = plotting.plot_league_landscape(analysis.snapshot.valuations)
    for ax in axes:
        assert _value_label_texts(ax) == []
        assert ax.get_legend() is None
        assert list(ax.lines) == []


def test_plot_league_landscape_colors_expansion_teams_apart(outcome):
    """Given expansion teams, the chart splits them out by colour the way the
    other post-expansion charts do."""
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    axes = plotting.plot_league_landscape(
        outcome.after, expansion_roster_ids=expansion_ids
    )
    for ax in axes:
        colors = {bar.get_facecolor() for bar in ax.containers[0]}
        assert len(colors) == 2, "expansion and existing teams share a color"


def test_plot_league_landscape_is_one_colour_without_expansion_teams(analysis):
    """The pre-expansion case: nothing is the point yet, so nothing is
    singled out."""
    axes = plotting.plot_league_landscape(analysis.snapshot.valuations)
    for ax in axes:
        assert len({bar.get_facecolor() for bar in ax.containers[0]}) == 1


def test_plot_league_landscape_anonymize_hides_real_names(analysis):
    valuations = analysis.snapshot.valuations
    real_names = _real_team_names(valuations)
    axes = plotting.plot_league_landscape(valuations, anonymize=True)
    for ax in axes:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert not _contains_any(labels, real_names)
        assert labels == [f"Rank {i + 1}" for i in range(len(valuations))]


@pytest.mark.parametrize("theme", THEMES)
def test_plot_starter_bench_baselines_renders(analysis, theme):
    axes = plotting.plot_starter_bench_baselines(
        analysis.snapshot.valuations, analysis.baselines, theme=theme
    )
    assert len(axes) == 2


@pytest.mark.parametrize("theme", THEMES)
def test_plot_starter_bench_values_renders(outcome, analysis, theme):
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    axes = plotting.plot_starter_bench_values(
        outcome.after,
        expansion_roster_ids=expansion_ids,
        baselines=analysis.baselines,
        theme=theme,
    )
    assert len(axes) == 2
    # One bar per team in each panel.
    for ax in axes:
        assert len(ax.get_xticklabels()) == len(outcome.after)


def test_plot_starter_bench_values_needs_no_baselines(outcome):
    """The reference rule is optional; without it there is no legend to draw."""
    axes = plotting.plot_starter_bench_values(outcome.after)
    assert len(axes) == 2
    assert all(ax.get_legend() is None for ax in axes)


def test_plot_starter_bench_values_colors_expansion_teams_apart(outcome):
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    axes = plotting.plot_starter_bench_values(
        outcome.after, expansion_roster_ids=expansion_ids
    )
    for ax in axes:
        colors = {bar.get_facecolor() for bar in ax.containers[0]}
        assert len(colors) == 2, "expansion and existing teams share a color"


def test_plot_starter_bench_values_anonymize_ranks_every_team_together(outcome):
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    # The fixture's expansion teams are already called "Expansion N", so only
    # the existing teams' names are meaningful to check for here.
    real_names = _real_team_names(outcome.after_existing)
    axes = plotting.plot_starter_bench_values(
        outcome.after, expansion_roster_ids=expansion_ids, anonymize=True
    )
    for ax in axes:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert not _contains_any(labels, real_names)
        # One ranking across both groups: 1..N with nothing repeated, so the
        # label alone never says which side of the expansion a bar is on.
        assert labels == [f"Rank {i + 1}" for i in range(len(outcome.after))]


@pytest.mark.parametrize("theme", THEMES)
def test_plot_value_lost_renders(outcome, theme):
    ax = plotting.plot_value_lost(outcome, theme=theme)
    assert ax.figure is not None


@pytest.mark.parametrize("theme", THEMES)
def test_plot_losses_renders(outcome, theme):
    axes = plotting.plot_losses(outcome, theme=theme)
    assert len(axes) == 2


@pytest.mark.parametrize("theme", THEMES)
def test_plot_expansion_vs_existing_renders(outcome, theme):
    axes = plotting.plot_expansion_vs_existing(outcome, theme=theme)
    assert len(axes) == 3


@pytest.mark.parametrize("theme", THEMES)
def test_plot_scenario_comparison_renders(analysis, theme):
    outcomes = analysis.run_all(
        {"protect": ProtectStrategy(protect_starters=True)},
        roster_target=RosterTarget.of(5),
    )
    axes = plotting.plot_scenario_comparison(outcomes, theme=theme)
    assert len(axes) == 3


@pytest.mark.parametrize("theme", THEMES)
def test_plot_scenario_grid_renders(analysis, theme):
    targets = {
        "starters": RosterTarget.starters(),
        "full": RosterTarget.full(),
    }
    grid = run_scenario_grid(analysis, STANDARD_EXPOSURES()[:2], targets)
    axes = plotting.plot_scenario_grid(grid, theme=theme)
    assert len(axes) == 3


@pytest.mark.parametrize("theme", THEMES)
def test_expansion_dashboard_renders(outcome, analysis, theme):
    dash = plotting.expansion_dashboard(outcome, analysis.baselines, theme=theme)
    assert set(dash.figures) == {
        "team_values_before",
        "baselines",
        "value_lost",
        "losses",
        "expansion_vs_existing",
    }


# ---------------------------------------------------------------------------
# plot_team_values: exactly two stacked series, bar totals equal total_value.


def test_plot_team_values_draws_exactly_two_series(analysis):
    valuations = analysis.snapshot.valuations
    ax = plotting.plot_team_values(valuations)
    containers = ax.containers
    assert len(containers) == 2
    assert [c.get_label() for c in containers] == ["Starters", "Bench"]

    totals = [
        starter_patch.get_height() + bench_patch.get_height()
        for starter_patch, bench_patch in zip(
            containers[0].patches, containers[1].patches, strict=True
        )
    ]
    expected = sorted((v.total_value for v in valuations), reverse=True)
    assert totals == pytest.approx(expected)


def test_plot_team_values_bar_total_matches_full_value_when_they_differ(analysis):
    """total_value excludes taxi/picks; the bar tracks total_value, not full_value."""
    valuations = analysis.snapshot.valuations
    assert any(v.full_value > v.total_value for v in valuations), (
        "fixture should include picks/taxi so this assertion is meaningful"
    )
    ax = plotting.plot_team_values(valuations)
    containers = ax.containers
    totals = [
        s.get_height() + b.get_height()
        for s, b in zip(containers[0].patches, containers[1].patches, strict=True)
    ]
    expected_total = sorted((v.total_value for v in valuations), reverse=True)
    expected_full = sorted((v.full_value for v in valuations), reverse=True)
    assert totals == pytest.approx(expected_total)
    assert totals != pytest.approx(expected_full)


# ---------------------------------------------------------------------------
# _anonymous_labels: the shared helper, tested directly.


def test_anonymous_labels_rank_the_whole_chart_highest_first():
    values = [500.0, 450.0, 400.0, 300.0]
    result = plotting._anonymous_labels(values)
    assert result.labels == ["Rank 1", "Rank 2", "Rank 3", "Rank 4"]
    # Draw order is descending by value: the tallest bar is drawn leftmost.
    assert result.order == [0, 1, 2, 3]


def test_anonymous_labels_rank_by_value_not_input_order():
    values = [10.0, 30.0, 20.0]
    result = plotting._anonymous_labels(values)
    # value 30 (index 1) is the highest -> rank 1
    assert result.labels == ["Rank 3", "Rank 1", "Rank 2"]
    assert result.order == [1, 2, 0]


# ---------------------------------------------------------------------------
# Anonymised charts: no real names leak, Rank N labels present, numbering
# follows value rank, highest value visually leftmost.


def test_plot_team_values_anonymize_hides_real_names(analysis):
    valuations = analysis.snapshot.valuations
    real_names = _real_team_names(valuations)
    ax = plotting.plot_team_values(valuations, anonymize=True)
    texts = _texts(ax)
    assert not _contains_any(texts, real_names)
    assert any(_RANK_SUFFIX.match(t) for t in texts)


def test_plot_team_values_anonymize_ranks_across_both_groups(outcome):
    valuations = [*outcome.after_existing, *outcome.after_expansion]
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    ax = plotting.plot_team_values(
        valuations, expansion_roster_ids=expansion_ids, anonymize=True
    )
    actual_labels = [t.get_text() for t in ax.get_xticklabels()]

    values = [v.total_value for v in valuations]
    expected = plotting._anonymous_labels(values)
    expected_labels_in_order = [expected.labels[i] for i in expected.order]

    assert actual_labels == expected_labels_in_order
    # One shared ranking, so the labels read 1..N left to right regardless of
    # which teams are expansion teams.
    assert actual_labels == [f"Rank {i + 1}" for i in range(len(valuations))]


def test_plot_starter_bench_baselines_anonymize_hides_real_names(analysis):
    valuations = analysis.snapshot.valuations
    real_names = _real_team_names(valuations)
    axes = plotting.plot_starter_bench_baselines(
        valuations, analysis.baselines, anonymize=True
    )
    for ax in axes:
        texts = _texts(ax)
        assert not _contains_any(texts, real_names)
        assert any(_RANK_SUFFIX.match(t) for t in texts)
    # Leftmost bar in the "Starters" panel is the team with the most starter value.
    top_label = axes[0].get_xticklabels()[0].get_text()
    assert top_label == "Rank 1"


def test_plot_value_lost_anonymize_hides_real_names_and_orders_topmost(outcome):
    real_names = _real_team_names(outcome.before)
    ax = plotting.plot_value_lost(outcome, anonymize=True)
    texts = _texts(ax)
    assert not _contains_any(texts, real_names)
    assert any(_RANK_SUFFIX.match(t) for t in texts)
    # The team that lost the most value is visually leftmost.
    top_label = ax.get_xticklabels()[0].get_text()
    assert top_label == "Rank 1"


def test_plot_losses_anonymize_shares_one_order_across_panels(outcome):
    real_names = _real_team_names(outcome.before)
    axes = plotting.plot_losses(outcome, anonymize=True)
    # One order, computed once from value lost and applied to both panels, so
    # a team sits at the same x position whichever panel you look at.
    per_panel = [[t.get_text() for t in ax.get_xticklabels()] for ax in axes]
    assert per_panel[0] == per_panel[1]
    labels = per_panel[0]
    assert labels
    assert not _contains_any(labels, real_names)
    assert labels[0] == "Rank 1"
    for ax in axes:
        assert not _contains_any(_texts(ax), real_names)


# ---------------------------------------------------------------------------
# Module-wide invariant: no bar chart draws a value/percentage label over its
# bars, named or anonymized. A slide-ready figure reads its magnitudes from
# bar height/colour and the axis, not from printed numbers competing with the
# bars for space. plot_expansion_vs_existing is the one documented exception
# (a strip/dot chart, where the dot label is the only quantitative readout),
# so it is covered by its own tests instead of this one.


def _chart_axes(chart_key, outcome, analysis):
    """Build one of the standard charts and return its list of axes."""
    return list(_CHART_CASES[chart_key](outcome, analysis))


_CHART_CASES = {
    "team_values": lambda o, a: [plotting.plot_team_values(o.after)],
    "team_values_anon": lambda o, a: [
        plotting.plot_team_values(o.after, anonymize=True)
    ],
    "starter_bench_values": lambda o, a: plotting.plot_starter_bench_values(o.after),
    "starter_bench_values_anon": lambda o, a: plotting.plot_starter_bench_values(
        o.after, anonymize=True
    ),
    "starter_bench_baselines": lambda o, a: plotting.plot_starter_bench_baselines(
        o.before, a.baselines
    ),
    "starter_bench_baselines_anon": lambda o, a: plotting.plot_starter_bench_baselines(
        o.before, a.baselines, anonymize=True
    ),
    "value_with_extras": lambda o, a: plotting.plot_value_with_extras(o.after),
    "value_with_extras_anon": lambda o, a: plotting.plot_value_with_extras(
        o.after, anonymize=True
    ),
    "value_lost": lambda o, a: [plotting.plot_value_lost(o)],
    "value_lost_anon": lambda o, a: [plotting.plot_value_lost(o, anonymize=True)],
    "losses": lambda o, a: plotting.plot_losses(o),
    "losses_anon": lambda o, a: plotting.plot_losses(o, anonymize=True),
    "league_landscape": lambda o, a: plotting.plot_league_landscape(
        a.snapshot.valuations
    ),
    "positional_starter_values": lambda o, a: [
        plotting.plot_positional_starter_values(
            __import__(
                "ff_expansion.reporting", fromlist=["x"]
            ).positional_starter_comparison(o),
            phase="after",
        )
    ],
    "scenario_comparison": lambda o, a: plotting.plot_scenario_comparison(
        a.run_all(
            {"protect": ProtectStrategy(protect_starters=True)},
            roster_target=RosterTarget.of(5),
        )
    ),
    "scenario_grid": lambda o, a: plotting.plot_scenario_grid(
        run_scenario_grid(
            a,
            STANDARD_EXPOSURES()[:2],
            {"starters": RosterTarget.starters(), "full": RosterTarget.full()},
        )
    ),
    "expansion_vs_existing": lambda o, a: plotting.plot_expansion_vs_existing(o),
}

# Every chart above except the documented strip-chart exception.
_BAR_CHART_KEYS = [k for k in _CHART_CASES if k != "expansion_vs_existing"]

# The subset with more than one panel -- used by the stacking test below.
_MULTI_PANEL_KEYS = [
    "starter_bench_values",
    "starter_bench_values_anon",
    "starter_bench_baselines",
    "starter_bench_baselines_anon",
    "value_with_extras",
    "value_with_extras_anon",
    "losses",
    "losses_anon",
    "league_landscape",
    "scenario_comparison",
    "scenario_grid",
]


@pytest.mark.parametrize("chart_key", _BAR_CHART_KEYS)
def test_no_chart_draws_text_over_its_bars(outcome, analysis, chart_key):
    """Colour, position and the axis carry every magnitude here now; a bare
    value label would (for a named chart) just be redundant with the axis,
    and (for an anonymized chart) would re-identify a real team just as
    surely as its name would to anyone who knows the league."""
    for ax in _chart_axes(chart_key, outcome, analysis):
        assert _value_label_texts(ax) == []


@pytest.mark.parametrize("chart_key", list(_CHART_CASES))
def test_figures_fit_the_slide_box(outcome, analysis, chart_key):
    """Every figure here is meant to drop into a single column of a 16:9
    slide (13.333in x 7.5in) without PowerPoint rescaling it."""
    axes = _chart_axes(chart_key, outcome, analysis)
    width, height = axes[0].figure.get_size_inches()
    assert width <= plotting.MAX_WIDTH + 1e-9
    assert height <= plotting.MAX_HEIGHT + 1e-9


@pytest.mark.parametrize("chart_key", list(_CHART_CASES))
def test_saved_figures_fit_the_slide_box(outcome, analysis, chart_key, tmp_path):
    """The saved file, not the figure, is what gets pasted onto the slide.

    ``save_figure`` writes with ``bbox_inches="tight"``, which grows the image
    past ``figsize`` to fit anything hanging outside the canvas -- so a figure
    sized exactly at the cap lands over it. Guards the ``_SAVE_BLEED`` margin
    that keeps the written PNG inside the box.
    """
    axes = _chart_axes(chart_key, outcome, analysis)
    path = plotting.save_figure(axes, tmp_path / f"{chart_key}.png", dpi=100)
    with Image.open(path) as img:
        width, height = (side / 100 for side in img.size)
    assert width <= plotting.MAX_WIDTH
    assert height <= plotting.MAX_HEIGHT


def test_svg_keeps_labels_as_editable_text(outcome, tmp_path):
    """The point of the vector copy: a design tool can retype and restyle the
    labels. Matplotlib's default converts every string to glyph outlines,
    which would leave nothing but anonymous paths to work with."""
    axes = plotting.plot_losses(outcome, anonymize=True)
    svg = plotting.save_figure(axes, tmp_path / "losses.svg").read_text()
    labels = re.findall(r"<text[^>]*>([^<]+)</text>", svg)
    assert "Rank 1" in labels
    # Outlined text shows up as <use> references into a glyph <defs> block.
    assert "<use" not in svg


def test_svg_is_stable_across_runs(outcome, tmp_path):
    """Re-running a notebook must not rewrite every figure in the report
    directory. Guards both the fixed ``svg.hashsalt`` (element ids are
    otherwise seeded per process) and the suppressed date stamp."""
    first, second = (
        plotting.save_figure(
            plotting.plot_value_lost(outcome), tmp_path / f"{name}.svg"
        ).read_text()
        for name in ("a", "b")
    )
    assert first == second


@pytest.mark.parametrize("chart_key", _MULTI_PANEL_KEYS)
def test_multi_panel_charts_are_stacked_in_one_column(outcome, analysis, chart_key):
    """Every multi-panel chart except the documented plot_expansion_vs_existing
    exception stacks its panels as N rows x 1 column, so each panel keeps the
    full figure width."""
    axes = _chart_axes(chart_key, outcome, analysis)
    assert len(axes) > 1
    for ax in axes:
        geometry = ax.get_subplotspec().get_gridspec().get_geometry()
        assert geometry == (len(axes), 1)


def test_plot_expansion_vs_existing_is_not_stacked(outcome):
    """The one exception: a strip/dot chart whose panels each occupy a single
    x position, so stacking it would waste width rather than gain
    legibility -- it stays 1 row x 3 columns."""
    axes = plotting.plot_expansion_vs_existing(outcome)
    for ax in axes:
        geometry = ax.get_subplotspec().get_gridspec().get_geometry()
        assert geometry == (1, len(axes))


def test_plot_expansion_vs_existing_anonymize_labels_expansion_dots(outcome):
    real_names = _real_team_names(outcome.before)
    axes = plotting.plot_expansion_vs_existing(outcome, anonymize=True)
    all_texts = [t.get_text() for ax in axes for t in ax.texts if t.get_text()]
    assert not _contains_any(all_texts, real_names)
    assert any(t.startswith("Rank 1") for t in all_texts)

    # Rank 1 should carry the highest expansion-team value in the total panel.
    top_value = max(v.total_value for v in outcome.after_expansion)
    assert any(
        t.startswith("Rank 1") and plotting._fmt(top_value) in t for t in all_texts
    )


def test_scenario_comparison_and_grid_omit_anonymize(analysis):
    """Indexed by scenario/exposure name, not team: chose to omit the keyword
    entirely (a TypeError on ``anonymize=True`` is a more honest signal than
    silently accepting and ignoring it — see plotting.py's docstring note on
    each function)."""
    outcomes = analysis.run_all(
        {"protect": ProtectStrategy(protect_starters=True)},
        roster_target=RosterTarget.of(5),
    )
    with pytest.raises(TypeError):
        plotting.plot_scenario_comparison(outcomes, anonymize=True)

    targets = {"starters": RosterTarget.starters(), "full": RosterTarget.full()}
    grid = run_scenario_grid(analysis, STANDARD_EXPOSURES()[:1], targets)
    with pytest.raises(TypeError):
        plotting.plot_scenario_grid(grid, anonymize=True)


# ---------------------------------------------------------------------------
# plot_before_after is gone; expansion_dashboard no longer references it.


def test_plot_before_after_no_longer_exists():
    assert not hasattr(plotting, "plot_before_after")
    assert "plot_before_after" not in plotting.__all__


def test_expansion_dashboard_figure_set(outcome, analysis):
    dash = plotting.expansion_dashboard(outcome, analysis.baselines)
    assert set(dash.figures) == {
        "team_values_before",
        "baselines",
        "value_lost",
        "losses",
        "expansion_vs_existing",
    }


def test_expansion_dashboard_anonymize_threads_through(outcome, analysis):
    real_names = _real_team_names(outcome.before)
    dash = plotting.expansion_dashboard(outcome, analysis.baselines, anonymize=True)
    fig = dash.figures["team_values_before"]
    texts = [
        t.get_text()
        for ax in fig.axes
        for t in [*ax.get_xticklabels(), *ax.texts]
        if t.get_text()
    ]
    assert not _contains_any(texts, real_names)


@pytest.mark.parametrize("theme", THEMES)
def test_plot_positional_starter_values_renders(outcome, theme):
    from ff_expansion.reporting import positional_starter_comparison

    ax = plotting.plot_positional_starter_values(
        positional_starter_comparison(outcome), phase="after", theme=theme
    )
    # One group per position, one container of bars per group.
    assert [t.get_text() for t in ax.get_xticklabels()] == ["QB", "RB", "WR", "TE"]
    assert len(ax.containers) == 4
    for container in ax.containers:
        assert len(container.patches) == len(outcome.after)


def _legend_labels(ax) -> list[str]:
    return [t.get_text() for t in ax.get_legend().get_texts()]


def test_positional_legend_carries_the_baseline_total(outcome, analysis):
    """A per-position nomination is priced against the sum of the floors, not
    against any one of them, so the sum is what the legend has to state."""
    from ff_expansion.reporting import positional_starter_comparison

    ax = plotting.plot_positional_starter_values(
        positional_starter_comparison(outcome),
        phase="before",
        baselines=analysis.baselines,
    )
    total = analysis.baselines.positional_baseline
    assert any(
        f"{plotting._fmt(total)} to supply per original team" in label
        for label in _legend_labels(ax)
    )


def test_positional_baseline_total_covers_only_the_positions_drawn(outcome, analysis):
    """Filtering the positions must not leave the legend quoting a total for
    bars that are not on the chart."""
    from ff_expansion.reporting import positional_starter_comparison

    ax = plotting.plot_positional_starter_values(
        positional_starter_comparison(outcome),
        phase="before",
        positions=["QB", "RB"],
        baselines=analysis.baselines,
    )
    averages = analysis.baselines.positional_starter_averages
    partial = averages["QB"] + averages["RB"]
    assert partial < analysis.baselines.positional_baseline
    assert any(
        f"{plotting._fmt(partial)} to supply per original team" in label
        for label in _legend_labels(ax)
    )


def test_positional_chart_without_baselines_has_no_total(outcome):
    """No floors drawn, nothing to total."""
    from ff_expansion.reporting import positional_starter_comparison

    ax = plotting.plot_positional_starter_values(
        positional_starter_comparison(outcome), phase="before"
    )
    assert not any("per original team" in label for label in _legend_labels(ax))


def test_each_position_group_is_sorted_largest_first(outcome):
    from ff_expansion.reporting import positional_starter_comparison

    ax = plotting.plot_positional_starter_values(
        positional_starter_comparison(outcome), phase="after"
    )
    for container in ax.containers:
        heights = [patch.get_height() for patch in container.patches]
        assert heights == sorted(heights, reverse=True)


def test_positional_colour_says_only_current_or_expansion(outcome, analysis):
    """Eight team colours to track across four groups explains nothing."""
    ax = plotting.plot_positional_starter_values(
        __import__(
            "ff_expansion.reporting", fromlist=["x"]
        ).positional_starter_comparison(outcome),
        phase="after",
    )
    used = {patch.get_facecolor() for c in ax.containers for patch in c.patches}
    assert len(used) == 2, "expected exactly two colours: current and expansion"
    labels = [h.get_label() for h in ax.get_legend().legend_handles]
    assert labels == ["Current teams", "Expansion teams"]


def test_plot_positional_starter_values_needs_a_phase_when_both_are_present(outcome):
    """Two phases in one chart would double an already busy set of bars."""
    from ff_expansion.reporting import positional_starter_comparison

    with pytest.raises(ValueError, match="phase="):
        plotting.plot_positional_starter_values(positional_starter_comparison(outcome))


def test_plot_positional_starter_values_takes_a_single_phase_frame(analysis):
    """Notebook 00 has no draft, so its frame carries only "before"."""
    from ff_expansion.reporting import positional_starter_frame

    ax = plotting.plot_positional_starter_values(
        positional_starter_frame(analysis.snapshot.valuations)
    )
    assert len(ax.containers) == 4
    for container in ax.containers:
        assert len(container.patches) == len(analysis.snapshot.valuations)


def test_plot_positional_starter_values_marks_each_positional_floor(analysis):
    from ff_expansion.reporting import positional_starter_frame

    ax = plotting.plot_positional_starter_values(
        positional_starter_frame(analysis.snapshot.valuations),
        baselines=analysis.baselines,
    )
    # One short rule per position, at that position's own floor.
    drawn = sorted(line.get_ydata()[0] for line in ax.lines)
    expected = sorted(analysis.baselines.positional_starter_averages.values())
    assert drawn == pytest.approx(expected)


def test_positional_chart_never_names_a_team(outcome):
    """No team is identified either way, so ``anonymize`` has nothing to hide."""
    from ff_expansion.reporting import positional_starter_comparison

    df = positional_starter_comparison(outcome)
    real_names = _real_team_names(outcome.after)
    for anonymize in (False, True):
        ax = plotting.plot_positional_starter_values(
            df, phase="after", anonymize=anonymize
        )
        texts = _texts(ax) + [h.get_label() for h in ax.get_legend().legend_handles]
        assert not _contains_any(texts, real_names)


@pytest.mark.parametrize("theme", THEMES)
def test_plot_value_with_extras_renders(outcome, theme):
    axes = plotting.plot_value_with_extras(
        outcome.after,
        expansion_roster_ids={v.roster_id for v in outcome.after_expansion},
        theme=theme,
    )
    assert len(axes) == 2
    for ax in axes:
        assert len(ax.get_xticklabels()) == len(outcome.after)
        # Two stacked segments: the roster, then everything held beside it.
        assert len(ax.containers) == 2


def test_plot_value_with_extras_counts_extras_for_expansion_teams_only(outcome):
    """An existing team's taxi squad and picks would swamp the comparison."""
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    axes = plotting.plot_value_with_extras(
        outcome.after, expansion_roster_ids=expansion_ids
    )
    # No labels drawn any more (see the no-value-labels invariant test), so
    # this now reads the stacked bar heights directly: roster segment plus
    # extras segment, matched back to a team by its x-axis name.
    ax = axes[1]  # "Total + extras" panel
    names = [t.get_text() for t in ax.get_xticklabels()]
    by_name = {v.team_name: v for v in outcome.after}
    roster_heights = [p.get_height() for p in ax.containers[0].patches]
    extras_heights = [p.get_height() for p in ax.containers[1].patches]

    for name, roster, extras in zip(names, roster_heights, extras_heights, strict=True):
        team = by_name[name]
        expected_total = (
            team.total_plus_extra_value
            if team.roster_id in expansion_ids
            else team.total_value
        )
        assert roster + extras == pytest.approx(expected_total)

    # And an existing team holding extras is still drawn on its roster alone.
    with_extras = [v for v in outcome.after_existing if v.extra_value > 0]
    assert with_extras, "fixture should have existing teams holding taxi/picks"
    for team in with_extras:
        idx = names.index(team.team_name)
        assert extras_heights[idx] == pytest.approx(0.0)
