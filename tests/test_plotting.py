"""Chart rendering, anonymisation and dashboard composition for plotting.py."""

from __future__ import annotations

import re

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ff_expansion import plotting
from ff_expansion.config import RosterTarget
from ff_expansion.pipeline import run_scenario_grid
from ff_expansion.plotting import DARK, LIGHT, VizTheme
from ff_expansion.scenarios import STANDARD_EXPOSURES, ProtectStrategy

THEMES: tuple[VizTheme, ...] = (LIGHT, DARK)

_RANK_SUFFIX = re.compile(r"^(Current|Expansion) (\d+)$")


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


# ---------------------------------------------------------------------------
# Renders in both themes without raising.


@pytest.mark.parametrize("theme", THEMES)
def test_plot_team_values_renders(analysis, theme):
    ax = plotting.plot_team_values(analysis.snapshot.valuations, theme=theme)
    assert ax.figure is not None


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


def test_plot_starter_bench_values_anonymize_splits_the_two_groups(outcome):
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
        assert sum(1 for label in labels if label.startswith("Expansion")) == len(
            expansion_ids
        )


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


def test_anonymous_labels_ranks_within_group_highest_first():
    # current: 500 (rank1), 400 (rank2) / expansion: 450 (rank1), 300 (rank2)
    values = [500.0, 450.0, 400.0, 300.0]
    is_expansion = [False, True, False, True]
    result = plotting._anonymous_labels(values, is_expansion)
    assert result.labels == ["Current 1", "Expansion 1", "Current 2", "Expansion 2"]
    # order is ascending by value, ties aside: index of 300, 400, 450, 500
    # Draw order is descending by value: the tallest bar is drawn leftmost.
    assert result.order == [0, 1, 2, 3]


def test_anonymous_labels_all_current_when_no_expansion_flags():
    values = [10.0, 30.0, 20.0]
    result = plotting._anonymous_labels(values, [False, False, False])
    assert set(result.labels) == {"Current 1", "Current 2", "Current 3"}
    # value 30 (index 1) is the highest -> rank 1
    assert result.labels[1] == "Current 1"


# ---------------------------------------------------------------------------
# Anonymised charts: no real names leak, Current/Expansion labels present,
# numbering follows value rank, highest value visually leftmost.


def test_plot_team_values_anonymize_hides_real_names(analysis):
    valuations = analysis.snapshot.valuations
    real_names = _real_team_names(valuations)
    ax = plotting.plot_team_values(valuations, anonymize=True)
    texts = _texts(ax)
    assert not _contains_any(texts, real_names)
    assert any(_RANK_SUFFIX.match(t) for t in texts)
    assert all(t.startswith("Current") for t in texts if _RANK_SUFFIX.match(t))


def test_plot_team_values_anonymize_mixed_groups_rank_and_order(outcome):
    valuations = [*outcome.after_existing, *outcome.after_expansion]
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    ax = plotting.plot_team_values(
        valuations, expansion_roster_ids=expansion_ids, anonymize=True
    )
    actual_labels = [t.get_text() for t in ax.get_xticklabels()]

    is_expansion = [v.roster_id in expansion_ids for v in valuations]
    values = [v.total_value for v in valuations]
    expected = plotting._anonymous_labels(values, is_expansion)
    expected_labels_in_order = [expected.labels[i] for i in expected.order]

    assert actual_labels == expected_labels_in_order
    assert any(label.startswith("Expansion") for label in actual_labels)
    assert any(label.startswith("Current") for label in actual_labels)
    # Highest value overall is visually leftmost (last in a bottom-up barh).
    assert actual_labels[0].endswith(" 1")


def test_plot_starter_bench_baselines_anonymize_hides_real_names(analysis):
    valuations = analysis.snapshot.valuations
    real_names = _real_team_names(valuations)
    axes = plotting.plot_starter_bench_baselines(
        valuations, analysis.baselines, anonymize=True
    )
    for ax in axes:
        texts = _texts(ax)
        assert not _contains_any(texts, real_names)
        assert all(t.startswith("Current") for t in texts if _RANK_SUFFIX.match(t))
    # Leftmost bar in the "Starters" panel is the team with the most starter value.
    top_label = axes[0].get_xticklabels()[0].get_text()
    assert top_label == "Current 1"


def test_plot_value_lost_anonymize_hides_real_names_and_orders_topmost(outcome):
    real_names = _real_team_names(outcome.before)
    ax = plotting.plot_value_lost(outcome, anonymize=True)
    texts = _texts(ax)
    assert not _contains_any(texts, real_names)
    assert any(_RANK_SUFFIX.match(t) for t in texts)
    # The team that lost the most value is visually leftmost.
    top_label = ax.get_xticklabels()[0].get_text()
    assert top_label == "Current 1"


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
    assert labels[0] == "Current 1"
    for ax in axes:
        assert not _contains_any(_texts(ax), real_names)


def test_plot_expansion_vs_existing_anonymize_labels_expansion_dots(outcome):
    real_names = _real_team_names(outcome.before)
    axes = plotting.plot_expansion_vs_existing(outcome, anonymize=True)
    all_texts = [t.get_text() for ax in axes for t in ax.texts if t.get_text()]
    assert not _contains_any(all_texts, real_names)
    assert any(t.startswith("Expansion 1") for t in all_texts)

    # Rank 1 should carry the highest expansion-team value in the total panel.
    top_value = max(v.total_value for v in outcome.after_expansion)
    assert any(
        t.startswith("Expansion 1") and plotting._fmt(top_value) in t for t in all_texts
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
    labelled = {t.get_text() for t in axes[1].texts}
    for team in outcome.after:
        expected = (
            team.total_plus_extra_value
            if team.roster_id in expansion_ids
            else team.total_value
        )
        assert f"{expected:,.0f}" in labelled

    # And an existing team holding extras is still drawn on its roster alone.
    with_extras = [v for v in outcome.after_existing if v.extra_value > 0]
    assert with_extras, "fixture should have existing teams holding taxi/picks"
    for team in with_extras:
        assert f"{team.total_plus_extra_value:,.0f}" not in labelled


def test_plot_losses_can_drop_the_percentage_labels(outcome):
    with_pct = plotting.plot_losses(outcome)
    assert any("%" in t for t in _texts(with_pct[1]))

    without = plotting.plot_losses(outcome, show_pct=False)
    assert not any("%" in t for t in _texts(without[1]))
    # The values themselves stay put; only the second line goes.
    assert len([t for t in without[1].texts if t.get_text()]) == len(
        [t for t in with_pct[1].texts if t.get_text()]
    )


def test_plot_scenario_comparison_keeps_one_order_across_panels(analysis):
    outcomes = analysis.run_all(
        {
            "protect": ProtectStrategy(protect_starters=True),
            "protect top 4": ProtectStrategy(protect_count=4),
        },
        roster_target=RosterTarget.of(5),
    )
    axes = plotting.plot_scenario_comparison(outcomes)
    per_panel = [[t.get_text() for t in ax.get_xticklabels()] for ax in axes]
    assert per_panel[0] == list(outcomes)
    assert all(panel == per_panel[0] for panel in per_panel)

    # The mapping order drives the axis, not the values: reverse the input and
    # the bars reverse with it, whatever each metric happens to rank.
    flipped = plotting.plot_scenario_comparison(dict(reversed(list(outcomes.items()))))
    assert [t.get_text() for t in flipped[0].get_xticklabels()] == per_panel[0][::-1]


def test_plot_value_lost_labels_match_show_pct(outcome):
    with_pct = _texts(plotting.plot_value_lost(outcome))
    assert any("%" in text for text in with_pct)
    assert any("share of team total" in text for text in with_pct)

    without = _texts(plotting.plot_value_lost(outcome, show_pct=False))
    assert not any("%" in text for text in without)
    # The subtitle describes the labels, so it has to follow them.
    assert any(text == "Label shows value lost" for text in without)


def test_plot_value_lost_headings_can_be_overridden(outcome):
    texts = _texts(
        plotting.plot_value_lost(
            outcome, title="Value lost per team — #1\ndraft 3, protect 1", subtitle=""
        )
    )
    assert "Value lost per team — #1\ndraft 3, protect 1" in texts
    assert not any(text.startswith("Label shows") for text in texts)
