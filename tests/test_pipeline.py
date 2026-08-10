"""End-to-end scenario runs, free agency, reporting and plotting."""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")

from ff_expansion.config import RosterTarget
from ff_expansion.plotting import (
    DARK,
    LIGHT,
    expansion_dashboard,
    plot_scenario_comparison,
)
from ff_expansion.reporting import (
    before_after_frame,
    compare_scenarios,
    draft_frame,
    free_agency_frame,
    losses_frame,
    roster_frame,
    team_value_frame,
)
from ff_expansion.scenarios import (
    STANDARD_SCENARIOS,
    NominateValueStrategy,
    ProtectStrategy,
)


@pytest.fixture
def outcome(analysis):
    return analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.of(6)
    )


def test_run_produces_a_complete_outcome(outcome, analysis):
    assert outcome.draft.selections
    assert len(outcome.after_expansion) == 2
    assert len(outcome.after_existing) == len(analysis.snapshot.valuations)


def test_expansion_teams_end_with_full_active_rosters(outcome, analysis):
    size = analysis.settings.normalized_roster_size
    for team in outcome.free_agency.expansion_rosters:
        assert len([a for a in team.assets if a.is_player]) == size


def test_expansion_teams_sign_before_existing_teams(outcome):
    phases = [s.phase for s in outcome.free_agency.signings]
    assert phases, "expected some free-agent signings"
    assert phases == sorted(phases, key=lambda p: p != "expansion")


def test_existing_teams_replace_exactly_what_they_lost(outcome):
    signed = {}
    for s in outcome.free_agency.signings:
        if s.phase == "existing":
            signed[s.roster_id] = signed.get(s.roster_id, 0) + 1
    lost = {
        rid: sum(1 for a in assets if a.is_player)
        for rid, assets in outcome.draft.losses_by_team().items()
    }
    for rid, count in lost.items():
        assert signed.get(rid, 0) == count


def test_free_agents_are_never_signed_twice(outcome):
    ids = [s.asset.asset_id for s in outcome.free_agency.signings]
    assert len(ids) == len(set(ids))


def test_existing_teams_lose_value_but_stay_intact(outcome):
    df = before_after_frame(outcome)
    existing = df[df["total_before"] > 0]
    assert (existing["total_delta"] <= 0).all()
    # Free agency softens the blow: roster counts are restored.
    for team in outcome.after_existing:
        assert len(team.normalized_players) == outcome.settings.normalized_roster_size


def test_losses_frame_accounts_for_every_drafted_asset(outcome):
    df = losses_frame(outcome)
    drafted = len(outcome.draft.selections)
    donated = sum(len(v) for v in outcome.draft.donations.values())
    assert int(df["n_lost"].sum()) == drafted + donated


def test_roster_target_controls_expansion_draft_size(analysis):
    starters = analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.starters()
    )
    full = analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.full()
    )
    assert len(full.draft.selections) > len(starters.draft.selections)
    assert full.draft.target_roster_size == analysis.settings.normalized_roster_size


def test_bigger_expansion_pools_produce_stronger_new_teams(analysis):
    protect = analysis.run(
        ProtectStrategy(protect_starters=True),
        roster_target=RosterTarget.of(6),
        name="protect",
    )
    nominate = analysis.run(
        NominateValueStrategy(target_mode="share"),
        roster_target=RosterTarget.of(6),
        name="nominate",
    )
    assert nominate.plan.pool_value < protect.plan.pool_value


def test_all_standard_scenarios_run(analysis):
    outcomes = analysis.run_all(
        STANDARD_SCENARIOS(analysis.settings), roster_target=RosterTarget.of(6)
    )
    assert len(outcomes) == 7
    summary = compare_scenarios(outcomes)
    assert len(summary) == 7
    assert summary["picks_made"].min() > 0


def test_reporting_frames_have_expected_shape(outcome, analysis):
    values = team_value_frame(outcome.before)
    assert len(values) == len(analysis.snapshot.valuations)
    assert values["total_value"].is_monotonic_decreasing

    rosters = roster_frame(outcome.before)
    assert set(rosters["role"]) <= {"starter", "bench", "taxi", "pick", "surplus"}

    assert len(draft_frame(outcome.draft)) == len(outcome.draft.selections)
    assert len(free_agency_frame(outcome.free_agency)) == len(
        outcome.free_agency.signings
    )


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_dashboard_renders_in_both_themes(outcome, analysis, theme, tmp_path):
    dash = expansion_dashboard(outcome, analysis.baselines, theme=theme)
    assert set(dash.figures) == {
        "team_values_before",
        "baselines",
        "value_lost",
        "before_after",
        "expansion_vs_existing",
    }
    paths = dash.savefig(tmp_path / theme.surface.lstrip("#"))
    assert len(paths) == 5


def test_scenario_comparison_plot(analysis):
    outcomes = analysis.run_all(
        {
            "protect": ProtectStrategy(protect_starters=True),
            "nominate": NominateValueStrategy(),
        },
        roster_target=RosterTarget.of(5),
    )
    axes = plot_scenario_comparison(outcomes)
    assert len(axes) == 3
