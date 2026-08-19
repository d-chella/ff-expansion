"""Reporting views: team values, free-agent value added, and the expansion gap."""

from __future__ import annotations

import pytest

from ff_expansion.config import RosterTarget
from ff_expansion.draft import DraftResult
from ff_expansion.freeagency import FreeAgencyResult, FreeAgentSigning
from ff_expansion.models import Asset, AssetGroup, AssetKind
from ff_expansion.pipeline import ScenarioOutcome
from ff_expansion.reporting import (
    expansion_gap,
    expansion_gap_frame,
    free_agent_value_frame,
    scenario_summary,
    signings_by_team_frame,
    team_value_frame,
)
from ff_expansion.scenarios import ExposurePlan, ProtectStrategy
from ff_expansion.teams import Lineup, TeamValuation

# --------------------------------------------------------------------------
# Helpers for building ScenarioOutcomes with exact, hand-picked values.
#
# expansion_gap() only reads outcome.after_existing / outcome.after_expansion,
# so a bare ScenarioOutcome with empty plan/draft/free_agency lets the gap
# tests assert exact numbers instead of depending on solver behaviour.
# --------------------------------------------------------------------------


def _asset(name: str, position: str, value: float) -> Asset:
    return Asset(
        asset_id=name,
        name=name,
        kind=AssetKind.PLAYER,
        group=AssetGroup.ACTIVE,
        position=position,
        value=value,
    )


def _team(
    roster_id: int, name: str, *, starter_value: float, bench_value: float
) -> TeamValuation:
    """A TeamValuation with exact starter/bench values and nothing else."""
    starter = _asset(f"{name}-starter", "QB", starter_value)
    bench = _asset(f"{name}-bench", "RB", bench_value)
    return TeamValuation(
        roster_id=roster_id,
        team_name=name,
        lineup=Lineup(slots=[("QB", starter)], bench=[bench]),
        normalized_players=[starter, bench],
    )


def _outcome(
    existing: list[TeamValuation], expansion: list[TeamValuation], settings
) -> ScenarioOutcome:
    """A bare ScenarioOutcome carrying only what expansion_gap() reads."""
    return ScenarioOutcome(
        name="synthetic",
        plan=ExposurePlan(name="synthetic"),
        draft=DraftResult(),
        free_agency=FreeAgencyResult(),
        before=existing,
        after_existing=existing,
        after_expansion=expansion,
        settings=settings,
    )


# --------------------------------------------------------------------------
# expansion_gap() / ExpansionGap — exact numbers via the synthetic fixtures.
# --------------------------------------------------------------------------


def test_benchmark_is_the_minimum_among_existing_teams(settings):
    existing = [
        _team(1, "Weak Starters", starter_value=10_000, bench_value=6_000),
        _team(2, "Strong", starter_value=20_000, bench_value=4_000),
        _team(3, "Weak Bench", starter_value=15_000, bench_value=1_000),
    ]
    expansion = [_team(101, "Expansion A", starter_value=5_000, bench_value=500)]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    assert gap.benchmark_starter == pytest.approx(10_000)
    assert gap.benchmark_starter_team == "Weak Starters"
    assert gap.benchmark_bench == pytest.approx(1_000)
    assert gap.benchmark_bench_team == "Weak Bench"
    # Weakest by total is a third team again — 16,000 beats 20,000 and 24,000.
    assert gap.benchmark_total == pytest.approx(16_000)
    assert gap.benchmark_total_team == "Weak Starters"


def test_a_bench_surplus_offsets_a_starter_deficit_in_the_total_gap(settings):
    """The bug this pins: total_gap is measured on total value, not summed halves.

    The weakest starters and the weakest bench belong to different teams, so
    adding the two shortfalls charges the league against a composite team that
    does not exist — and ignores a bench built *better* than any real one.
    """
    existing = [
        _team(1, "Weak Starters", starter_value=10_000, bench_value=6_000),
        _team(2, "Weak Bench", starter_value=15_000, bench_value=2_000),
    ]
    # 1,000 short on starters, 5,000 clear of the weakest bench, and ahead of
    # both existing teams on total value (17,000 vs 16,000 and 17,000).
    expansion = [_team(101, "Expansion A", starter_value=9_000, bench_value=8_000)]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    assert gap.total_starter_gap == pytest.approx(1_000)
    assert gap.total_bench_gap == 0.0
    assert gap.component_gap == pytest.approx(1_000)
    # Nothing is owed on total value: 17,000 clears the weakest team's 16,000.
    assert gap.benchmark_total == pytest.approx(16_000)
    assert gap.total_gap == 0.0
    assert gap.per_existing_team == 0.0
    # ...but the starter shortfall is still visible and still costs something.
    assert gap.per_existing_team_starter == pytest.approx(500)


def test_total_gap_can_exceed_neither_benchmark_nor_the_component_gap(settings):
    """A team behind on both halves is behind by their sum, and no more."""
    existing = [_team(1, "Only", starter_value=10_000, bench_value=4_000)]
    expansion = [_team(101, "Expansion A", starter_value=7_000, bench_value=3_000)]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    assert gap.total_gap == pytest.approx(4_000)  # 14,000 - 10,000
    assert gap.component_gap == pytest.approx(4_000)  # 3,000 + 1,000
    assert gap.total_gap <= gap.component_gap


def test_gaps_are_floored_at_zero_and_total_gap_sums_the_rows(settings):
    existing = [_team(1, "Existing", starter_value=10_000, bench_value=4_000)]
    expansion = [
        _team(101, "Below benchmark", starter_value=6_000, bench_value=1_000),
        _team(102, "Above benchmark", starter_value=12_000, bench_value=9_000),
    ]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    by_name = gap.by_team.set_index("team_name")
    assert by_name.loc["Below benchmark", "starter_gap"] == pytest.approx(4_000)
    assert by_name.loc["Below benchmark", "bench_gap"] == pytest.approx(3_000)
    assert by_name.loc["Above benchmark", "starter_gap"] == 0.0
    assert by_name.loc["Above benchmark", "bench_gap"] == 0.0
    assert (gap.by_team["starter_gap"] >= 0).all()
    assert (gap.by_team["bench_gap"] >= 0).all()
    assert gap.total_gap == pytest.approx(float(gap.by_team["total_gap"].sum()))
    assert gap.total_gap == pytest.approx(7_000)
    assert gap.total_starter_gap == pytest.approx(4_000)
    assert gap.total_bench_gap == pytest.approx(3_000)


def test_expansion_team_at_or_above_benchmark_contributes_no_gap(settings):
    existing = [_team(1, "Existing", starter_value=10_000, bench_value=4_000)]
    expansion = [
        _team(101, "Exactly at benchmark", starter_value=10_000, bench_value=4_000)
    ]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    row = gap.by_team.iloc[0]
    assert row["starter_gap"] == 0.0
    assert row["bench_gap"] == 0.0
    assert row["total_gap"] == 0.0
    assert gap.total_gap == 0.0


def test_per_existing_team_splits_the_total_gap_evenly(settings):
    existing = [
        _team(i, f"Existing {i}", starter_value=10_000, bench_value=4_000)
        for i in range(1, 5)  # 4 existing teams
    ]
    expansion = [_team(101, "Expansion A", starter_value=6_000, bench_value=1_000)]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    assert gap.n_existing_teams == 4
    assert gap.per_existing_team == pytest.approx(gap.total_gap / 4)
    assert gap.per_existing_team_starter == pytest.approx(gap.total_starter_gap / 4)
    assert gap.per_existing_team_bench == pytest.approx(gap.total_bench_gap / 4)
    assert gap.per_existing_team == pytest.approx(
        gap.per_existing_team_starter + gap.per_existing_team_bench
    )


def test_donations_frame_offers_each_basis(settings):
    """A commissioner picks what to make the new teams whole on."""
    existing = [_team(1, "Capnpap", starter_value=34_487, bench_value=10_000)]
    expansion = [_team(101, "Expansion A", starter_value=20_000, bench_value=2_000)]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    df = gap.donations_frame()
    assert list(df["basis"]) == [
        "starters only",
        "total value",
        "starters + bench, floored separately",
    ]
    assert list(df.columns) == ["basis", "total_gap", "per_existing_team"]

    starters, total, components = df.itertuples(index=False)
    assert starters.total_gap == pytest.approx(gap.total_starter_gap)
    assert starters.per_existing_team == pytest.approx(gap.per_existing_team_starter)
    assert total.total_gap == pytest.approx(gap.total_gap)
    assert total.per_existing_team == pytest.approx(gap.per_existing_team)
    assert components.total_gap == pytest.approx(gap.component_gap)
    # Flooring each half separately is never cheaper than the total-value ask.
    assert components.total_gap >= total.total_gap


def test_describe_reads_as_prose_with_a_gap(settings):
    existing = [_team(1, "Capnpap", starter_value=34_487, bench_value=10_000)]
    expansion = [_team(101, "Expansion A", starter_value=20_000, bench_value=2_000)]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    text = gap.describe()
    assert text
    assert isinstance(text, str)
    assert "Capnpap" in text
    assert f"{gap.total_gap:,.0f}" in text
    # Both asks are stated: close the starters, or close everything.
    assert f"{gap.per_existing_team_starter:,.0f}" in text
    assert f"{gap.per_existing_team:,.0f}" in text


def test_describe_handles_the_zero_gap_case(settings):
    existing = [_team(1, "Existing", starter_value=10_000, bench_value=4_000)]
    expansion = [_team(101, "Expansion A", starter_value=15_000, bench_value=5_000)]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    assert gap.total_gap == 0.0
    text = gap.describe()
    assert text
    assert isinstance(text, str)
    assert "no gap" in text.lower()


def test_expansion_gap_frame_returns_by_team(settings):
    existing = [_team(1, "Existing", starter_value=10_000, bench_value=4_000)]
    expansion = [_team(101, "Expansion A", starter_value=6_000, bench_value=1_000)]
    outcome = _outcome(existing, expansion, settings)

    assert expansion_gap_frame(outcome).equals(expansion_gap(outcome).by_team)


# --------------------------------------------------------------------------
# expansion_gap() against the real fixture pipeline (analysis -> run()).
# --------------------------------------------------------------------------


@pytest.fixture
def outcome(analysis):
    return analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.of(6)
    )


def test_benchmark_matches_min_over_the_real_outcome(outcome):
    gap = expansion_gap(outcome)
    assert gap.benchmark_starter == pytest.approx(
        min(v.starter_value for v in outcome.after_existing)
    )
    assert gap.benchmark_bench == pytest.approx(
        min(v.bench_value for v in outcome.after_existing)
    )
    assert gap.n_existing_teams == len(outcome.after_existing)
    assert len(gap.by_team) == len(outcome.after_expansion)


# --------------------------------------------------------------------------
# free_agent_value_frame()
# --------------------------------------------------------------------------


def test_free_agent_value_frame_totals_agree_with_value_added(outcome):
    frame = free_agent_value_frame(outcome)
    expected = outcome.free_agency.value_added()
    assert expected  # sanity: the fixture actually produced some signings
    assert not frame.empty

    actual = dict(zip(frame["roster_id"], frame["value_added"], strict=True))
    assert actual == pytest.approx(expected)
    assert float(frame["value_added"].sum()) == pytest.approx(sum(expected.values()))


def test_free_agent_value_frame_columns_counts_and_ordering(outcome):
    frame = free_agent_value_frame(outcome)
    assert list(frame.columns) == [
        "roster_id",
        "team_name",
        "phase",
        "n_signed",
        "value_added",
    ]
    assert list(frame["value_added"]) == sorted(frame["value_added"], reverse=True)

    counts: dict[int, int] = {}
    phases: dict[int, str] = {}
    for s in outcome.free_agency.signings:
        counts[s.roster_id] = counts.get(s.roster_id, 0) + 1
        phases[s.roster_id] = s.phase

    by_roster = frame.set_index("roster_id")
    for roster_id, n in counts.items():
        assert by_roster.loc[roster_id, "n_signed"] == n
        assert by_roster.loc[roster_id, "phase"] == phases[roster_id]


def test_free_agent_value_frame_is_empty_with_no_signings(settings):
    outcome = _outcome([], [], settings)
    frame = free_agent_value_frame(outcome)
    assert frame.empty
    assert list(frame.columns) == [
        "roster_id",
        "team_name",
        "phase",
        "n_signed",
        "value_added",
    ]


# --------------------------------------------------------------------------
# team_value_frame()
# --------------------------------------------------------------------------


def test_team_value_frame_columns_and_total_value(snapshot):
    frame = team_value_frame(snapshot.valuations)
    assert list(frame.columns) == [
        "roster_id",
        "team_name",
        "total_value",
        "starter_value",
        "bench_value",
        "taxi_value",
        "pick_value",
        "extra_value",
        "starter_plus_extra",
        "total_plus_extra",
        "full_value",
        "n_starters",
        "n_bench",
        "n_taxi",
        "n_picks",
    ]
    assert not frame.empty
    # Note: `Series == pytest.approx(Series)` silently compares elementwise
    # against the unwrapped ApproxBase object and is always False, so this
    # checks the difference directly instead.
    diff = (
        frame["total_value"] - (frame["starter_value"] + frame["bench_value"])
    ).abs()
    assert (diff < 1e-6).all()
    # full_value includes taxi/picks on top of total_value; the fixture rosters
    # carry both, so full_value should strictly exceed total_value here.
    assert (frame["full_value"] > frame["total_value"]).all()


# --------------------------------------------------------------------------
# scenario_summary() — new keys present, existing keys untouched.
# --------------------------------------------------------------------------

_EXISTING_SUMMARY_KEYS = {
    "scenario",
    "pool_size",
    "pool_value",
    "donated_value",
    "picks_made",
    "expansion_total_mean",
    "expansion_starter_mean",
    "expansion_bench_mean",
    "existing_starter_mean",
    "existing_bench_mean",
    "starter_gap_vs_min",
    "max_value_lost",
    "max_players_lost",
    "total_value_lost",
    "loss_spread",
}


def test_scenario_summary_keeps_existing_keys_and_gains_the_new_ones(outcome):
    summary = scenario_summary(outcome)
    assert summary.keys() >= _EXISTING_SUMMARY_KEYS
    assert summary["scenario"] == outcome.name

    assert "expansion_fa_value" in summary
    assert summary["expansion_fa_value"] == pytest.approx(
        outcome.free_agency.value_added_by_phase()["expansion"]
    )

    assert "expansion_gap" in summary
    assert summary["expansion_gap"] == pytest.approx(expansion_gap(outcome).total_gap)


# ------------------------------------------- positional starter breakdowns


def test_positional_starter_frame_averages_only_starters(analysis):
    from ff_expansion.reporting import positional_starter_frame

    df = positional_starter_frame(analysis.snapshot.valuations)
    assert set(df["position"]) == {"QB", "RB", "WR", "TE"}
    # Every team gets a row per position, present or not.
    assert len(df) == len(analysis.snapshot.valuations) * 4

    for team in analysis.snapshot.valuations:
        rows = df[df["roster_id"] == team.roster_id].set_index("position")
        for position in ("QB", "RB", "WR", "TE"):
            starters = [a.value for a in team.starters if a.position == position]
            assert rows.loc[position, "n_starters"] == len(starters)
            expected = sum(starters) / len(starters) if starters else 0.0
            assert rows.loc[position, "avg_value"] == pytest.approx(expected)


def test_positional_starter_comparison_carries_both_phases(analysis, outcome):
    from ff_expansion.reporting import positional_starter_comparison

    df = positional_starter_comparison(outcome)
    assert set(df["phase"]) == {"before", "after"}
    # Expansion teams exist only after the draft.
    before = df[df["phase"] == "before"]
    after = df[df["phase"] == "after"]
    assert not before["is_expansion"].any()
    assert after["is_expansion"].sum() == 4 * len(outcome.after_expansion)
    assert after["roster_id"].nunique() > before["roster_id"].nunique()


def test_positional_baseline_frame_totals_the_averages(analysis):
    from ff_expansion.reporting import positional_baseline_frame

    df = positional_baseline_frame(analysis.baselines)
    assert df["position"].iloc[-1] == "total"
    parts = df[df["position"] != "total"]["avg_starter_value"].sum()
    assert df["avg_starter_value"].iloc[-1] == pytest.approx(parts)
    assert df["avg_starter_value"].iloc[-1] == pytest.approx(
        analysis.baselines.positional_baseline
    )


def test_development_assets_are_kept_out_of_the_players_lost_count(analysis):
    """A prospect and a pick cost the same under the rule; the count must agree.

    Counting the development slot in ``n_players_lost`` made a team that
    nominated a young player look like it lost one more than a team that
    nominated a pick, when the rule asked exactly the same of both.
    """
    from ff_expansion.config import RosterTarget
    from ff_expansion.pipeline import run_scenario_grid
    from ff_expansion.reporting import losses_frame
    from ff_expansion.scenarios import STANDARD_EXPOSURES

    rule = next(e for e in STANDARD_EXPOSURES() if e.name.startswith("5."))
    outcome = run_scenario_grid(analysis, [rule], {"s": RosterTarget.starters()})[
        rule.name, "s"
    ]
    df = losses_frame(outcome)

    assert df["n_development_lost"].max() > 0, "expected a development slot in play"
    # Every team gave up the same number of drafted players...
    assert df["n_players_lost"].nunique() == 1
    # ...and the columns still account for everything.
    assert (
        df["n_players_lost"] + df["n_picks_lost"] + df["n_development_lost"]
        == df["n_lost"]
    ).all()


# --------------------------------------------------------------------------
# signings_by_team_frame: the bench each expansion team signed, in signing order.
# --------------------------------------------------------------------------


def _signing(
    order: int, roster_id: int, team: str, name: str, phase: str = "expansion"
):
    return FreeAgentSigning(
        order=order,
        roster_id=roster_id,
        team_name=team,
        asset=_asset(name, "WR", 100.0),
        phase=phase,
    )


def _alternating_signings() -> FreeAgencyResult:
    """Two teams alternating, team A first — the real signing pattern."""
    return FreeAgencyResult(
        signings=[
            _signing(1, 9, "Expansion 1", "Alpha"),
            _signing(2, 10, "Expansion 2", "Bravo"),
            _signing(3, 10, "Expansion 2", "Charlie"),
            _signing(4, 9, "Expansion 1", "Delta"),
        ]
    )


def test_signings_by_team_frame_lists_each_team_in_its_own_round_order():
    df = signings_by_team_frame(_alternating_signings())

    assert list(df.columns) == ["Expansion 1", "Expansion 2"]
    # Rows are per-team, not league-wide: row 2 is each team's second signing,
    # even though those were picks 4 and 3 overall.
    assert df["Expansion 1"].tolist() == ["Alpha", "Delta"]
    assert df["Expansion 2"].tolist() == ["Bravo", "Charlie"]
    assert df.index.name == "round"
    assert list(df.index) == [1, 2]


def test_signings_by_team_frame_pads_a_team_that_signed_fewer():
    result = _alternating_signings()
    result.signings.append(_signing(5, 9, "Expansion 1", "Echo"))

    df = signings_by_team_frame(result)
    assert df["Expansion 1"].tolist() == ["Alpha", "Delta", "Echo"]
    assert df["Expansion 2"].tolist() == ["Bravo", "Charlie", "—"]


def test_signings_by_team_frame_ignores_the_existing_teams_replacements():
    result = _alternating_signings()
    result.signings.append(_signing(5, 1, "Team A", "Foxtrot", phase="existing"))

    df = signings_by_team_frame(result)
    assert "Team A" not in df.columns
    assert signings_by_team_frame(result, phase="existing")["Team A"].tolist() == [
        "Foxtrot"
    ]


def test_signings_by_team_frame_cell_can_carry_more_than_the_name():
    df = signings_by_team_frame(_alternating_signings(), cell="{name} ({position})")
    assert df["Expansion 1"].tolist() == ["Alpha (WR)", "Delta (WR)"]


def test_signings_by_team_frame_is_empty_without_signings():
    assert signings_by_team_frame(FreeAgencyResult()).empty
