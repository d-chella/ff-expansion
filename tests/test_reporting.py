"""Reporting views: team values, free-agent value added, and the expansion gap."""

from __future__ import annotations

from collections import Counter

import pytest

from ff_expansion.config import DraftOrder, RosterTarget
from ff_expansion.draft import DraftResult
from ff_expansion.freeagency import FreeAgencyResult
from ff_expansion.models import Asset, AssetGroup, AssetKind, DraftPickId
from ff_expansion.pipeline import ScenarioOutcome
from ff_expansion.reporting import (
    apply_protection_gap_donation,
    expansion_gap,
    expansion_gap_frame,
    free_agent_value_frame,
    losses_frame,
    protection_gap_donation,
    scenario_summary,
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
    roster_id: int,
    name: str,
    *,
    starter_value: float,
    bench_value: float,
    picks: list[Asset] | None = None,
) -> TeamValuation:
    """A TeamValuation with exact starter/bench values and nothing else."""
    starter = _asset(f"{name}-starter", "QB", starter_value)
    bench = _asset(f"{name}-bench", "RB", bench_value)
    return TeamValuation(
        roster_id=roster_id,
        team_name=name,
        lineup=Lineup(slots=[("QB", starter)], bench=[bench]),
        normalized_players=[starter, bench],
        picks=picks or [],
    )


def _pick(season: int, round_: int, roster_id: int, value: float) -> Asset:
    """A valued future-pick Asset, the shape ``TeamValuation.picks`` holds."""
    pick_id = DraftPickId(season=season, round=round_, original_roster_id=roster_id)
    return Asset(
        asset_id=pick_id.key,
        name=pick_id.label(),
        kind=AssetKind.PICK,
        group=AssetGroup.PICK,
        position="PICK",
        value=value,
        roster_id=roster_id,
        pick_id=pick_id,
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


def test_by_team_reports_value_as_a_percentage_of_the_weakest_existing_team(settings):
    existing = [_team(1, "Existing", starter_value=10_000, bench_value=4_000)]
    expansion = [
        _team(101, "Below benchmark", starter_value=6_000, bench_value=1_000),
        _team(102, "Above benchmark", starter_value=12_000, bench_value=9_000),
    ]
    gap = expansion_gap(_outcome(existing, expansion, settings))

    by_name = gap.by_team.set_index("team_name")
    assert by_name.loc["Below benchmark", "starter_pct_of_weakest"] == pytest.approx(60)
    assert by_name.loc["Above benchmark", "starter_pct_of_weakest"] == pytest.approx(
        120
    )
    # total_value = starter_value + bench_value here; benchmark_total is the
    # same lone existing team's total (14,000).
    assert by_name.loc["Below benchmark", "total_pct_of_weakest"] == pytest.approx(
        7_000 / 14_000 * 100
    )
    assert by_name.loc["Above benchmark", "total_pct_of_weakest"] == pytest.approx(
        21_000 / 14_000 * 100
    )


def test_percentage_is_zero_rather_than_dividing_by_zero_with_no_existing_teams(
    settings,
):
    expansion = [_team(101, "Expansion A", starter_value=6_000, bench_value=1_000)]
    gap = expansion_gap(_outcome([], expansion, settings))
    row = gap.by_team.iloc[0]
    assert row["starter_pct_of_weakest"] == 0.0
    assert row["total_pct_of_weakest"] == 0.0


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
# protection_gap_donation() / apply_protection_gap_donation()
# --------------------------------------------------------------------------


def test_donation_prices_the_gap_evenly_across_existing_teams(settings):
    # Weakest existing starter is 10,000; two expansion teams sit under it by
    # 4,000 and 2,000 -> total_starter_gap = 6,000 over 2 existing teams.
    existing = [
        _team(1, "A", starter_value=10_000, bench_value=0),
        _team(2, "B", starter_value=12_000, bench_value=0),
    ]
    expansion = [
        _team(101, "Expansion A", starter_value=6_000, bench_value=0),
        _team(102, "Expansion B", starter_value=8_000, bench_value=0),
    ]
    outcome = _outcome(existing, expansion, settings)

    donation = protection_gap_donation(outcome)
    assert donation.pick_value == pytest.approx(3_000)  # 6,000 / 2
    assert donation.n_existing_teams == 2
    assert donation.total_value == pytest.approx(6_000)
    assert set(donation.by_existing_team) == {1, 2}
    assert all(
        a.value == pytest.approx(3_000) for a in donation.by_existing_team.values()
    )


def test_protection_gap_donation_is_pure(settings):
    """Computing the preview must not touch the outcome it was computed from."""
    existing = [_team(1, "A", starter_value=10_000, bench_value=0)]
    expansion = [_team(101, "Expansion A", starter_value=4_000, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    before_picks = [list(t.picks) for t in outcome.after_expansion]
    protection_gap_donation(outcome)
    protection_gap_donation(outcome)
    after_picks = [list(t.picks) for t in outcome.after_expansion]

    assert before_picks == after_picks == [[]]
    assert outcome.draft.gap_donations == {}


def test_apply_adds_extras_to_expansion_teams_and_charges_existing_teams(settings):
    existing = [
        _team(1, "A", starter_value=10_000, bench_value=1_000),
        _team(2, "B", starter_value=10_000, bench_value=1_000),
    ]
    expansion = [
        _team(101, "Expansion A", starter_value=6_000, bench_value=500),
        _team(102, "Expansion B", starter_value=6_000, bench_value=500),
    ]
    outcome = _outcome(existing, expansion, settings)

    starter_before = {t.roster_id: t.starter_value for t in outcome.after_expansion}
    total_before = {t.roster_id: t.total_value for t in outcome.after_expansion}

    donation = apply_protection_gap_donation(outcome)
    assert donation.total_value > 0

    # Starter/bench/total value is untouched -- picks never enter those sums,
    # so applying the donation cannot circularly change the gap it priced.
    for team in outcome.after_expansion:
        assert team.starter_value == pytest.approx(starter_before[team.roster_id])
        assert team.total_value == pytest.approx(total_before[team.roster_id])

    # But the extras/pick value did grow, by exactly the donated total.
    total_extra = sum(t.extra_value for t in outcome.after_expansion)
    assert total_extra == pytest.approx(donation.total_value)

    # And each existing team is now charged for the pick it owes.
    losses = outcome.draft.losses_by_team()
    assert set(losses) == {1, 2}
    for team in existing:
        lost_ids = {a.asset_id for a in losses[team.roster_id]}
        assert donation.by_existing_team[team.roster_id].asset_id in lost_ids


def test_losses_frame_counts_the_donation_against_the_donating_team(settings):
    existing = [
        _team(1, "A", starter_value=10_000, bench_value=0),
        _team(2, "B", starter_value=10_000, bench_value=0),
    ]
    expansion = [_team(101, "Expansion A", starter_value=4_000, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = apply_protection_gap_donation(outcome)
    df = losses_frame(outcome).set_index("team_name")

    for row in ("A", "B"):
        assert df.loc[row, "value_lost"] == pytest.approx(donation.pick_value)


def test_no_donation_when_expansion_teams_already_clear_the_starter_floor(settings):
    existing = [_team(1, "A", starter_value=10_000, bench_value=0)]
    expansion = [_team(101, "Expansion A", starter_value=12_000, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = apply_protection_gap_donation(outcome)
    assert donation.pick_value == 0.0
    assert donation.total_value == 0.0
    assert donation.by_existing_team == {}
    assert donation.by_expansion_team == {}
    assert outcome.after_expansion[0].picks == []
    assert outcome.draft.gap_donations == {}


def test_donation_is_split_across_expansion_teams_in_draft_order(settings):
    existing = [
        _team(i, f"Team {i}", starter_value=10_000, bench_value=0) for i in range(1, 5)
    ]
    expansion = [
        _team(101, "Expansion A", starter_value=2_000, bench_value=0),
        _team(102, "Expansion B", starter_value=2_000, bench_value=0),
    ]
    outcome = _outcome(existing, expansion, settings)

    donation = apply_protection_gap_donation(outcome, draft_order=DraftOrder())
    counts = {rid: len(assets) for rid, assets in donation.by_expansion_team.items()}
    # 4 existing teams' picks over 2 expansion teams -> 2 apiece.
    assert counts == {101: 2, 102: 2}
    assert len(outcome.after_expansion[0].picks) == 2
    assert len(outcome.after_expansion[1].picks) == 2


def test_the_nearest_pick_label_is_drawn_from_next_seasons_real_picks(settings):
    """Sanity check on the label: it should name a round genuinely near the
    ask, from the season a team could actually offer one from."""
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[
                _pick(2026, 1, 1, 5_000),  # this season -- should be ignored
                _pick(2027, 1, 1, 3_000),
                _pick(2027, 2, 1, 1_000),
            ],
        ),
    ]
    expansion = [_team(101, "Expansion A", starter_value=9_100, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = protection_gap_donation(outcome)
    assert donation.pick_value == pytest.approx(900)
    # Nearest of the 2027 rounds (3,000 / 1,000) to 900 is the 2nd.
    assert donation.pick_season == 2027
    assert donation.pick_round == 2
    assert "2027" in donation.label


def test_label_says_how_many_picks_when_the_ask_outgrows_the_nearest_one(settings):
    """The nearest round can still be nowhere near the ask.

    When the gap is worth more than any pick a team holds, the closest pick is
    the richest one and naming it alone reads as though that pick is worth the
    whole donation — which is how a reader ends up checking a 1st against
    fantasycalc and finding it worth a fraction of the figure quoted.
    """
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[_pick(2027, 1, 1, 1_000), _pick(2027, 2, 1, 400)],
        ),
    ]
    # A 2,500 gap against a 1,000 first: the ask is 2.5 first-round picks.
    expansion = [_team(101, "Expansion A", starter_value=7_500, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = protection_gap_donation(outcome)
    assert donation.pick_value == pytest.approx(2_500)
    assert donation.pick_reference_value == pytest.approx(1_000)
    assert donation.label == "~2.5 x 2027 1st"
    # The donation figure must never read as the named pick's own price.
    assert "2,500 in value" in donation.describe()


def test_label_names_the_pick_alone_when_the_ask_is_about_one_pick(settings):
    """Within rounding of a single pick, the multiple is noise."""
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[_pick(2027, 1, 1, 1_000), _pick(2027, 2, 1, 400)],
        ),
    ]
    expansion = [_team(101, "Expansion A", starter_value=9_020, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = protection_gap_donation(outcome)
    assert donation.pick_value == pytest.approx(980)
    assert donation.label == "~2027 1st"


def test_min_pick_season_restricts_the_label_to_that_season_or_later(settings):
    """2028 is the first year nobody has already traded a pick away in, so the
    protect scenarios price the label off 2028+ only -- unlike the nomination
    rules' development slot, where a team offers a pick of its own choosing and
    any year is fair game."""
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[
                _pick(2027, 1, 1, 5_000),  # closer to the target, but too soon
                _pick(2028, 1, 1, 2_000),
                _pick(2028, 2, 1, 1_000),
                _pick(2029, 1, 1, 1_850),
            ],
        ),
    ]
    expansion = [_team(101, "Expansion A", starter_value=8_100, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = protection_gap_donation(outcome, min_pick_season=2028)
    assert donation.pick_value == pytest.approx(1_900)
    # 2027's 1st (5,000) is nearer in isolation but excluded by the floor;
    # among 2028+ rounds (2,000 / 1,000 / 1,850) the closest is 2029's 1st.
    assert donation.pick_season == 2029
    assert donation.pick_round == 1
    assert donation.pick_season >= 2028


def test_min_pick_season_spans_every_later_season_not_just_one(settings):
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[_pick(2028, 3, 1, 500), _pick(2030, 1, 1, 2_000)],
        ),
    ]
    expansion = [_team(101, "Expansion A", starter_value=8_500, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = protection_gap_donation(outcome, min_pick_season=2028)
    assert donation.pick_value == pytest.approx(1_500)
    # Both 2028 and 2030 are eligible ("2028 or later"); 2030's 1st (2,000) is
    # nearer to 1,500 than 2028's 3rd (500).
    assert donation.pick_season == 2030
    assert donation.pick_round == 1


def test_min_pick_season_falls_back_when_nothing_qualifies(settings):
    """A team with no picks that far out still gets a label, from what it has."""
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[_pick(2026, 1, 1, 3_000)],
        ),
    ]
    expansion = [_team(101, "Expansion A", starter_value=7_000, bench_value=0)]
    outcome = _outcome(existing, expansion, settings)

    donation = protection_gap_donation(outcome, min_pick_season=2028)
    assert donation.pick_value == pytest.approx(3_000)
    assert donation.pick_season == 2026
    assert donation.pick_round == 1


# ---------------------------------------------------------------------------
# expansion_lineup_frame: who the new teams actually end up starting.


def test_lineup_frame_is_slots_by_team(analysis):
    from ff_expansion.reporting import expansion_lineup_frame

    outcome = analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.starters()
    )
    frame = expansion_lineup_frame(outcome)

    assert list(frame.columns) == [v.team_name for v in outcome.after_expansion]
    assert len(frame.index) == analysis.settings.starter_count
    assert frame.index.name == "slot"


def test_lineup_frame_numbers_only_repeated_slots(analysis):
    """A lineup with one QB and two RB slots reads QB / RB 1 / RB 2 -- numbering
    a slot that never repeats is noise."""
    from ff_expansion.reporting import expansion_lineup_frame

    outcome = analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.starters()
    )
    labels = list(expansion_lineup_frame(outcome).index)

    assert len(labels) == len(set(labels)), "slot labels must be unique"
    counts = Counter(analysis.settings.starter_slots)
    for slot, total in counts.items():
        if total == 1:
            assert slot in labels
        else:
            assert f"{slot} 1" in labels and f"{slot} {total}" in labels


def test_lineup_frame_carries_names_not_values(analysis):
    """The one view that is deliberately value-free."""
    from ff_expansion.reporting import expansion_lineup_frame

    outcome = analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.starters()
    )
    frame = expansion_lineup_frame(outcome)
    names = {
        asset.name for team in outcome.after_expansion for asset in team.lineup.starters
    }
    for column in frame.columns:
        for cell in frame[column]:
            assert isinstance(cell, str)
            assert cell in names or cell == "—"


# ---------------------------------------------------------------------------
# equivalent_pick: pricing a value in one season's picks.


def test_equivalent_pick_names_the_closest_round_in_that_season(settings):
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[
                _pick(2027, 1, 1, 3_000),
                _pick(2027, 2, 1, 1_000),
                _pick(2028, 1, 1, 2_000),
                _pick(2028, 2, 1, 800),
            ],
        )
    ]
    from ff_expansion.reporting import equivalent_pick

    # Same target priced against two different seasons' markets.
    assert equivalent_pick(existing, 950, season=2027).pick_round == 2
    assert equivalent_pick(existing, 950, season=2028).pick_round == 2
    assert equivalent_pick(existing, 2_100, season=2027).pick_round == 1
    assert equivalent_pick(existing, 2_100, season=2028).pick_round == 1


def test_equivalent_pick_label_states_the_multiple_when_it_outgrows_one_pick(settings):
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[_pick(2027, 1, 1, 1_000), _pick(2027, 2, 1, 400)],
        )
    ]
    from ff_expansion.reporting import equivalent_pick

    near = equivalent_pick(existing, 1_020, season=2027)
    assert near.label == "~2027 1st"
    assert near.multiple == pytest.approx(1.02)

    over = equivalent_pick(existing, 2_500, season=2027)
    assert over.pick_round == 1
    assert over.label == "~2.5 x 2027 1st"


def test_equivalent_pick_with_no_picks_that_season(settings):
    existing = [
        _team(
            1,
            "A",
            starter_value=10_000,
            bench_value=0,
            picks=[_pick(2027, 1, 1, 1_000)],
        )
    ]
    from ff_expansion.reporting import equivalent_pick

    result = equivalent_pick(existing, 1_000, season=2031)
    assert result.pick_round is None
    assert result.multiple == 0.0
    assert "in picks" in result.label


def test_lineup_frame_shows_the_draft_not_free_agency(analysis):
    """Free agency is open to everyone and identical whichever rule the league
    picks, so a signing sliding into a starting slot would credit the draft for
    something it did not do."""
    from ff_expansion.reporting import expansion_lineup_frame

    outcome = analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.starters()
    )
    drafted_ids = {
        a.asset_id
        for roster in outcome.draft.expansion_rosters
        for a in roster.assets
        if a.is_player
    }
    drafted_names = {
        a.name
        for roster in outcome.draft.expansion_rosters
        for a in roster.assets
        if a.is_player
    }
    signed_only = {
        a.name
        for team in outcome.after_expansion
        for a in team.players
        if a.asset_id not in drafted_ids
    }
    assert signed_only, "fixture signs nobody; this test would prove nothing"

    frame = expansion_lineup_frame(outcome)
    cells = {cell for column in frame.columns for cell in frame[column]}
    assert not (cells & signed_only)
    assert cells <= drafted_names | {"—"}


def test_lineup_frame_can_include_free_agents_on_request(analysis):
    from ff_expansion.reporting import expansion_lineup_frame

    outcome = analysis.run(
        ProtectStrategy(protect_starters=True), roster_target=RosterTarget.starters()
    )
    opening_day = expansion_lineup_frame(outcome, drafted_only=False)
    fielded = {a.name for team in outcome.after_expansion for a in team.lineup.starters}
    cells = {cell for column in opening_day.columns for cell in opening_day[column]}
    assert cells <= fielded | {"—"}
