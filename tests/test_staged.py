"""Staged expansion drafts: interleaved protection and draft rounds."""

from __future__ import annotations

import pytest

from ff_expansion.reporting import (
    drafted_lineup_frame,
    protected_by_position_frame,
    protection_frame,
    staged_comparison,
)
from ff_expansion.scenarios import (
    DEFAULT_POSITION_PROTECTION,
    ProtectPositionsStrategy,
    build_exposure_plan,
)
from ff_expansion.staged import (
    DraftRound,
    ProtectRound,
    StagedFormat,
    simulate_staged_draft,
)
from ff_expansion.teams import optimal_lineup

FORMAT = "draft 2, protect 1, draft 6"

#: Fixture teams carry only two or three running backs each, so the real
#: league's two-per-position quota would leave the pool short of the four RB
#: starters two expansion teams need. Protecting one keeps the fixture drafts
#: feasible; the quota itself is exercised against the default above.
FIXTURE_QUOTA = {"QB": 2, "RB": 1, "WR": 2, "TE": 1}


def strategy() -> ProtectPositionsStrategy:
    return ProtectPositionsStrategy(protect_counts=FIXTURE_QUOTA)


@pytest.fixture
def draft_format() -> StagedFormat:
    """Eight picks per team — one full starting lineup in the fixture league."""
    return StagedFormat.parse(FORMAT)


@pytest.fixture
def default_plan(analysis):
    """The real quota — two per position, one tight end."""
    return build_exposure_plan(
        ProtectPositionsStrategy(), analysis.snapshot.valuations, analysis.context
    )


@pytest.fixture
def plan(analysis):
    return build_exposure_plan(
        strategy(), analysis.snapshot.valuations, analysis.context
    )


@pytest.fixture
def staged(analysis, plan, draft_format):
    return simulate_staged_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=analysis.config.new_teams,
        draft_format=draft_format,
    )


# --- the opening protection -------------------------------------------------


def test_protect_positions_keeps_the_quota_at_each_position(analysis, default_plan):
    for team in analysis.snapshot.valuations:
        exposure = default_plan.by_team[team.roster_id]
        for position, quota in DEFAULT_POSITION_PROTECTION.items():
            on_roster = [a for a in team.normalized_players if a.position == position]
            protected = [a for a in exposure.protected if a.position == position]
            assert len(protected) == min(quota, len(on_roster))


def test_protect_positions_keeps_the_best_and_exposes_the_rest(analysis, default_plan):
    for team in analysis.snapshot.valuations:
        exposure = default_plan.by_team[team.roster_id]
        for position in DEFAULT_POSITION_PROTECTION:
            protected = [a.value for a in exposure.protected if a.position == position]
            exposed = [a.value for a in exposure.exposed if a.position == position]
            if protected and exposed:
                assert min(protected) >= max(exposed)
        # Replacement filler is never exposed, so it is not in either list.
        real = [a for a in team.normalized_players if not a.is_replacement]
        assert len(exposure.protected) + len(exposure.exposed) == len(real)


def test_protect_positions_leaves_the_taxi_squad_alone(analysis, default_plan):
    exposed = {a.asset_id for e in default_plan.by_team.values() for a in e.exposed}
    taxi = {a.asset_id for t in analysis.snapshot.valuations for a in t.taxi}
    assert taxi and not (exposed & taxi)


def test_protected_by_position_frame_lays_the_quota_out_by_slot(analysis, plan):
    df = protected_by_position_frame(plan, positions=list(FIXTURE_QUOTA))

    # One row per protected slot, numbered only where there is more than one.
    assert list(df.index) == ["QB 1", "QB 2", "RB", "WR 1", "WR 2", "TE"]
    assert list(df.columns) == [e.team_name for e in plan.by_team.values()]
    assert not (df == "—").to_numpy().any()

    for exposure in plan.by_team.values():
        column = df[exposure.team_name]
        quarterbacks = sorted(
            (a for a in exposure.protected if a.position == "QB"),
            key=lambda a: (-a.value, a.name),
        )
        # Best first within a position, so a row is a rank as well as a slot.
        assert column["QB 1"] == quarterbacks[0].name
        assert column["QB 2"] == quarterbacks[1].name


def test_protected_by_position_frame_dashes_what_a_team_does_not_have(analysis):
    # Fixture rosters carry two or three tight ends, so asking for four leaves
    # the shallower teams a row short.
    plan = build_exposure_plan(
        ProtectPositionsStrategy(protect_counts={"TE": 4}),
        analysis.snapshot.valuations,
        analysis.context,
    )
    df = protected_by_position_frame(plan, positions=["TE"])

    deepest = max(
        len([a for a in e.protected if a.position == "TE"])
        for e in plan.by_team.values()
    )
    assert list(df.index) == [f"TE {i + 1}" for i in range(deepest)]
    assert (df == "—").to_numpy().any()


# --- the format -------------------------------------------------------------


def test_parse_round_trips_the_spec():
    parsed = StagedFormat.parse(FORMAT)
    assert parsed.name == FORMAT
    assert parsed.stages == (DraftRound(2), ProtectRound(1), DraftRound(6))
    assert parsed.picks_per_team == 8
    assert parsed.protected_in_rounds == 1


def test_parse_rejects_nonsense():
    with pytest.raises(ValueError, match="draft N"):
        StagedFormat.parse("draft 3, trade 1")


def test_a_format_needs_a_draft_round():
    with pytest.raises(ValueError, match="draft round"):
        StagedFormat(stages=(ProtectRound(1),))


def test_the_default_cap_is_an_even_share_of_the_round():
    # Two expansion teams taking three players each is six players out of six
    # rosters: one apiece. Twice the picks, twice the cap.
    assert DraftRound(3).cap(new_teams=2, n_existing_teams=6) == 1
    assert DraftRound(6).cap(new_teams=2, n_existing_teams=6) == 2
    assert (
        DraftRound(3, max_losses_per_team=2).cap(new_teams=2, n_existing_teams=6) == 2
    )


# --- the draft --------------------------------------------------------------


def test_every_expansion_team_drafts_a_full_starting_lineup(analysis, staged):
    settings = analysis.settings
    assert len(staged.draft.selections) == 8 * analysis.config.new_teams
    assert staged.lineups_complete
    for team in staged.draft.expansion_rosters:
        players = [a for a in team.assets if a.is_player]
        assert len(players) == settings.starter_count
        assert not optimal_lineup(players, settings).unfilled


def test_no_team_loses_more_than_the_round_cap(analysis, staged):
    n_existing = len(analysis.snapshot.rosters)
    for index, round_ in enumerate(staged.draft_format.draft_rounds, start=1):
        cap = round_.cap(
            new_teams=analysis.config.new_teams, n_existing_teams=n_existing
        )
        lost: dict[int, int] = {}
        for selection in staged.draft.selections:
            if selection.round == index and selection.from_roster_id is not None:
                lost[selection.from_roster_id] = (
                    lost.get(selection.from_roster_id, 0) + 1
                )
        assert lost and max(lost.values()) <= cap


def test_losses_are_dealt_one_per_team_at_a_time(analysis, staged):
    """No team loses a second player until every other has lost its first.

    Sixteen picks across eight original teams is two complete cycles, so each
    block of eight should name every team exactly once.
    """
    teams = {r.roster_id for r in analysis.snapshot.rosters}
    sources = [s.from_roster_id for s in staged.draft.selections]
    assert len(sources) % len(teams) == 0

    for start in range(0, len(sources), len(teams)):
        cycle = sources[start : start + len(teams)]
        assert set(cycle) == teams
        assert len(set(cycle)) == len(cycle)


def test_parity_holds_across_a_protection_round(analysis, plan):
    """The count runs over the whole draft, not per round.

    A format whose first round is half a cycle would let somebody lose a second
    player early if each round started the count again.
    """
    result = simulate_staged_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=analysis.config.new_teams,
        draft_format=StagedFormat.parse("draft 2, protect 1, draft 6"),
    )
    seen: set[int] = set()
    n_teams = len(analysis.snapshot.rosters)
    for selection in result.draft.selections:
        if len(seen) == n_teams:
            seen = set()
        assert selection.from_roster_id not in seen
        seen.add(selection.from_roster_id)


def test_protection_rounds_pull_the_best_survivors(analysis, plan, staged):
    events = {e.roster_id: e for e in staged.protections}
    assert len(events) == len(analysis.snapshot.rosters)

    drafted_in_round_one = {
        s.asset.asset_id for s in staged.draft.selections if s.round == 1
    }
    for roster_id, exposure in plan.by_team.items():
        survivors = [
            a for a in exposure.exposed if a.asset_id not in drafted_in_round_one
        ]
        best = max(survivors, key=lambda a: (a.value, a.name))
        assert [a.asset_id for a in events[roster_id].assets] == [best.asset_id]


def test_protected_players_are_never_drafted_afterwards(staged):
    protected = {a.asset_id for e in staged.protections for a in e.assets}
    later = {s.asset.asset_id for s in staged.draft.selections if s.round > 1}
    assert protected and not (protected & later)


def test_more_protection_leaves_the_new_teams_with_less(analysis, plan):
    def drafted_value(spec: str) -> float:
        result = simulate_staged_draft(
            plan,
            analysis.snapshot.rosters,
            analysis.settings,
            new_teams=analysis.config.new_teams,
            draft_format=StagedFormat.parse(spec),
        )
        return sum(s.asset.value for s in result.draft.selections)

    assert drafted_value("draft 2, protect 1, draft 6") > drafted_value(
        "draft 2, protect 3, draft 6"
    )


def test_selections_are_numbered_by_stage(staged):
    rounds = [s.round for s in staged.draft.selections]
    assert rounds == sorted(rounds)
    assert set(rounds) == {1, 2}
    assert [s.overall for s in staged.draft.selections] == list(
        range(1, len(staged.draft.selections) + 1)
    )


# --- reporting --------------------------------------------------------------


def test_run_staged_reports_the_lineup_each_new_team_drafted(analysis, draft_format):
    outcome = analysis.run_staged(strategy(), draft_format)
    table = drafted_lineup_frame(outcome)

    assert list(table.index) == [
        "QB",
        "RB 1",
        "RB 2",
        "WR 1",
        "WR 2",
        "TE",
        "FLEX",
        "SUPER_FLEX",
    ]
    assert list(table.columns) == [t.team_name for t in outcome.draft.expansion_rosters]
    assert not (table == "—").to_numpy().any()

    # Every cell names a drafted player and the pick they went at.
    for selection in outcome.draft.selections:
        cell = f"{selection.asset.name} ({selection.overall})"
        assert (table == cell).to_numpy().any()


def test_staged_outcome_carries_its_protection_log(analysis, draft_format):
    outcome = analysis.run_staged(strategy(), draft_format)
    df = protection_frame(outcome)
    assert set(df["protection_round"]) == {1}
    assert len(df) == len(analysis.snapshot.rosters)
    assert (df["n_protected"] == 1).all()


def test_a_single_pass_draft_has_no_staged_detail(analysis):
    outcome = analysis.run(strategy())
    assert outcome.staged is None
    assert protection_frame(outcome).empty


def test_staged_comparison_reports_both_gaps(analysis):
    outcomes = {
        spec: analysis.run_staged(strategy(), StagedFormat.parse(spec), name=spec)
        for spec in ("draft 2, protect 1, draft 6", "draft 2, protect 3, draft 6")
    }
    df = staged_comparison(outcomes).set_index("scenario")

    assert {"per_team_starter_gap", "per_team_total_gap"} <= set(df.columns)
    assert (df["picks_per_team"] == 8).all()
    assert df["lineups_complete"].all()
    # Protecting more leaves the new teams further behind, so the ask on each
    # original team to close the gap goes up.
    assert (
        df.loc["draft 2, protect 3, draft 6", "per_team_starter_gap"]
        >= df.loc["draft 2, protect 1, draft 6", "per_team_starter_gap"]
    )
