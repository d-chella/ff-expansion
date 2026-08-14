"""Post-draft free agency: position caps, coverage, ordering, value reporting."""

from __future__ import annotations

import pytest

from ff_expansion.config import DraftOrder, RosterTarget
from ff_expansion.draft import DraftResult, simulate_expansion_draft
from ff_expansion.freeagency import (
    DEFAULT_POSITION_LIMITS,
    FreeAgencyResult,
    run_free_agency,
)
from ff_expansion.models import Asset, AssetGroup, AssetKind, LeagueSettings, TeamRoster
from ff_expansion.scenarios import ProtectStrategy, build_exposure_plan

# --------------------------------------------------------------------------
# Local fixtures for the position-rule tests.
#
# The shared `snapshot`/`analysis` free-agent pool (see conftest.py) cycles
# QB/RB/WR/WR/TE evenly and is only 40 players deep — realistic, but too
# shallow and too balanced to ever threaten the default caps or prove the
# coverage preference changed anything. These build small, deliberately
# skewed pools locally so the rules being tested actually have to do
# something; the shared fixture is reserved for the tests further down that
# exercise the real draft -> free-agency pipeline.
# --------------------------------------------------------------------------


def _settings() -> LeagueSettings:
    starters = ("QB", "RB", "RB", "WR", "WR", "TE", "FLEX")
    return LeagueSettings(
        league_id="fa-test",
        name="FA Test League",
        season=2026,
        num_teams=4,
        roster_positions=(*starters, *(["BN"] * 8)),
        starter_slots=starters,
        bench_slots=8,
        taxi_slots=0,
        reserve_slots=0,
        is_superflex=False,
        qb_slots=1,
        te_premium=0.0,
        ppr=1.0,
        draft_rounds=4,
    )


def _agent(position: str, value: float, id_: str) -> Asset:
    return Asset(
        asset_id=id_,
        name=f"{position}-{id_}",
        kind=AssetKind.PLAYER,
        group=AssetGroup.FREE_AGENT,
        position=position,
        value=value,
    )


def _empty_team(roster_id: int, name: str) -> TeamRoster:
    return TeamRoster(roster_id=roster_id, team_name=name)


def _two_empty_expansion_teams() -> list[TeamRoster]:
    return [_empty_team(201, "Expansion Alpha"), _empty_team(202, "Expansion Bravo")]


def _draft_result(expansion: list[TeamRoster]) -> DraftResult:
    """A bare draft result with no history — just rosters left to fill.

    ``run_free_agency`` only reads ``expansion_rosters``, ``remaining_rosters``,
    ``losses_by_team()`` and ``loss_order()``. An empty draft (no selections,
    no donations, no remaining rosters) means phase 2 has nothing to do,
    which keeps these tests focused on phase 1 (expansion signings).
    """
    return DraftResult(expansion_rosters=expansion, remaining_rosters=[])


def _positions_held(team: TeamRoster) -> dict[str, int]:
    counts: dict[str, int] = {}
    for a in team.players:
        counts[a.position] = counts.get(a.position, 0) + 1
    return counts


def _qb_te_heavy_pool() -> list[Asset]:
    """QB and TE dominate value; RB/WR are scarcer and cheaper.

    Deliberately unlike the shared fixture's pool: greedy-by-value alone
    would stack QB and TE well past the default caps here, so asserting the
    cap holds is actually testing something rather than being vacuously true.
    """
    return [
        *(_agent("QB", 3000 - i * 10, f"qb{i}") for i in range(20)),
        *(_agent("TE", 2000 - i * 10, f"te{i}") for i in range(20)),
        *(_agent("RB", 1000 - i * 10, f"rb{i}") for i in range(10)),
        *(_agent("WR", 500 - i * 10, f"wr{i}") for i in range(10)),
    ]


def _balanced_pool(per_position: int = 6) -> list[Asset]:
    """Enough of each position to cover every team, but tiered by value
    (QB > RB > WR > TE) so, absent the coverage preference, greedy-by-value
    alone stacks the priciest position before ever touching the others.
    """
    tiers = [("QB", 500), ("RB", 300), ("WR", 250), ("TE", 200)]
    return [
        _agent(pos, base - i * 5, f"{pos.lower()}{i}")
        for pos, base in tiers
        for i in range(per_position)
    ]


# --------------------------------------------------------------------------
# Positional roster caps
# --------------------------------------------------------------------------


def test_default_position_limits_are_five_qb_four_te():
    assert DEFAULT_POSITION_LIMITS == {"QB": 5, "TE": 4}


def test_expansion_roster_never_exceeds_default_position_caps():
    result = run_free_agency(
        _draft_result(_two_empty_expansion_teams()),
        _qb_te_heavy_pool(),
        _settings(),
        expansion_target=12,
    )
    for team in result.expansion_rosters:
        counts = _positions_held(team)
        assert counts.get("QB", 0) <= DEFAULT_POSITION_LIMITS["QB"]
        assert counts.get("TE", 0) <= DEFAULT_POSITION_LIMITS["TE"]
        # The cap must not leave the team short when players were available.
        assert len(team.players) == 12


def test_position_caps_are_configurable_and_can_be_disabled():
    pool = _qb_te_heavy_pool()  # `run_free_agency` sorts a copy; safe to reuse.

    tight = run_free_agency(
        _draft_result(_two_empty_expansion_teams()),
        pool,
        _settings(),
        expansion_target=12,
        position_limits={"QB": 3},
    )
    tight_counts = [_positions_held(t) for t in tight.expansion_rosters]
    assert all(c.get("QB", 0) <= 3 for c in tight_counts)
    # TE has no entry in this mapping, so it must be uncapped -- free to run
    # past even the *default* TE limit.
    assert any(c.get("TE", 0) > DEFAULT_POSITION_LIMITS["TE"] for c in tight_counts)

    disabled = run_free_agency(
        _draft_result(_two_empty_expansion_teams()),
        pool,
        _settings(),
        expansion_target=12,
        position_limits={},
    )
    disabled_counts = [_positions_held(t) for t in disabled.expansion_rosters]
    assert any(c.get("QB", 0) > DEFAULT_POSITION_LIMITS["QB"] for c in disabled_counts)
    # Still reaches the target -- disabling the cap doesn't strand anyone.
    assert all(len(t.players) == 12 for t in disabled.expansion_rosters)


# --------------------------------------------------------------------------
# Positional coverage preference
# --------------------------------------------------------------------------


def test_expansion_team_covers_every_min_new_position_when_pool_allows():
    result = run_free_agency(
        _draft_result(_two_empty_expansion_teams()),
        _balanced_pool(),
        _settings(),
        expansion_target=4,
    )
    for team in result.expansion_rosters:
        assert {a.position for a in team.players} == {"QB", "RB", "WR", "TE"}


def test_coverage_preference_diversifies_before_stacking():
    """Same pool and target; only ``min_new_positions`` differs.

    Disabled, nothing stops a team from taking the priciest position (QB in
    this pool) with every pick. Enabled (the default), the second pick must
    cover a new position before a team can double up on its first.
    """
    pool = _balanced_pool()

    stacked = run_free_agency(
        _draft_result(_two_empty_expansion_teams()),
        pool,
        _settings(),
        expansion_target=2,
        min_new_positions=(),
    )
    for team in stacked.expansion_rosters:
        assert {a.position for a in team.players} == {"QB"}

    diversified = run_free_agency(
        _draft_result(_two_empty_expansion_teams()),
        pool,
        _settings(),
        expansion_target=2,
    )
    for team in diversified.expansion_rosters:
        assert {a.position for a in team.players} == {"QB", "RB"}


def test_coverage_preference_falls_through_when_a_position_is_unavailable():
    """A position with zero free agents must not stall the team's picks.

    The interaction rule: coverage is a soft preference, so if the only
    players left at an uncovered position are gone, picking falls back to
    best-available rather than leaving the team short.
    """
    team = _empty_team(301, "Expansion Alpha")
    pool = [
        *(_agent("QB", 900 - i * 10, f"qb{i}") for i in range(6)),
        *(_agent("RB", 800 - i * 10, f"rb{i}") for i in range(6)),
        *(_agent("WR", 700 - i * 10, f"wr{i}") for i in range(6)),
        # No TE anywhere in the pool -- "TE" can never be covered.
    ]
    result = run_free_agency(
        _draft_result([team]), pool, _settings(), expansion_target=6
    )
    (signed_team,) = result.expansion_rosters
    assert len(signed_team.players) == 6
    assert {a.position for a in signed_team.players} <= {"QB", "RB", "WR"}


# --------------------------------------------------------------------------
# Alternating snake order (requirement: verify it, don't reinvent it)
# --------------------------------------------------------------------------


def test_expansion_signings_follow_the_configured_snake_order():
    teams = _two_empty_expansion_teams()
    pool = [
        _agent(pos, 100 - i, f"a{i}")
        for i, pos in enumerate(["QB", "RB", "WR", "TE"] * 3)
    ]
    result = run_free_agency(
        _draft_result(teams), pool, _settings(), expansion_target=4
    )

    expected_order = [teams[i].roster_id for i in DraftOrder().sequence(2, 4)]
    actual_order = [s.roster_id for s in result.signings if s.phase == "expansion"]
    assert actual_order == expected_order


# --------------------------------------------------------------------------
# Full pipeline: draft -> free agency against the shared fixture league.
# --------------------------------------------------------------------------


@pytest.fixture
def draft_result(analysis) -> DraftResult:
    plan = build_exposure_plan(
        ProtectStrategy(protect_starters=True),
        analysis.snapshot.valuations,
        analysis.context,
    )
    return simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(5),
    )


@pytest.fixture
def fa_result(analysis, draft_result) -> FreeAgencyResult:
    return run_free_agency(
        draft_result, analysis.snapshot.free_agents, analysis.settings
    )


def test_expansion_teams_sign_before_existing_teams(fa_result):
    orders_by_phase: dict[str, list[int]] = {"expansion": [], "existing": []}
    for s in fa_result.signings:
        orders_by_phase[s.phase].append(s.order)
    assert orders_by_phase["expansion"]  # sanity: expansion signings happened
    assert orders_by_phase["existing"]  # sanity: existing signings happened
    assert max(orders_by_phase["expansion"]) < min(orders_by_phase["existing"])


def test_no_free_agent_signed_twice(fa_result):
    ids = [s.asset.asset_id for s in fa_result.signings]
    assert ids
    assert len(ids) == len(set(ids))


def test_existing_teams_replace_exactly_what_they_lost(draft_result, fa_result):
    player_losses = {
        rid: sum(1 for a in assets if a.is_player)
        for rid, assets in draft_result.losses_by_team().items()
    }
    assert any(n > 0 for n in player_losses.values())  # sanity: the draft hit someone

    existing_signings: dict[int, int] = {}
    for s in fa_result.signings:
        if s.phase == "existing":
            existing_signings[s.roster_id] = existing_signings.get(s.roster_id, 0) + 1

    for rid, lost in player_losses.items():
        if lost:
            assert existing_signings.get(rid, 0) == lost


# --------------------------------------------------------------------------
# value_added() / value_added_by_phase()
# --------------------------------------------------------------------------


def test_value_added_matches_signings(fa_result):
    expected: dict[int, float] = {}
    for s in fa_result.signings:
        expected[s.roster_id] = expected.get(s.roster_id, 0.0) + s.asset.value
    assert expected  # sanity: there were signings to compare against
    assert fa_result.value_added() == pytest.approx(expected)


def test_value_added_by_phase_matches_signings(fa_result):
    expected = {"expansion": 0.0, "existing": 0.0}
    for s in fa_result.signings:
        expected[s.phase] += s.asset.value
    # sanity: the fixture actually exercises both phases.
    assert expected["expansion"] > 0
    assert expected["existing"] > 0
    assert fa_result.value_added_by_phase() == pytest.approx(expected)


def test_value_added_by_phase_has_both_keys_even_with_no_signings():
    empty = FreeAgencyResult()
    assert empty.value_added_by_phase() == {"expansion": 0.0, "existing": 0.0}
    assert empty.value_added() == {}
