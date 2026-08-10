"""Expansion draft simulation, roster targets and free agency."""

from __future__ import annotations

import pytest

from ff_expansion.config import DraftOrder, RosterTarget
from ff_expansion.draft import simulate_expansion_draft
from ff_expansion.scenarios import (
    NominateValueStrategy,
    PickDonationTopUp,
    ProtectStrategy,
    build_exposure_plan,
)


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("snake", [0, 1, 2, 2, 1, 0, 0, 1, 2]),
        ("linear", [0, 1, 2, 0, 1, 2, 0, 1, 2]),
    ],
)
def test_draft_order_sequences(style, expected):
    assert DraftOrder(style=style).sequence(3, 3) == expected


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (RosterTarget.starters(), 8),
        (RosterTarget.full(), 13),
        (RosterTarget.of(6), 6),
        (RosterTarget.between(0.5), 11),
    ],
)
def test_roster_target_resolution(target, expected):
    assert target.resolve(starter_count=8, active_roster_size=13) == expected


def _plan(analysis, strategy=None):
    return build_exposure_plan(
        strategy or ProtectStrategy(protect_starters=True),
        analysis.snapshot.valuations,
        analysis.context,
    )


def test_draft_fills_every_expansion_roster(analysis):
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(5),
    )
    assert len(result.expansion_rosters) == 2
    assert len(result.selections) == 10
    for team in result.expansion_rosters:
        assert len([a for a in team.assets if a.is_player]) == 5


def test_drafted_players_leave_their_original_rosters(analysis):
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(4),
    )
    taken = {s.asset.asset_id for s in result.selections}
    remaining = {a.asset_id for r in result.remaining_rosters for a in r.assets}
    assert taken
    assert not taken & remaining


def test_no_player_is_drafted_twice(analysis):
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=3,
        roster_target=RosterTarget.of(6),
    )
    ids = [s.asset.asset_id for s in result.selections]
    assert len(ids) == len(set(ids))


def test_loss_cap_limits_damage_to_any_one_team(analysis):
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(8),
        max_losses_per_team=1,
    )
    counts = {rid: len(a) for rid, a in result.losses_by_team().items()}
    assert counts
    assert max(counts.values()) == 1


def test_uncapped_draft_can_hit_one_team_repeatedly(analysis):
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(8),
        max_losses_per_team=None,
    )
    counts = {rid: len(a) for rid, a in result.losses_by_team().items()}
    assert max(counts.values()) > 1


def test_expansion_teams_leave_a_slot_empty_only_when_the_pool_is_dry(analysis):
    """A lineup hole is allowed only if nothing undrafted could have filled it.

    Protecting starters leaves an RB-thin pool, so some slot genuinely cannot be
    filled — but the draft must never strand a slot it had the players for.
    """
    from ff_expansion.models import SLOT_ELIGIBILITY
    from ff_expansion.teams import optimal_lineup

    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
    )
    leftover_positions = {a.position for a in result.undrafted}
    for team in result.expansion_rosters:
        players = [a for a in team.assets if a.is_player]
        for slot in optimal_lineup(players, analysis.settings).unfilled:
            assert not SLOT_ELIGIBILITY[slot] & leftover_positions, (
                f"{team.team_name} left {slot} empty with fills still available"
            )


@pytest.mark.parametrize("style", ["snake", "linear"])
def test_draft_follows_the_configured_order(analysis, style):
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(4),
        draft_order=DraftOrder(style=style),
    )
    picking = [s.expansion_team_name for s in result.selections]
    expected_second_round = (
        picking[1] if style == "snake" else picking[0]
    )  # snake turns; linear repeats
    assert picking[2] == expected_second_round
    assert len(set(picking)) == 2


def test_donated_assets_go_to_expansion_teams_not_the_pool(analysis):
    plan = _plan(analysis, PickDonationTopUp(inner=NominateValueStrategy()))
    result = simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(4),
    )
    donated_ids = {a.asset_id for assets in result.donations.values() for a in assets}
    assert donated_ids
    assert not donated_ids & {s.asset.asset_id for s in result.selections}
    held = {a.asset_id for t in result.expansion_rosters for a in t.assets}
    assert donated_ids <= held
    # Donations also count as losses for the teams that gave them up.
    assert donated_ids <= {
        a.asset_id for assets in result.losses_by_team().values() for a in assets
    }


def test_loss_order_follows_the_draft(analysis):
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(5),
    )
    order = result.loss_order()
    first_hit = result.selections[0].from_roster_id
    assert order[0] == first_hit
    assert len(order) == len(set(order))
