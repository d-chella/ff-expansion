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


def _drafted_positions(team):
    counts: dict[str, int] = {}
    for asset in team.assets:
        if asset.is_player:
            counts[asset.position] = counts.get(asset.position, 0) + 1
    return counts


def test_position_limits_cap_what_one_team_drafts(analysis):
    """Left alone, best-available will stack a flex-eligible position: a TE
    slot plus two flexes lets a team start three tight ends, which no manager
    actually does."""
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
        position_limits={"TE": 1},
    )
    for team in result.expansion_rosters:
        assert _drafted_positions(team).get("TE", 0) <= 1


def test_uncapped_positions_are_untouched_by_the_limit(analysis):
    """A cap on one position must not quietly constrain the others."""
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
        position_limits={"TE": 1},
    )
    for team in result.expansion_rosters:
        counts = _drafted_positions(team)
        assert sum(counts.values()) == analysis.settings.starter_count
        assert counts.get("RB", 0) + counts.get("WR", 0) >= 2


def test_a_position_limit_never_stalls_the_draft(analysis):
    """The cap is a preference, not a rule of the draft. Capping every
    position at one would otherwise leave nothing takeable and cut the draft
    short; teams must still come away with a full roster."""
    result = simulate_expansion_draft(
        _plan(analysis),
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
        position_limits={"QB": 1, "RB": 1, "WR": 1, "TE": 1},
    )
    for team in result.expansion_rosters:
        players = [a for a in team.assets if a.is_player]
        assert len(players) == analysis.settings.starter_count


def test_no_position_limits_leaves_the_draft_as_it_was(analysis):
    kwargs = {
        "rosters": analysis.snapshot.rosters,
        "settings": analysis.settings,
        "new_teams": 2,
        "roster_target": RosterTarget.starters(),
    }
    baseline = simulate_expansion_draft(_plan(analysis), **kwargs)
    explicit = simulate_expansion_draft(_plan(analysis), position_limits={}, **kwargs)
    assert [s.asset.asset_id for s in baseline.selections] == [
        s.asset.asset_id for s in explicit.selections
    ]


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


def test_donated_assets_are_credited_to_the_donor_not_the_receiver(analysis):
    """Regression: a donated pick must count as a loss for whoever gave it up.

    ``_distribute_donations`` used to re-stamp each asset with the *receiving*
    expansion team's roster id before handing it back, which meant
    ``losses_by_team`` silently filed every donation under the expansion team
    that got it instead of the existing team that lost it.
    """
    plan = _plan(analysis, PickDonationTopUp(inner=NominateValueStrategy()))
    result = simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.of(4),
    )
    existing_ids = {r.roster_id for r in analysis.snapshot.rosters}
    expansion_ids = {t.roster_id for t in result.expansion_rosters}
    losses = result.losses_by_team()

    assert set(losses) <= existing_ids
    assert not set(losses) & expansion_ids

    donated_by_existing_team = {
        a.asset_id for assets in plan.by_team.values() for a in assets.donated
    }
    assert donated_by_existing_team
    lost_ids = {a.asset_id for assets in losses.values() for a in assets}
    assert donated_by_existing_team <= lost_ids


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


# ------------------------------------------------------- the partial snake


def test_partial_snake_gives_the_second_team_back_to_back_picks():
    """Team 1 first, team 2 second and third, alternating from there."""
    assert DraftOrder(style="partial-snake").sequence(2, 9)[:9] == [
        0,
        1,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
    ]


def test_partial_snake_turns_once_where_a_snake_keeps_turning():
    partial = DraftOrder(style="partial-snake").sequence(2, 6)
    snake = DraftOrder(style="snake").sequence(2, 6)
    assert partial[:4] == snake[:4] == [0, 1, 1, 0]
    # From there the snake flips back; the partial snake just repeats.
    assert partial[4:] == [1, 0, 1, 0, 1, 0, 1, 0]
    assert snake[4:] == [0, 1, 1, 0, 0, 1, 1, 0]


def test_partial_snake_generalizes_past_two_teams():
    assert DraftOrder(style="partial-snake").sequence(3, 3) == [
        0,
        1,
        2,
        2,
        1,
        0,
        2,
        1,
        0,
    ]


def test_unknown_draft_styles_are_rejected():
    with pytest.raises(ValueError, match="partial-snake"):
        DraftOrder(style="zigzag")


def test_partial_snake_splits_a_nine_pick_draft_four_five(analysis):
    outcome = analysis.run(
        ProtectStrategy(protect_starters=True),
        roster_target=RosterTarget.starters(),
        draft_order=DraftOrder(style="partial-snake"),
    )
    per_team = sorted(
        sum(1 for a in t.assets if a.is_player) for t in outcome.draft.expansion_rosters
    )
    starters = analysis.settings.starter_count
    assert sum(per_team) == starters * 2
    assert per_team == [starters, starters]


# --------------------------------------------------- the development round


def _per_position_plan(analysis, **kwargs):
    from ff_expansion.scenarios import NominatePerPositionStrategy

    return build_exposure_plan(
        NominatePerPositionStrategy(value_ceiling=None, **kwargs),
        analysis.snapshot.valuations,
        analysis.context,
    )


def test_development_assets_are_kept_out_of_the_lineup_pool(analysis):
    plan = _per_position_plan(analysis)
    extras = {a.asset_id for a in plan.development_pool()}
    assert extras, "expected development nominations"
    assert not extras & {a.asset_id for a in plan.pool()}
    # They are still part of what each team put up, and of the floor maths.
    assert extras <= {a.asset_id for a in plan.all_exposed()}


def test_every_development_asset_is_drafted(analysis):
    plan = _per_position_plan(analysis)
    result = simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
    )
    allocated = {a.asset_id for assets in result.development.values() for a in assets}
    assert allocated == {a.asset_id for a in plan.development_pool()}
    # Shared out between the new teams, not dumped on one.
    counts = [len(v) for v in result.development.values()]
    assert max(counts) - min(counts) <= 1


def test_development_assets_land_outside_the_active_roster(analysis):
    """Otherwise they would inflate starter or bench value."""
    from ff_expansion.models import AssetGroup

    plan = _per_position_plan(analysis)
    result = simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
    )
    for assets in result.development.values():
        for asset in assets:
            expected = AssetGroup.PICK if asset.is_pick else AssetGroup.TAXI
            assert asset.group is expected

    starters = analysis.settings.starter_count
    for team in result.expansion_rosters:
        active = [
            a for a in team.assets if a.is_player and a.group is AssetGroup.ACTIVE
        ]
        assert len(active) == starters


def test_development_assets_count_as_losses(analysis):
    plan = _per_position_plan(analysis)
    result = simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
        max_losses_per_team=3,
    )
    losses = result.losses_by_team()
    extras = {a.asset_id for assets in result.development.values() for a in assets}
    lost_ids = {a.asset_id for assets in losses.values() for a in assets}
    assert extras <= lost_ids
    # The cap governs the lineup draft; the development slot is on top of it.
    for assets in losses.values():
        from_lineup = [a for a in assets if a.asset_id not in extras]
        assert len(from_lineup) <= 3


def test_each_pool_starts_with_a_different_team():
    """Nobody should open every pool the new teams pick from."""
    order = DraftOrder()
    assert order.sequence(2, 3, pool=0)[0] == 0
    assert order.sequence(2, 3, pool=1)[0] == 1
    # Two teams, three pools: the rotation wraps, so it alternates 0, 1, 0.
    assert order.sequence(2, 3, pool=2)[0] == 0
    # Three teams rotate through all three.
    assert [order.sequence(3, 2, pool=p)[0] for p in range(3)] == [0, 1, 2]


def test_the_development_round_opens_with_the_other_team(analysis):
    """The lineup draft opens with team 1, so the extras open with team 2."""
    plan = _per_position_plan(analysis)
    result = simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
    )
    first_lineup_pick = result.selections[0].expansion_roster_id
    best_extra = plan.development_pool()[0]
    first_extra = next(
        rid
        for rid, assets in result.development.items()
        if any(a.asset_id == best_extra.asset_id for a in assets)
    )
    assert first_extra != first_lineup_pick


def test_free_agency_opens_with_the_lineup_drafters_team_again(analysis):
    """Pool 2 of three, two teams: the rotation brings it back around."""
    from ff_expansion.freeagency import run_free_agency

    plan = _per_position_plan(analysis)
    result = simulate_expansion_draft(
        plan,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=2,
        roster_target=RosterTarget.starters(),
    )
    fa = run_free_agency(result, analysis.snapshot.free_agents, analysis.settings)
    first_signing = next(s for s in fa.signings if s.phase == "expansion")
    assert first_signing.roster_id == result.selections[0].expansion_roster_id
