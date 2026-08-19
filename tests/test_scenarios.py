"""Baselines and the exposure strategies built on top of them."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

import pytest

from ff_expansion.baselines import compute_baselines
from ff_expansion.config import DiscountFactor
from ff_expansion.scenarios import (
    DEFAULT_NOMINATION_CEILING,
    NominateCountStrategy,
    NominatePerPositionStrategy,
    NominateValueStrategy,
    PickDonationTopUp,
    ProtectStrategy,
    TwoPoolNominateStrategy,
    build_exposure_plan,
)


def test_discount_factor_applies_pct_then_absolute():
    discount = DiscountFactor(pct=0.10, absolute=100)
    assert discount.apply(1000) == pytest.approx(800)
    assert discount.amount(1000) == pytest.approx(200)


def test_discount_factor_never_goes_negative():
    assert DiscountFactor(absolute=5000).apply(1000) == 0.0


def test_zero_discount_leaves_baseline_at_the_league_minimum(snapshot):
    baselines = compute_baselines(snapshot.valuations)
    assert baselines.starter_baseline == baselines.min_starter_value
    assert baselines.starter_discount_amount == 0.0


def test_baselines_sit_below_the_weakest_team(analysis):
    baselines = analysis.baselines
    starters = [v.starter_value for v in analysis.snapshot.valuations]
    assert baselines.min_starter_value == pytest.approx(min(starters))
    assert baselines.starter_baseline < baselines.min_starter_value
    assert baselines.starter_discount_amount == pytest.approx(
        baselines.min_starter_value * 0.10
    )


def test_baseline_quantile_relaxes_the_reference_team(snapshot):
    strict = compute_baselines(snapshot.valuations)
    relaxed = compute_baselines(snapshot.valuations, starter_quantile=0.5)
    assert relaxed.min_starter_value > strict.min_starter_value


def test_protect_starters_exposes_only_the_bench(analysis):
    plan = build_exposure_plan(
        ProtectStrategy(protect_starters=True),
        analysis.snapshot.valuations,
        analysis.context,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        starter_ids = {a.asset_id for a in team.starters}
        assert {a.asset_id for a in exposure.protected} == starter_ids
        assert not {a.asset_id for a in exposure.exposed} & starter_ids
        assert exposure.exposed_value == pytest.approx(team.bench_value)


def test_protect_count_exposes_everything_below_the_cut(analysis):
    plan = build_exposure_plan(
        ProtectStrategy(protect_count=10),
        analysis.snapshot.valuations,
        analysis.context,
    )
    size = analysis.settings.normalized_roster_size
    for exposure in plan.by_team.values():
        assert len(exposure.protected) == 10
        assert len(exposure.exposed) <= size - 10
        # Nothing exposed is worth more than the cheapest protected player.
        if exposure.exposed:
            assert max(a.value for a in exposure.exposed) <= min(
                a.value for a in exposure.protected
            )


def test_nominate_count_exposes_the_cheapest_players(analysis):
    """With the QB requirement off, this rule is pure cheapest-``count``."""
    plan = build_exposure_plan(
        NominateCountStrategy(count=3, require_positions=()),
        analysis.snapshot.valuations,
        analysis.context,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        assert len(exposure.exposed) == 3
        real = [a for a in team.normalized_players if not a.is_replacement]
        cheapest = sorted(a.value for a in real)[:3]
        assert sorted(a.value for a in exposure.exposed) == pytest.approx(cheapest)


def test_nominate_value_clears_the_baseline_target(analysis):
    strategy = NominateValueStrategy(target_mode="share", value_ceiling=None)
    plan = build_exposure_plan(strategy, analysis.snapshot.valuations, analysis.context)
    target = analysis.context.scaled(analysis.baselines.total_baseline, "share")
    assert target > 0
    for exposure in plan.by_team.values():
        assert exposure.exposed_value >= target
        assert exposure.shortfall == 0.0


def test_nominate_value_full_mode_asks_for_more_than_share_mode(analysis):
    """The ceiling is lifted: the fixture's cheap-player pool is thin enough
    that both floors would otherwise clamp to the same maximal set."""
    share = build_exposure_plan(
        NominateValueStrategy(target_mode="share", value_ceiling=None),
        analysis.snapshot.valuations,
        analysis.context,
    )
    full = build_exposure_plan(
        NominateValueStrategy(target_mode="full", value_ceiling=None),
        analysis.snapshot.valuations,
        analysis.context,
    )
    assert full.pool_value > share.pool_value


def test_two_pool_nomination_clears_both_baselines(analysis):
    plan = build_exposure_plan(
        TwoPoolNominateStrategy(target_mode="share", value_ceiling=None),
        analysis.snapshot.valuations,
        analysis.context,
    )
    starter_target = analysis.context.scaled(
        analysis.baselines.starter_baseline, "share"
    )
    bench_target = analysis.context.scaled(analysis.baselines.bench_baseline, "share")
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        starter_ids = {a.asset_id for a in team.starters}
        from_starters = [a for a in exposure.exposed if a.asset_id in starter_ids]
        from_bench = [a for a in exposure.exposed if a.asset_id not in starter_ids]
        assert sum(a.value for a in from_starters) >= starter_target
        assert sum(a.value for a in from_bench) >= bench_target


def test_pick_donation_covers_the_discount(analysis):
    inner = NominateValueStrategy(target_mode="share")
    plan = build_exposure_plan(
        PickDonationTopUp(inner=inner, target_mode="share"),
        analysis.snapshot.valuations,
        analysis.context,
    )
    owed = analysis.context.scaled(analysis.baselines.total_discount_amount, "share")
    assert owed > 0
    for exposure in plan.by_team.values():
        assert exposure.donated, "expected picks or taxi players to be donated"
        assert exposure.donated_value >= owed
        # Donations come out of picks/taxi, never the drafted pool.
        exposed_ids = {a.asset_id for a in exposure.exposed}
        assert not exposed_ids & {a.asset_id for a in exposure.donated}


def test_no_donation_when_the_discount_is_zero(snapshot, expansion_config):
    from dataclasses import replace

    from ff_expansion.pipeline import ExpansionAnalysis

    config = replace(
        expansion_config,
        starter_discount=DiscountFactor(),
        bench_discount=DiscountFactor(),
    )
    analysis = ExpansionAnalysis(snapshot=snapshot, config=config)
    plan = build_exposure_plan(
        PickDonationTopUp(inner=NominateValueStrategy()),
        analysis.snapshot.valuations,
        analysis.context,
    )
    assert all(not e.donated for e in plan.by_team.values())


def test_plan_pool_is_sorted_and_complete(analysis):
    plan = build_exposure_plan(
        ProtectStrategy(protect_starters=True),
        analysis.snapshot.valuations,
        analysis.context,
    )
    pool = plan.pool()
    assert pool == sorted(pool, key=lambda a: (-a.value, a.name))
    assert len(pool) == sum(len(e.exposed) for e in plan.by_team.values())


# ---------------------------------------------------- the nomination ceiling


def _ceiling_plan(analysis, strategy):
    return build_exposure_plan(strategy, analysis.snapshot.valuations, analysis.context)


def test_the_ceiling_is_on_by_default_at_the_documented_value():
    assert DEFAULT_NOMINATION_CEILING == 5000.0
    assert NominateCountStrategy().value_ceiling == 5000.0
    assert NominateValueStrategy().value_ceiling == 5000.0
    assert TwoPoolNominateStrategy().value_ceiling == 5000.0


def test_no_player_over_the_ceiling_is_nominated(analysis):
    """The fixture's players are all expensive, so pick a ceiling that bites."""
    ceiling = 9_000.0
    plan = _ceiling_plan(
        analysis,
        NominateCountStrategy(count=2, value_ceiling=ceiling, require_positions=()),
    )
    exposed = plan.pool()
    assert exposed, "expected a non-empty pool"
    assert max(a.value for a in exposed) <= ceiling


def test_the_ceiling_holds_for_a_value_floor_too(analysis):
    ceiling = 9_000.0
    floor = analysis.context.scaled(analysis.baselines.starter_baseline, "per_team")
    plan = _ceiling_plan(
        analysis,
        NominateValueStrategy(
            count=3, target=floor, value_ceiling=ceiling, require_positions=()
        ),
    )
    assert max(a.value for a in plan.pool()) <= ceiling


def test_the_count_is_honoured_even_when_the_ceiling_leaves_too_few(analysis):
    """A team with no cheap depth still has to nominate its quota.

    Set the ceiling below every player in the league: rather than nominating
    nobody, each team gives up its cheapest players and the count contract
    survives.
    """
    plan = _ceiling_plan(
        analysis,
        NominateCountStrategy(count=3, value_ceiling=1.0, require_positions=()),
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        assert len(exposure.exposed) == 3
        real = sorted(
            (a for a in team.normalized_players if not a.is_replacement),
            key=lambda a: a.value,
        )
        assert {a.asset_id for a in exposure.exposed} == {a.asset_id for a in real[:3]}


def test_lifting_the_ceiling_lets_expensive_players_back_in(analysis):
    capped = _ceiling_plan(
        analysis, NominateValueStrategy(count=3, target=30_000, value_ceiling=9_000)
    )
    uncapped = _ceiling_plan(
        analysis, NominateValueStrategy(count=3, target=30_000, value_ceiling=None)
    )
    assert max(a.value for a in uncapped.pool()) > 9_000
    assert max(a.value for a in capped.pool()) <= 9_000
    # The floor is the same either way, so the ceiling costs the league value.
    assert capped.pool_value < uncapped.pool_value


def test_the_ceiling_does_not_touch_the_protect_rules(analysis):
    """Protect rules expose everything unprotected, expensive or not."""
    plan = _ceiling_plan(analysis, ProtectStrategy(protect_starters=True))
    assert max(a.value for a in plan.pool()) > DEFAULT_NOMINATION_CEILING


# -------------------------------------------- rule 5: one player per position


def _per_position(analysis, **kwargs):
    return build_exposure_plan(
        NominatePerPositionStrategy(**kwargs),
        analysis.snapshot.valuations,
        analysis.context,
    )


def test_per_position_nominates_one_at_each_position(analysis):
    plan = _per_position(analysis, value_ceiling=None)
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        counts = Counter(a.position for a in exposure.exposed)
        real = [a for a in team.normalized_players if not a.is_replacement]
        for position in ("QB", "RB", "WR", "TE"):
            has_any = any(a.position == position for a in real)
            assert counts.get(position, 0) == (1 if has_any else 0)


def test_per_position_clears_the_starter_floor(analysis):
    """The quota alone isn't the ask — the four together must reach the floor."""
    plan = _per_position(analysis, value_ceiling=None)
    floor = analysis.context.starter_floor()
    assert floor > 0
    for exposure in plan.by_team.values():
        assert exposure.exposed_value >= floor
        assert exposure.shortfall == 0.0


def test_per_position_is_the_cheapest_set_that_clears_the_floor(analysis):
    """Managers still act in self-interest, inside both constraints.

    A floor set above what the four cheapest would be worth forces a more
    expensive set, and the result must still be the cheapest qualifying one —
    verified by brute force over every one-per-position combination.
    """
    from itertools import product

    positions = ("QB", "RB", "WR", "TE")
    cheapest_total = min(
        sum(
            min(a.value for a in team.normalized_players if a.position == p)
            for p in positions
        )
        for team in analysis.snapshot.valuations
    )
    floor = cheapest_total * 1.3
    plan = _per_position(
        analysis, value_ceiling=None, target=floor, development_slot=False
    )

    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        real = [a for a in team.normalized_players if not a.is_replacement]
        by_position = [[a for a in real if a.position == p] for p in positions]
        qualifying = [
            sum(a.value for a in combo)
            for combo in product(*by_position)
            if sum(a.value for a in combo) >= floor
        ]
        assert exposure.exposed_value == pytest.approx(min(qualifying))


def test_per_position_reports_a_shortfall_it_cannot_clear(analysis):
    """An unreachable floor is reported, not silently met."""
    plan = _per_position(analysis, value_ceiling=None, target=10_000_000.0)
    for exposure in plan.by_team.values():
        assert len(exposure.exposed) == 5  # four positions plus the extra
        assert exposure.shortfall > 0


def test_per_position_skips_a_position_the_team_does_not_have(analysis):
    """A team cannot give up what it does not have."""
    plan = _per_position(
        analysis,
        positions=("QB", "K"),
        value_ceiling=None,
        target=1.0,
        development_slot=False,
    )
    for exposure in plan.by_team.values():
        assert [a.position for a in exposure.exposed] == ["QB"]
        assert "no K" in exposure.note


def test_the_positional_quota_outranks_the_value_ceiling(analysis):
    """A team whose only TE is expensive still has to nominate that TE."""
    plan = _per_position(analysis, value_ceiling=1.0, target=1.0)
    for exposure in plan.by_team.values():
        assert len(exposure.exposed) == 5
    assert max(a.value for a in plan.pool()) > 1.0


def test_per_position_pool_is_playable_at_every_position(analysis):
    """The whole point: no position can be missing from the pool."""
    plan = _per_position(analysis)
    counts = Counter(a.position for a in plan.pool())
    n_teams = len(analysis.snapshot.valuations)
    for position in ("QB", "RB", "WR", "TE"):
        assert counts[position] == n_teams


# ------------------------------------------------- the positional baseline


def test_positional_baseline_takes_the_weakest_team_at_each_position(analysis):
    """Same reference point as the other baselines: the floor, not the norm."""
    baselines = analysis.baselines
    for position, value in baselines.positional_starter_averages.items():
        per_team = [
            fmean(values)
            for team in analysis.snapshot.valuations
            if (values := [a.value for a in team.starters if a.position == position])
        ]
        expected = baselines.starter_discount.apply(min(per_team))
        assert value == pytest.approx(expected)
        assert (
            value < baselines.starter_discount.apply(fmean(per_team))
            or len(set(per_team)) == 1
        )


def test_positional_baseline_names_the_team_that_set_each_floor(analysis):
    baselines = analysis.baselines
    names = {v.team_name for v in analysis.snapshot.valuations}
    assert set(baselines.positional_starter_teams) == set(
        baselines.positional_starter_averages
    )
    for position, team_name in baselines.positional_starter_teams.items():
        assert team_name in names
        owner = next(
            v for v in analysis.snapshot.valuations if v.team_name == team_name
        )
        mine = fmean([a.value for a in owner.starters if a.position == position])
        assert baselines.starter_discount.apply(mine) == pytest.approx(
            baselines.positional_starter_averages[position]
        )


def test_positional_baseline_counts_players_by_position_not_slot(analysis):
    """A QB in SUPER_FLEX is a QB; an RB in FLEX is an RB."""
    team = analysis.snapshot.valuations[0]
    by_slot = dict(team.lineup.slots)
    flexed = [
        asset
        for slot, asset in by_slot.items()
        if asset is not None and slot in {"FLEX", "SUPER_FLEX"}
    ]
    assert flexed, "fixture should start someone in a flex slot"
    for asset in flexed:
        same_position = [a for a in team.starters if a.position == asset.position]
        assert asset in same_position


def test_positional_baseline_sums_its_parts(analysis):
    baselines = analysis.baselines
    assert baselines.positional_baseline == pytest.approx(
        sum(baselines.positional_starter_averages.values())
    )


def test_the_development_slot_adds_a_fifth_position_free_asset(analysis):
    plan = _per_position(analysis, value_ceiling=None)
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        assert len(exposure.exposed) == 5
        # Exactly one is neither a positional pick nor a duplicate of one.
        positions = Counter(a.position for a in exposure.exposed)
        extra = sum(v for p, v in positions.items() if p in ("QB", "RB", "WR", "TE"))
        assert len(exposure.exposed) - extra == 1 or max(positions.values()) == 2


def test_the_development_asset_is_taxi_eligible_or_a_qualifying_pick(analysis):
    settings = analysis.settings
    wanted_season = settings.season + 1
    plan = _per_position(analysis, value_ceiling=None)

    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        positional = {a.asset_id for a in exposure.exposed if a.position != "PICK"}
        extras = [a for a in exposure.exposed if a.asset_id not in positional] or [
            a for a in exposure.exposed if settings.is_taxi_eligible(a)
        ]
        assert extras, "expected a development asset"
        for asset in extras:
            assert settings.is_taxi_eligible(asset) or (
                asset.pick_id is not None and asset.pick_id.season == wanted_season
            )


def test_the_development_slot_lowers_the_average_nomination(analysis):
    """The point of the extra asset: same floor, cheaper average nominee."""
    floor = analysis.context.positional_floor()
    with_slot = _per_position(analysis, value_ceiling=None)
    without = _per_position(analysis, value_ceiling=None, development_slot=False)

    for team in analysis.snapshot.valuations:
        five = with_slot.by_team[team.roster_id]
        four = without.by_team[team.roster_id]
        assert len(five.exposed) == 5
        assert len(four.exposed) == 4
        # Both clear the same floor...
        assert five.exposed_value >= floor
        assert four.exposed_value >= floor
        # ...but spread across more assets, so each one is cheaper on average.
        assert five.exposed_value / 5 < four.exposed_value / 4


def _development_assets(plan, settings):
    """The development nomination from each team, if it made one."""
    return [a for e in plan.by_team.values() for a in e.development]


def test_development_min_value_holds_the_slot_to_a_real_asset(analysis):
    """Without a floor the slot can be satisfied by whatever is cheapest, which
    meets the count while handing over nothing worth having."""
    settings = analysis.settings
    unfloored = _development_assets(
        _per_position(analysis, value_ceiling=None), settings
    )
    floored = _development_assets(
        _per_position(analysis, value_ceiling=None, development_min_value=1_400),
        settings,
    )
    assert unfloored, "expected a development asset to compare against"
    assert min(a.value for a in unfloored) < 1_400, "fixture no longer exercises this"
    assert all(a.value >= 1_400 for a in floored)


def test_development_floor_is_hard_not_a_preference(analysis):
    """Unlike the value ceiling, which bends so a thin roster can still meet
    its count, nothing below the floor is added back: a team with nothing that
    good offers no development asset at all."""
    plan = _per_position(analysis, value_ceiling=None, development_min_value=10_000_000)
    assert _development_assets(plan, analysis.settings) == []
    # The positional nominations still happen; only the fifth slot goes empty.
    for team in analysis.snapshot.valuations:
        assert len(plan.by_team[team.roster_id].exposed) == 4


def test_no_development_floor_leaves_the_slot_as_it_was(analysis):
    settings = analysis.settings
    baseline = _development_assets(
        _per_position(analysis, value_ceiling=None), settings
    )
    explicit = _development_assets(
        _per_position(analysis, value_ceiling=None, development_min_value=None),
        settings,
    )
    assert [a.asset_id for a in baseline] == [a.asset_id for a in explicit]


def test_the_development_slot_can_be_restricted_to_other_seasons(analysis):
    plan = _per_position(analysis, value_ceiling=None, development_pick_seasons=(2028,))
    picks = [a for e in plan.by_team.values() for a in e.exposed if a.pick_id]
    assert picks, "expected picks to fill the development slot"
    assert all(a.pick_id.season == 2028 for a in picks)
