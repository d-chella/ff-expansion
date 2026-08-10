"""Baselines and the exposure strategies built on top of them."""

from __future__ import annotations

import pytest

from ff_expansion.baselines import compute_baselines
from ff_expansion.config import DiscountFactor
from ff_expansion.scenarios import (
    NominateCountStrategy,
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
    plan = build_exposure_plan(
        NominateCountStrategy(count=3), analysis.snapshot.valuations, analysis.context
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        assert len(exposure.exposed) == 3
        real = [a for a in team.normalized_players if not a.is_replacement]
        cheapest = sorted(a.value for a in real)[:3]
        assert sorted(a.value for a in exposure.exposed) == pytest.approx(cheapest)


def test_nominate_value_clears_the_baseline_target(analysis):
    strategy = NominateValueStrategy(target_mode="share")
    plan = build_exposure_plan(strategy, analysis.snapshot.valuations, analysis.context)
    target = analysis.context.scaled(analysis.baselines.total_baseline, "share")
    assert target > 0
    for exposure in plan.by_team.values():
        assert exposure.exposed_value >= target
        assert exposure.shortfall == 0.0


def test_nominate_value_full_mode_asks_for_more_than_share_mode(analysis):
    share = build_exposure_plan(
        NominateValueStrategy(target_mode="share"),
        analysis.snapshot.valuations,
        analysis.context,
    )
    full = build_exposure_plan(
        NominateValueStrategy(target_mode="full"),
        analysis.snapshot.valuations,
        analysis.context,
    )
    assert full.pool_value > share.pool_value


def test_two_pool_nomination_clears_both_baselines(analysis):
    plan = build_exposure_plan(
        TwoPoolNominateStrategy(target_mode="share"),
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
