"""Subset-selection used to build nominations that hit a donation value."""

from __future__ import annotations

import pytest

from ff_expansion.models import Asset, AssetGroup, AssetKind
from ff_expansion.nomination import select_count, select_to_target, select_two_pools


def _assets(values: list[float]) -> list[Asset]:
    return [
        Asset(
            asset_id=f"a{i}",
            name=f"A{i}",
            kind=AssetKind.PLAYER,
            group=AssetGroup.ACTIVE,
            position="WR",
            value=v,
        )
        for i, v in enumerate(values)
    ]


def test_selection_clears_target_with_minimal_overshoot():
    pool = _assets([5000, 3000, 2000, 1000, 500])
    result = select_to_target(pool, 2500, resolution=25)
    assert result.feasible
    # 2000 + 500 hits the target exactly; nothing cheaper clears it.
    assert result.value == pytest.approx(2500)
    assert sorted(a.value for a in result.assets) == [500, 2000]


def test_selection_never_lands_short_of_the_target_through_rounding():
    """Values are floored and the target ceilinged, so 'feasible' really is."""
    pool = _assets([1013.0, 987.5, 640.3, 512.9, 333.3])
    for target in (500, 1499.9, 2000.5, 2650):
        result = select_to_target(pool, target, resolution=25)
        assert result.feasible
        assert result.value >= target
        assert result.shortfall == 0.0


def test_selection_combines_players_when_no_single_asset_fits():
    pool = _assets([1000, 900, 800, 700])
    result = select_to_target(pool, 2500, resolution=25)
    assert result.value >= 2500
    assert result.overshoot < 300
    assert len(result) >= 3


def test_zero_target_selects_nothing():
    result = select_to_target(_assets([100, 200]), 0)
    assert len(result) == 0
    assert result.feasible


def test_infeasible_target_returns_whole_pool_and_shortfall():
    pool = _assets([100, 200])
    result = select_to_target(pool, 5000)
    assert not result.feasible
    assert len(result) == 2
    assert result.shortfall == pytest.approx(4700)


def test_max_count_is_respected():
    pool = _assets([1000, 900, 800, 700, 600])
    result = select_to_target(pool, 1800, resolution=25, max_count=2)
    assert len(result) <= 2
    assert result.value >= 1800


def test_max_count_that_cannot_reach_target_is_flagged():
    pool = _assets([100, 90, 80])
    result = select_to_target(pool, 250, resolution=25, max_count=2)
    assert not result.feasible
    assert len(result) == 2


def test_select_count_takes_the_cheapest_players():
    pool = _assets([5000, 3000, 2000, 1000])
    result = select_count(pool, 2)
    assert sorted(a.value for a in result.assets) == [1000, 2000]

    best = select_count(pool, 2, cheapest=False)
    assert sorted(a.value for a in best.assets) == [3000, 5000]


def test_two_pool_selection_is_disjoint():
    starters = _assets([6000, 5000, 4000])
    bench = _assets([2000, 1500, 1000])
    result = select_two_pools(
        starters, bench, starter_target=5000, bench_target=2000, resolution=25
    )
    starter_ids = {a.asset_id for a in result.starters.assets}
    bench_ids = {a.asset_id for a in result.bench.assets}
    assert not starter_ids & bench_ids
    assert result.starters.value >= 5000
    assert result.bench.value >= 2000
    assert result.feasible


def test_two_pool_removes_starter_picks_from_shared_bench_pool():
    shared = _assets([3000, 2000])
    result = select_two_pools(
        shared, shared, starter_target=2500, bench_target=1500, resolution=25
    )
    assert {a.asset_id for a in result.starters.assets} == {"a0"}
    assert {a.asset_id for a in result.bench.assets} == {"a1"}
