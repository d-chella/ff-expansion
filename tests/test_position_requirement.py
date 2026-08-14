"""The Superflex QB-exposure rule: every nomination solver keeps at least one
required position in the selection when the pool has one, and does so
optimally rather than by naively forcing in the cheapest candidate.
"""

from __future__ import annotations

import pytest

from ff_expansion.config import RosterTarget
from ff_expansion.models import Asset, AssetGroup, AssetKind
from ff_expansion.nomination import (
    select_count,
    select_exact_count,
    select_to_target,
    select_two_pools,
)
from ff_expansion.scenarios import (
    NominateCountStrategy,
    NominateValueStrategy,
    TwoPoolNominateStrategy,
    build_exposure_plan,
)


def _asset(asset_id: str, value: float, position: str = "WR") -> Asset:
    return Asset(
        asset_id=asset_id,
        name=asset_id,
        kind=AssetKind.PLAYER,
        group=AssetGroup.ACTIVE,
        position=position,
        value=value,
    )


# --------------------------------------------------------- select_exact_count


def test_exact_count_honours_the_requirement_when_a_qb_is_available():
    pool = [
        _asset("qb1", 300, "QB"),
        _asset("qb2", 650, "QB"),
        _asset("wr1", 350, "WR"),
        _asset("wr2", 750, "WR"),
    ]
    result = select_exact_count(
        pool, 2, target=100, resolution=25, require_positions=("QB",)
    )
    assert len(result) == 2
    assert result.feasible
    assert any(a.position == "QB" for a in result)


def test_exact_count_drops_the_requirement_when_no_qb_exists():
    pool = [_asset("wr1", 350), _asset("wr2", 750), _asset("rb1", 400)]
    result = select_exact_count(
        pool, 2, target=100, resolution=25, require_positions=("QB",)
    )
    assert len(result) == 2
    assert result.feasible
    assert not any(a.position == "QB" for a in result)


def test_exact_count_contract_holds_with_the_requirement_on():
    pool = [
        _asset("qb1", 300, "QB"),
        _asset("qb2", 650, "QB"),
        _asset("wr1", 350, "WR"),
        _asset("wr2", 750, "WR"),
        _asset("rb1", 900, "RB"),
    ]
    result = select_exact_count(
        pool, 3, target=1200, resolution=25, require_positions=("QB",)
    )
    assert len(result) == 3
    assert result.value >= 1200
    assert any(a.position == "QB" for a in result)


def test_exact_count_picks_a_pricier_qb_when_it_is_cheaper_overall():
    """Forcing the cheapest QB is not always optimal.

    With target=1000 and count=2: forcing the 300-value QB leaves only the
    750-value receiver able to clear the remaining 700, for a 1050 total.
    Forcing the 650-value QB instead leaves the 350-value receiver exactly
    clearing the remaining 350, for a 1000 total — cheaper overall despite
    starting from a pricier QB. A solver that always forces the cheapest QB
    would miss this and return the 1050 answer.
    """
    pool = [
        _asset("qb_cheap", 300, "QB"),
        _asset("qb_mid", 650, "QB"),
        _asset("wr_small", 350, "WR"),
        _asset("wr_big", 750, "WR"),
    ]
    result = select_exact_count(
        pool, 2, target=1000, resolution=25, require_positions=("QB",)
    )
    assert result.feasible
    assert {a.asset_id for a in result} == {"qb_mid", "wr_small"}
    assert result.value == pytest.approx(1000)


def test_exact_count_reports_shortfall_when_the_requirement_blocks_the_floor():
    """A team with only a weak QB should still expose it, floor be damned."""
    pool = [_asset("qb1", 100, "QB"), _asset("wr1", 200, "WR")]
    result = select_exact_count(
        pool, 1, target=5000, resolution=25, require_positions=("QB",)
    )
    assert len(result) == 1
    assert result.assets[0].position == "QB"
    assert not result.feasible
    assert result.shortfall > 0


def test_exact_count_zero_count_drops_the_requirement():
    pool = [_asset("qb1", 300, "QB")]
    result = select_exact_count(
        pool, 0, target=0, resolution=25, require_positions=("QB",)
    )
    assert len(result) == 0
    assert result.feasible


# ---------------------------------------------------------- select_to_target


def test_to_target_honours_the_requirement_when_a_qb_is_available():
    pool = [
        _asset("qb1", 300, "QB"),
        _asset("wr1", 350, "WR"),
        _asset("wr2", 750, "WR"),
    ]
    result = select_to_target(pool, 400, resolution=25, require_positions=("QB",))
    assert result.feasible
    assert any(a.position == "QB" for a in result)


def test_to_target_drops_the_requirement_when_no_qb_exists():
    pool = [_asset("wr1", 350), _asset("wr2", 750)]
    result = select_to_target(pool, 400, resolution=25, require_positions=("QB",))
    assert result.feasible
    assert not any(a.position == "QB" for a in result)


def test_to_target_picks_a_pricier_qb_when_it_is_cheaper_overall():
    """Same shape as the exact-count case, but with an open-ended count."""
    pool = [
        _asset("qb_cheap", 300, "QB"),
        _asset("qb_mid", 650, "QB"),
        _asset("wr_small", 350, "WR"),
        _asset("wr_big", 750, "WR"),
    ]
    result = select_to_target(pool, 1000, resolution=25, require_positions=("QB",))
    assert result.feasible
    assert {a.asset_id for a in result} == {"qb_mid", "wr_small"}
    assert result.value == pytest.approx(1000)


# -------------------------------------------------------------- select_count


def test_select_count_forces_in_the_cheapest_qb():
    pool = [
        _asset("qb_cheap", 900, "QB"),
        _asset("qb_mid", 1200, "QB"),
        _asset("wr1", 100, "WR"),
        _asset("wr2", 200, "WR"),
        _asset("wr3", 300, "WR"),
    ]
    result = select_count(pool, 3, require_positions=("QB",))
    assert len(result) == 3
    assert {a.asset_id for a in result} == {"qb_cheap", "wr1", "wr2"}


def test_select_count_drops_the_requirement_when_no_qb_exists():
    pool = [_asset("wr1", 100), _asset("wr2", 200), _asset("wr3", 300)]
    result = select_count(pool, 2, require_positions=("QB",))
    assert len(result) == 2
    assert not any(a.position == "QB" for a in result)


def test_select_count_zero_count_drops_the_requirement():
    pool = [_asset("qb1", 300, "QB")]
    result = select_count(pool, 0, require_positions=("QB",))
    assert len(result) == 0


# ---------------------------------------------------------- select_two_pools


def test_two_pools_asks_the_starter_set_first():
    starters = [_asset("qb1", 400, "QB"), _asset("rb1", 900, "RB")]
    bench = [_asset("qb2", 300, "QB"), _asset("wr1", 50, "WR")]
    result = select_two_pools(
        starters,
        bench,
        starter_target=100,
        bench_target=50,
        resolution=25,
        require_positions=("QB",),
    )
    assert any(a.position == "QB" for a in result.starters)
    # The bench's own cheapest pick (wr1) already clears its target, so the
    # (unforced) bench set has no reason to reach for the pricier bench QB.
    assert not any(a.position == "QB" for a in result.bench)


def test_two_pools_falls_back_to_the_bench_when_starters_have_no_qb():
    starters = [_asset("rb1", 900, "RB"), _asset("wr1", 200, "WR")]
    bench = [_asset("qb1", 100, "QB"), _asset("wr2", 150, "WR")]
    result = select_two_pools(
        starters,
        bench,
        starter_target=100,
        bench_target=100,
        resolution=25,
        require_positions=("QB",),
    )
    assert not any(a.position == "QB" for a in result.starters)
    assert any(a.position == "QB" for a in result.bench)


def test_two_pools_drops_the_requirement_when_no_qb_exists_anywhere():
    starters = [_asset("rb1", 900, "RB")]
    bench = [_asset("wr1", 150, "WR")]
    result = select_two_pools(
        starters,
        bench,
        starter_target=100,
        bench_target=100,
        resolution=25,
        require_positions=("QB",),
    )
    assert result.feasible
    assert not any(a.position == "QB" for a in result.assets)


# ------------------------------------------------------------- strategy-level


def test_nominate_count_strategy_exposes_a_qb_by_default(analysis):
    plan = build_exposure_plan(
        NominateCountStrategy(count=3, value_ceiling=None),
        analysis.snapshot.valuations,
        analysis.context,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        real = [a for a in team.normalized_players if not a.is_replacement]
        if any(a.position == "QB" for a in real):
            assert any(a.position == "QB" for a in exposure.exposed)


def test_nominate_value_strategy_exposes_a_qb_by_default(analysis):
    target = RosterTarget.of(10)
    plan = build_exposure_plan(
        NominateValueStrategy(count_for=target, include_taxi=False, value_ceiling=None),
        analysis.snapshot.valuations,
        analysis.context,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        real = [a for a in team.normalized_players if not a.is_replacement]
        if any(a.position == "QB" for a in real):
            assert any(a.position == "QB" for a in exposure.exposed)


def test_two_pool_strategy_exposes_a_qb_by_default(analysis):
    target = RosterTarget.full()
    plan = build_exposure_plan(
        TwoPoolNominateStrategy(
            count_for=target, include_taxi_in_bench=False, value_ceiling=None
        ),
        analysis.snapshot.valuations,
        analysis.context,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        real = [*team.starters, *team.bench]
        real = [a for a in real if not a.is_replacement]
        if any(a.position == "QB" for a in real):
            assert any(a.position == "QB" for a in exposure.exposed)
