"""Equal-count nominations: every team nominates the same number of players,
sized so the pool exactly fills the expansion rosters.
"""

from __future__ import annotations

import pytest

from ff_expansion.config import RosterTarget
from ff_expansion.models import Asset, AssetGroup, AssetKind
from ff_expansion.nomination import select_exact_count
from ff_expansion.scenarios import NominateValueStrategy, build_exposure_plan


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


# --------------------------------------------------------------- solver


def test_exact_count_returns_exactly_that_many():
    result = select_exact_count(_assets([5000, 3000, 2000, 1000, 500]), 3)
    assert len(result) == 3
    assert result.feasible


def test_exact_count_takes_the_cheapest_set_with_no_floor():
    result = select_exact_count(_assets([5000, 3000, 2000, 1000, 500]), 2)
    assert sorted(a.value for a in result.assets) == [500, 1000]


def test_exact_count_clears_the_floor_as_cheaply_as_possible():
    pool = _assets([5000, 3000, 2000, 1000, 500])
    result = select_exact_count(pool, 2, target=3400, resolution=25)
    assert len(result) == 2
    assert result.value >= 3400
    # 2000 + 1000 is short; 2000 + 3000 overshoots more than 3000 + 500.
    assert sorted(a.value for a in result.assets) == [500, 3000]


def test_exact_count_honours_cardinality_even_when_fewer_would_do():
    """A single player clears the floor, but the rule says nominate three."""
    pool = _assets([9000, 800, 700, 600, 500])
    result = select_exact_count(pool, 3, target=1500, resolution=25)
    assert len(result) == 3
    assert result.value >= 1500
    assert 9000 not in [a.value for a in result.assets]


def test_exact_count_flags_an_unreachable_floor():
    pool = _assets([100, 90, 80, 70])
    result = select_exact_count(pool, 2, target=5000)
    assert not result.feasible
    assert len(result) == 2
    assert sorted(a.value for a in result.assets) == [90, 100]  # best effort


def test_exact_count_with_a_short_pool_returns_what_there_is():
    result = select_exact_count(_assets([100, 90]), 5)
    assert len(result) == 2
    assert not result.feasible


def test_exact_count_never_lands_short_through_rounding():
    pool = _assets([1013.0, 987.5, 640.3, 512.9, 333.3, 271.6])
    for target in (900, 1500.5, 2100, 2600.25):
        result = select_exact_count(pool, 3, target=target, resolution=25)
        assert result.feasible
        assert result.value >= target


def test_exact_count_matches_brute_force_on_random_pools():
    """Cross-check the solver against exhaustive enumeration."""
    import itertools
    import random

    rng = random.Random(11)
    for _ in range(40):
        values = [round(rng.uniform(100, 6000), 1) for _ in range(10)]
        pool = _assets(values)
        count = rng.randint(2, 4)
        target = rng.uniform(0, sum(sorted(values, reverse=True)[:count]))

        best = min(
            (
                combo
                for combo in itertools.combinations(pool, count)
                if sum(a.value for a in combo) >= target
            ),
            key=lambda combo: sum(a.value for a in combo),
            default=None,
        )
        result = select_exact_count(pool, count, target=target, resolution=25)

        assert len(result) == count
        assert result.feasible is (best is not None)
        if best is not None:
            optimum = sum(a.value for a in best)
            assert result.value >= target
            # Discretization can cost at most one bucket per player.
            assert result.value <= optimum + count * 25


# ------------------------------------------------------- count derivation


@pytest.mark.parametrize(
    ("new_teams", "n_existing", "size", "expected"),
    [
        (2, 6, 9, 3),  # the league in question: 6 x 3 = 18 = 2 lineups
        (2, 6, 15, 5),
        (2, 6, 19, 7),  # 38 / 6 rounds up
        (1, 6, 9, 2),  # 9 / 6 rounds up
    ],
)
def test_nominations_per_team(analysis, new_teams, n_existing, size, expected):
    from dataclasses import replace

    ctx = replace(
        analysis.context,
        config=replace(analysis.config, new_teams=new_teams),
        n_existing_teams=n_existing,
    )
    assert ctx.nominations_per_team(RosterTarget.of(size)) == expected


def test_pool_is_big_enough_to_fill_every_expansion_roster(analysis):
    target = RosterTarget.starters()
    strategy = NominateValueStrategy(count_for=target)
    plan = build_exposure_plan(strategy, analysis.snapshot.valuations, analysis.context)

    per_team = analysis.context.nominations_per_team(target)
    needed = analysis.config.new_teams * analysis.context.expansion_roster_size(target)

    assert all(len(e.exposed) == per_team for e in plan.by_team.values())
    assert len(plan.pool()) >= needed


def test_every_team_nominates_the_same_number(analysis):
    plan = build_exposure_plan(
        NominateValueStrategy(count_for=RosterTarget.of(10)),
        analysis.snapshot.valuations,
        analysis.context,
    )
    counts = {len(e.exposed) for e in plan.by_team.values()}
    assert len(counts) == 1


def test_bigger_roster_targets_ask_for_more_players(analysis):
    def pool_size(target: RosterTarget) -> int:
        plan = build_exposure_plan(
            NominateValueStrategy(count_for=target),
            analysis.snapshot.valuations,
            analysis.context,
        )
        return len(plan.pool())

    assert pool_size(RosterTarget.starters()) < pool_size(RosterTarget.full())


def test_explicit_count_overrides_derivation(analysis):
    plan = build_exposure_plan(
        NominateValueStrategy(count=4),
        analysis.snapshot.valuations,
        analysis.context,
    )
    assert all(len(e.exposed) == 4 for e in plan.by_team.values())


# ----------------------------------------------------------- value floor


def test_baseline_is_prorated_to_the_roster_size(analysis):
    baselines = analysis.baselines
    settings = analysis.settings
    kwargs = {
        "starter_count": settings.starter_count,
        "bench_slots": settings.bench_slots,
    }
    starters_only = baselines.for_roster_size(settings.starter_count, **kwargs)
    full = baselines.for_roster_size(settings.normalized_roster_size, **kwargs)

    assert starters_only == pytest.approx(baselines.starter_baseline)
    assert full == pytest.approx(baselines.total_baseline)
    assert starters_only < full


def test_partial_roster_gets_a_partial_bench_baseline(analysis):
    settings = analysis.settings
    half_bench = settings.starter_count + settings.bench_slots // 2
    value = analysis.baselines.for_roster_size(
        half_bench,
        starter_count=settings.starter_count,
        bench_slots=settings.bench_slots,
    )
    assert (
        analysis.baselines.starter_baseline < value < analysis.baselines.total_baseline
    )


def test_nominated_sets_clear_the_prorated_floor_when_they_can(analysis):
    target = RosterTarget.starters()
    plan = build_exposure_plan(
        NominateValueStrategy(count_for=target),
        analysis.snapshot.valuations,
        analysis.context,
    )
    floor = analysis.context.baseline_for(target)
    for exposure in plan.by_team.values():
        if exposure.shortfall == 0:
            assert exposure.exposed_value >= floor
