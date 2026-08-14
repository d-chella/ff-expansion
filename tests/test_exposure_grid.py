"""The exposure-rule x roster-target grid.

Exposure rules and roster targets are independent choices, so these check that
each rule behaves as specified and that the grid runner crosses them correctly.
"""

from __future__ import annotations

import pytest

from ff_expansion.config import RosterTarget
from ff_expansion.pipeline import run_scenario_grid
from ff_expansion.reporting import grid_frame, grid_matrix
from ff_expansion.scenarios import (
    STANDARD_EXPOSURES,
    ExposureScenario,
    NominateCountStrategy,
    NominateValueStrategy,
    ProtectStrategy,
    TwoPoolNominateStrategy,
    build_exposure_plan,
)


@pytest.fixture
def targets():
    return {
        "starters": RosterTarget.starters(),
        "partial": RosterTarget.of(10),
        "full": RosterTarget.full(),
    }


# ------------------------------------------------------------ context maths


def test_bench_slots_to_fill_tracks_the_target(analysis):
    ctx = analysis.context
    assert ctx.bench_slots_to_fill(RosterTarget.starters()) == 0
    assert ctx.bench_slots_to_fill(RosterTarget.full()) == analysis.settings.bench_slots


def test_starter_and_bench_nominations_split_the_total(analysis):
    ctx = analysis.context
    target = RosterTarget.full()
    starters = ctx.starter_nominations_per_team()
    bench = ctx.bench_nominations_per_team(target)
    # Both are rounded up independently, so the split covers the combined ask.
    assert starters + bench >= ctx.nominations_per_team(target)
    assert starters > 0 and bench > 0


def test_starters_only_target_asks_for_no_bench_players(analysis):
    assert analysis.context.bench_nominations_per_team(RosterTarget.starters()) == 0


def test_per_team_mode_divides_by_the_current_teams(analysis):
    ctx = analysis.context
    baseline = analysis.baselines.total_baseline
    assert ctx.per_team(baseline) == pytest.approx(baseline / ctx.n_existing_teams)
    # "share" instead multiplies by the number of new teams.
    assert ctx.scaled(baseline, "share") == pytest.approx(
        baseline * ctx.new_teams / ctx.n_existing_teams
    )


def test_unknown_target_mode_is_rejected(analysis):
    with pytest.raises(ValueError, match="target_mode"):
        analysis.context.scaled(1000.0, "nonsense")


# ------------------------------------------------------- rule 1/2: protect


def test_protect_exposes_everything_outside_the_lineup(analysis):
    plan = build_exposure_plan(
        ProtectStrategy(protect_starters=True),
        analysis.snapshot.valuations,
        analysis.context,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        assert {a.asset_id for a in exposure.protected} == {
            a.asset_id for a in team.starters
        }


def test_cap_limits_losses_and_evens_them_out(analysis, targets):
    """The uncapped rule can leave some teams untouched; the cap cannot."""
    exposures = {e.name: e for e in STANDARD_EXPOSURES()}
    grid = run_scenario_grid(
        analysis,
        [exposures["1. protect, no cap"], exposures["2. protect, capped"]],
        {"starters": targets["starters"]},
    )
    df = grid_frame(grid).set_index("exposure")

    uncapped = df.loc["1. protect, no cap"]
    capped = df.loc["2. protect, capped"]
    assert capped["max_value_lost"] <= uncapped["max_value_lost"]
    assert capped["loss_range"] < uncapped["loss_range"]


def test_equal_share_cap_resolves_to_the_nomination_count(analysis):
    scenario = ExposureScenario(
        name="capped",
        strategy=lambda _: ProtectStrategy(),
        max_losses_per_team="equal-share",
    )
    target = RosterTarget.starters()
    assert scenario.cap(
        target, analysis.context
    ) == analysis.context.nominations_per_team(target)


@pytest.mark.parametrize(("cap", "expected"), [(None, None), (2, 2)])
def test_explicit_caps_pass_through(analysis, cap, expected):
    scenario = ExposureScenario(
        name="x", strategy=lambda _: ProtectStrategy(), max_losses_per_team=cap
    )
    assert scenario.cap(RosterTarget.full(), analysis.context) == expected


def test_capped_run_never_exceeds_the_cap(analysis):
    exposures = {e.name: e for e in STANDARD_EXPOSURES()}
    target = RosterTarget.starters()
    grid = run_scenario_grid(
        analysis, [exposures["2. protect, capped"]], {"starters": target}
    )
    outcome = grid["2. protect, capped", "starters"]
    cap = analysis.context.nominations_per_team(target)
    counts = [len(v) for v in outcome.draft.losses_by_team().values()]
    assert counts and max(counts) <= cap


# --------------------------------------------------- rule 3: no value floor


def test_nominate_without_a_floor_takes_the_cheapest_players(analysis):
    """With the QB requirement off, this rule is pure cheapest-``count``."""
    target = RosterTarget.of(10)
    plan = build_exposure_plan(
        NominateCountStrategy(count_for=target, require_positions=()),
        analysis.snapshot.valuations,
        analysis.context,
    )
    count = analysis.context.nominations_per_team(target)
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        assert len(exposure.exposed) == count
        real = [a for a in team.normalized_players if not a.is_replacement]
        cheapest = sorted(a.value for a in real)[:count]
        assert sorted(a.value for a in exposure.exposed) == pytest.approx(cheapest)


def test_nominate_without_a_floor_still_exposes_a_qb_by_default(analysis):
    """The Superflex QB rule is on by default, even with no value floor."""
    target = RosterTarget.of(10)
    plan = build_exposure_plan(
        NominateCountStrategy(count_for=target, value_ceiling=None),
        analysis.snapshot.valuations,
        analysis.context,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        real = [a for a in team.normalized_players if not a.is_replacement]
        if any(a.position == "QB" for a in real):
            assert any(a.position == "QB" for a in exposure.exposed)


def _no_floor_plan(analysis, target):
    return build_exposure_plan(
        NominateCountStrategy(count_for=target, include_taxi=False, value_ceiling=None),
        analysis.snapshot.valuations,
        analysis.context,
    )


def test_a_binding_floor_raises_the_pool_value(analysis):
    """Same count, same pool — the floor is the only difference."""
    target = RosterTarget.of(10)
    no_floor = _no_floor_plan(analysis, target)
    # Put the floor above what the cheapest sets are worth so it actually bites.
    floor = max(e.exposed_value for e in no_floor.by_team.values()) * 1.2

    floored = build_exposure_plan(
        NominateValueStrategy(
            count_for=target, target=floor, include_taxi=False, value_ceiling=None
        ),
        analysis.snapshot.valuations,
        analysis.context,
    )
    assert floored.pool_value > no_floor.pool_value
    assert len(floored.pool()) == len(no_floor.pool())
    assert all(e.exposed_value >= floor for e in floored.by_team.values())


def test_a_slack_floor_leaves_the_cheapest_choice_alone(analysis):
    """A floor the cheapest players already clear should change nothing."""
    target = RosterTarget.of(10)
    no_floor = _no_floor_plan(analysis, target)
    floored = build_exposure_plan(
        NominateValueStrategy(
            count_for=target, target=1.0, include_taxi=False, value_ceiling=None
        ),
        analysis.snapshot.valuations,
        analysis.context,
    )
    assert floored.pool_value == pytest.approx(no_floor.pool_value)


def test_each_rule_draws_from_the_pool_it_is_allowed(analysis):
    """The protect rules reach the active roster; nominations also reach taxi.

    Not the same pool any more, deliberately — a manager can nominate a cheap
    prospect off the taxi squad, which is how the rule would work in practice.
    Rules 4 and 5 additionally reach future picks, for their development slot.
    """
    target = RosterTarget.of(10)
    active = {
        team.roster_id: {
            a.asset_id for a in team.normalized_players if not a.is_replacement
        }
        for team in analysis.snapshot.valuations
    }
    with_taxi = {
        team.roster_id: active[team.roster_id] | {a.asset_id for a in team.taxi}
        for team in analysis.snapshot.valuations
    }
    with_picks = {
        team.roster_id: with_taxi[team.roster_id] | {a.asset_id for a in team.picks}
        for team in analysis.snapshot.valuations
    }
    allowed = {
        "1. protect, no cap": active,
        "2. protect, capped": active,
        "3. nominate, no floor": with_taxi,
        "4. nominate to starter baseline": with_picks,
        "5. nominate one per position": with_picks,
    }
    for exposure in STANDARD_EXPOSURES():
        plan = build_exposure_plan(
            exposure.build(target), analysis.snapshot.valuations, analysis.context
        )
        for roster_id, team_exposure in plan.by_team.items():
            offered = {a.asset_id for a in team_exposure.exposed}
            assert offered <= allowed[exposure.name][roster_id], (
                f"{exposure.name} exposed an asset it should not have reached"
            )


def test_nomination_rules_can_reach_the_taxi_squad(analysis):
    """Not merely allowed to — the cheapest nominations often live there."""
    target = RosterTarget.of(10)
    taxi_ids = {a.asset_id for team in analysis.snapshot.valuations for a in team.taxi}
    assert taxi_ids, "fixture should carry taxi players"

    reached = set()
    for exposure in STANDARD_EXPOSURES():
        if not exposure.name.startswith(("3.", "4.", "5.")):
            continue
        plan = build_exposure_plan(
            exposure.build(target), analysis.snapshot.valuations, analysis.context
        )
        reached |= {a.asset_id for a in plan.pool()} & taxi_ids
    assert reached, "no nomination rule reached the taxi squad"


# --------------------------------------------------------- scaled floors


def test_bench_floor_tracks_the_bench_slots_being_filled(analysis):
    ctx = analysis.context
    assert ctx.bench_floor(RosterTarget.starters()) == 0.0
    assert ctx.bench_fill_fraction(RosterTarget.full()) == 1.0
    assert ctx.bench_floor(RosterTarget.full()) == pytest.approx(
        ctx.scaled(analysis.baselines.bench_baseline, "share")
    )

    partial = RosterTarget.of(
        analysis.settings.starter_count + analysis.settings.bench_slots // 2
    )
    assert 0 < ctx.bench_floor(partial) < ctx.bench_floor(RosterTarget.full())


def test_starter_floor_is_constant_across_targets(analysis):
    """The starting lineup is always filled whole, so its floor never moves."""
    ctx = analysis.context
    assert ctx.starter_floor() > 0
    for target in (RosterTarget.starters(), RosterTarget.of(10), RosterTarget.full()):
        assert ctx.combined_floor(target) >= ctx.starter_floor()


def test_combined_floor_grows_with_the_roster_target(analysis):
    ctx = analysis.context
    floors = [
        ctx.combined_floor(t)
        for t in (RosterTarget.starters(), RosterTarget.of(10), RosterTarget.full())
    ]
    assert floors == sorted(floors)
    assert floors[0] < floors[-1]


def test_combined_floor_equals_the_expansion_budget_per_team(analysis):
    ctx = analysis.context
    for target in (RosterTarget.starters(), RosterTarget.of(10), RosterTarget.full()):
        assert ctx.combined_floor(target) == pytest.approx(
            ctx.expansion_budget(target) / ctx.n_existing_teams
        )


def test_the_floor_is_sized_to_equip_every_new_team(analysis):
    """Dividing one baseline across the league cannot equip several new rosters.

    A floor built that way ends up smaller than the cheapest set it is meant to
    constrain, and the rule silently degrades into "nominate anything". The
    floor therefore carries a ``new_teams`` factor.
    """
    ctx = analysis.context
    for target in (RosterTarget.starters(), RosterTarget.of(10), RosterTarget.full()):
        naive = ctx.per_team(
            analysis.baselines.starter_baseline
            + analysis.baselines.bench_baseline * ctx.bench_fill_fraction(target)
        )
        assert ctx.combined_floor(target) == pytest.approx(naive * ctx.new_teams)
        assert ctx.combined_floor(target) > naive


def test_a_bound_floor_makes_rules_3_and_4_differ(analysis, targets):
    """They collapse onto each other the moment the floor stops binding.

    The nomination ceiling is lifted here: every player in the fixture league
    is worth more than the real-league default, so leaving it on would clamp
    both rules to the same handful of assets and hide what is being tested.
    """
    exposures = {e.name: e for e in STANDARD_EXPOSURES(value_ceiling=None)}
    grid = run_scenario_grid(
        analysis,
        [
            exposures["3. nominate, no floor"],
            exposures["4. nominate to starter baseline"],
        ],
        targets,
    )
    df = grid_frame(grid).set_index(["exposure", "roster_target"])
    for target in targets:
        no_floor = df.loc[("3. nominate, no floor", target), "pool_value"]
        floored = df.loc[("4. nominate to starter baseline", target), "pool_value"]
        assert floored > no_floor, f"rule 4 collapsed onto rule 3 at {target}"


# ----------------------------------------------- rule 4: starter baseline


def test_combined_baseline_floor_is_the_baseline_over_the_teams(analysis):
    target = RosterTarget.of(10)
    ctx = analysis.context
    plan = build_exposure_plan(
        NominateValueStrategy(count_for=target, target_mode="per_team"),
        analysis.snapshot.valuations,
        ctx,
    )
    floor = analysis.baselines.total_baseline / ctx.n_existing_teams
    count = ctx.nominations_per_team(target)
    for exposure in plan.by_team.values():
        assert len(exposure.exposed) == count
        if exposure.shortfall == 0:
            assert exposure.exposed_value >= floor


def test_combined_baseline_makes_contributions_nearly_equal(analysis):
    """A value floor with a fixed count is the fairest rule of the five."""
    target = RosterTarget.of(10)
    floored = build_exposure_plan(
        NominateValueStrategy(
            count_for=target, target_mode="per_team", value_ceiling=None
        ),
        analysis.snapshot.valuations,
        analysis.context,
    )
    protect = build_exposure_plan(
        ProtectStrategy(protect_starters=True),
        analysis.snapshot.valuations,
        analysis.context,
    )

    def spread(plan) -> float:
        vals = [e.exposed_value for e in plan.by_team.values()]
        return max(vals) - min(vals)

    assert spread(floored) < spread(protect)


# ------------------------------------------- the two-pool strategy itself
#
# No longer one of the STANDARD_EXPOSURES — at a starters-only target it and
# rule 4 ask for the same thing — but the strategy stays available for anyone
# running a bench-filling target by hand, so it stays tested.


def test_two_pool_counts_come_from_the_roster_target(analysis):
    ctx = analysis.context
    target = RosterTarget.full()
    plan = build_exposure_plan(
        TwoPoolNominateStrategy(count_for=target, target_mode="per_team"),
        analysis.snapshot.valuations,
        ctx,
    )
    expected = ctx.starter_nominations_per_team() + ctx.bench_nominations_per_team(
        target
    )
    for exposure in plan.by_team.values():
        assert len(exposure.exposed) == expected


def test_two_pool_draws_from_starters_and_bench_separately(analysis):
    ctx = analysis.context
    target = RosterTarget.full()
    plan = build_exposure_plan(
        TwoPoolNominateStrategy(count_for=target, target_mode="per_team"),
        analysis.snapshot.valuations,
        ctx,
    )
    n_starters = ctx.starter_nominations_per_team()
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        starter_ids = {a.asset_id for a in team.starters}
        from_lineup = [a for a in exposure.exposed if a.asset_id in starter_ids]
        assert len(from_lineup) == n_starters
        starter_floor = analysis.baselines.starter_baseline / ctx.n_existing_teams
        assert sum(a.value for a in from_lineup) >= starter_floor


def test_two_pool_with_a_starters_only_target_skips_the_bench_set(analysis):
    ctx = analysis.context
    target = RosterTarget.starters()
    plan = build_exposure_plan(
        TwoPoolNominateStrategy(count_for=target, target_mode="per_team"),
        analysis.snapshot.valuations,
        ctx,
    )
    for team in analysis.snapshot.valuations:
        exposure = plan.by_team[team.roster_id]
        assert len(exposure.exposed) == ctx.starter_nominations_per_team()
        starter_ids = {a.asset_id for a in team.starters}
        assert all(a.asset_id in starter_ids for a in exposure.exposed)


def test_a_starter_floor_produces_the_strongest_expansion_starters(analysis, targets):
    """Forcing real starters out is what makes the new teams competitive.

    Ceiling lifted: the fixture's cheap-player pool is thin enough that both
    rules would otherwise clamp to the same maximal set and tie.
    """
    exposures = {e.name: e for e in STANDARD_EXPOSURES(value_ceiling=None)}
    grid = run_scenario_grid(
        analysis,
        [
            exposures["3. nominate, no floor"],
            exposures["4. nominate to starter baseline"],
        ],
        {"starters": targets["starters"]},
    )
    df = grid_frame(grid).set_index("exposure")
    assert (
        df.loc["4. nominate to starter baseline", "expansion_starter_mean"]
        > df.loc["3. nominate, no floor", "expansion_starter_mean"]
    )


# ------------------------------------------------------------------- grid


def test_standard_exposures_are_the_five_rules():
    exposures = STANDARD_EXPOSURES()
    assert len(exposures) == 5
    assert [e.name[0] for e in exposures] == list("12345")
    assert all(e.description for e in exposures)


def test_grid_runs_every_combination(analysis, targets):
    exposures = STANDARD_EXPOSURES()
    grid = run_scenario_grid(analysis, exposures, targets)

    assert len(grid) == len(exposures) * len(targets)
    assert set(grid) == {(e.name, t) for e in exposures for t in targets}
    for outcome in grid.values():
        assert outcome.draft.selections


def test_grid_frame_carries_both_axes(analysis, targets):
    grid = run_scenario_grid(analysis, STANDARD_EXPOSURES(), targets)
    df = grid_frame(grid)

    assert list(df.columns[:2]) == ["exposure", "roster_target"]
    assert len(df) == len(STANDARD_EXPOSURES()) * len(targets)
    assert set(df["roster_target"]) == set(targets)
    assert (df["nominated_min"] <= df["nominated_max"]).all()
    assert (df["loss_range"] >= 0).all()


def test_grid_matrix_pivots_to_the_two_axes(analysis, targets):
    grid = run_scenario_grid(analysis, STANDARD_EXPOSURES(), targets)
    matrix = grid_matrix(grid, "max_value_lost")
    assert matrix.shape == (len(STANDARD_EXPOSURES()), len(targets))
    assert set(matrix.columns) == set(targets)


def test_bigger_roster_targets_cost_the_league_more(analysis, targets):
    """More players drafted means more value leaving the incumbents."""
    exposures = [e for e in STANDARD_EXPOSURES() if e.name.startswith("3.")]
    grid = run_scenario_grid(analysis, exposures, targets)
    df = grid_frame(grid).set_index("roster_target")
    assert df.loc["starters", "total_value_lost"] < df.loc["full", "total_value_lost"]


def test_grid_plot_renders(analysis, targets):
    import matplotlib

    matplotlib.use("Agg")
    from ff_expansion.plotting import DARK, LIGHT, plot_scenario_grid

    grid = run_scenario_grid(analysis, STANDARD_EXPOSURES(), targets)
    for theme in (LIGHT, DARK):
        axes = plot_scenario_grid(grid, theme=theme)
        assert len(axes) == 3


def test_grid_plot_refuses_to_invent_hues(analysis):
    import matplotlib

    matplotlib.use("Agg")
    from ff_expansion.plotting import LIGHT, plot_scenario_grid

    many = {f"t{i}": RosterTarget.of(9 + i) for i in range(len(LIGHT.series) + 1)}
    grid = run_scenario_grid(analysis, STANDARD_EXPOSURES()[:1], many)
    with pytest.raises(ValueError, match="categorical slots"):
        plot_scenario_grid(grid)
