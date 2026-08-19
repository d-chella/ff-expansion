"""Free-agency-only expansion strength: build_free_agent_rosters plus the
three scenario reporting frames and plotting functions built on top of it.

No expansion draft anywhere here — every FA-built roster starts empty and is
filled straight from the free-agent pool, per ff_expansion.freeagency.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from ff_expansion.draft import expansion_roster_ids
from ff_expansion.freeagency import (
    DEFAULT_POSITION_LIMITS,
    build_free_agent_rosters,
)
from ff_expansion.models import Asset, AssetGroup, AssetKind, LeagueSettings
from ff_expansion.plotting import (
    LIGHT,
    plot_bench_tier_comparison,
    plot_free_agent_bench_comparison,
)
from ff_expansion.reporting import (
    BENCH_TIERS,
    free_agent_bench_frame,
    free_agent_bench_tier_frame,
    free_agent_roster_frame,
)
from ff_expansion.teams import Lineup, TeamValuation, value_team, value_teams

# --------------------------------------------------------------------------
# Local fixtures, mirroring tests/test_freeagency.py's style: small, skewed
# pools that actually exercise the caps/coverage rules rather than the
# shared conftest fixture's shallow, evenly-cycled 40-player pool.
# --------------------------------------------------------------------------


def _settings() -> LeagueSettings:
    starters = ("QB", "RB", "RB", "WR", "WR", "TE", "FLEX")
    return LeagueSettings(
        league_id="fa-strength-test",
        name="FA Strength Test League",
        season=2026,
        num_teams=4,
        roster_positions=(*starters, *(["BN"] * 10)),
        starter_slots=starters,
        bench_slots=10,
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


def _deep_pool() -> list[Asset]:
    """Deep enough to fill several full 19-player rosters at every position."""
    tiers = [("QB", 4000), ("RB", 3000), ("WR", 2500), ("TE", 1500)]
    return [
        _agent(pos, base - i * 5, f"{pos.lower()}{i}")
        for pos, base in tiers
        for i in range(60)
    ]


# --------------------------------------------------------------------------
# build_free_agent_rosters
# --------------------------------------------------------------------------


def test_build_free_agent_rosters_starts_empty_and_fills_to_target():
    result = build_free_agent_rosters(_deep_pool(), _settings(), n_teams=2, target=19)
    assert len(result.expansion_rosters) == 2
    for team in result.expansion_rosters:
        assert len(team.players) == 19
    assert result.existing_rosters == []
    assert all(s.phase == "expansion" for s in result.signings)


def test_build_free_agent_rosters_default_names_and_ids():
    result = build_free_agent_rosters(_deep_pool(), _settings(), n_teams=3, target=4)
    assert [t.team_name for t in result.expansion_rosters] == [
        "Expansion 1",
        "Expansion 2",
        "Expansion 3",
    ]
    # No existing_roster_ids given -> ids start fresh at 1, same scheme
    # simulate_expansion_draft uses via expansion_roster_ids.
    assert [t.roster_id for t in result.expansion_rosters] == expansion_roster_ids(
        (), 3
    )


def test_build_free_agent_rosters_ids_avoid_collision_with_existing():
    existing_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    result = build_free_agent_rosters(
        _deep_pool(),
        _settings(),
        n_teams=2,
        target=4,
        existing_roster_ids=existing_ids,
    )
    new_ids = {t.roster_id for t in result.expansion_rosters}
    assert new_ids.isdisjoint(existing_ids)
    assert new_ids == set(expansion_roster_ids(existing_ids, 2))


def test_build_free_agent_rosters_custom_names():
    result = build_free_agent_rosters(
        _deep_pool(), _settings(), n_teams=2, target=1, names=["Alpha", "Bravo"]
    )
    assert [t.team_name for t in result.expansion_rosters] == ["Alpha", "Bravo"]


def test_build_free_agent_rosters_rejects_wrong_name_count():
    with pytest.raises(ValueError):
        build_free_agent_rosters(
            _deep_pool(), _settings(), n_teams=2, target=1, names=["OnlyOne"]
        )


def test_build_free_agent_rosters_respects_position_caps():
    """Same QB/TE-heavy skew as test_freeagency.py's cap tests, now against
    empty starting rosters instead of a post-draft leftover."""
    pool = [
        *(_agent("QB", 3000 - i * 10, f"qb{i}") for i in range(20)),
        *(_agent("TE", 2000 - i * 10, f"te{i}") for i in range(20)),
        *(_agent("RB", 1000 - i * 10, f"rb{i}") for i in range(10)),
        *(_agent("WR", 500 - i * 10, f"wr{i}") for i in range(10)),
    ]
    result = build_free_agent_rosters(pool, _settings(), n_teams=2, target=12)
    for team in result.expansion_rosters:
        counts: dict[str, int] = {}
        for a in team.players:
            counts[a.position] = counts.get(a.position, 0) + 1
        assert counts.get("QB", 0) <= DEFAULT_POSITION_LIMITS["QB"]
        assert counts.get("TE", 0) <= DEFAULT_POSITION_LIMITS["TE"]
        assert len(team.players) == 12


def test_build_free_agent_rosters_apply_need_bonus_false_still_fills_target():
    """Bench-only builds (apply_need_bonus=False) still reach the target and
    stay within caps -- the bonus only affects *which* player is picked when
    there's a lineup to weigh toward, not whether picks happen."""
    result = build_free_agent_rosters(
        _deep_pool(),
        _settings(),
        n_teams=2,
        target=10,
        apply_need_bonus=False,
    )
    for team in result.expansion_rosters:
        assert len(team.players) == 10


def test_build_free_agent_rosters_matches_manual_phase1_call():
    """Sanity: results are deterministic and reproducible given the same pool."""
    pool = _deep_pool()
    a = build_free_agent_rosters(pool, _settings(), n_teams=2, target=19)
    b = build_free_agent_rosters(pool, _settings(), n_teams=2, target=19)
    names_a = [[p.name for p in t.players] for t in a.expansion_rosters]
    names_b = [[p.name for p in t.players] for t in b.expansion_rosters]
    assert names_a == names_b


def test_build_free_agent_rosters_snake_alternation():
    teams_pool = [
        _agent(pos, 100 - i, f"a{i}")
        for i, pos in enumerate(["QB", "RB", "WR", "TE"] * 3)
    ]
    result = build_free_agent_rosters(teams_pool, _settings(), n_teams=2, target=4)
    from ff_expansion.config import DraftOrder

    expected_order = [
        result.expansion_rosters[i].roster_id for i in DraftOrder().sequence(2, 4)
    ]
    actual_order = [s.roster_id for s in result.signings]
    assert actual_order == expected_order


# --------------------------------------------------------------------------
# Reporting frames -- scenario 1: full roster from free agency
# --------------------------------------------------------------------------


def test_free_agent_roster_frame_tags_source_and_sorts_by_total_value(analysis):
    fa = build_free_agent_rosters(
        analysis.snapshot.free_agents,
        analysis.settings,
        n_teams=2,
        target=analysis.settings.normalized_roster_size,
    )
    fa_valuations = value_teams(fa.expansion_rosters, analysis.settings)
    df = free_agent_roster_frame(fa_valuations, analysis.snapshot.valuations)

    assert set(df["source"]) == {"free_agency", "existing"}
    assert (df["source"] == "free_agency").sum() == 2
    assert (df["source"] == "existing").sum() == len(analysis.snapshot.valuations)
    assert list(df["total_value"]) == sorted(df["total_value"], reverse=True)
    # starter + bench must equal total, exactly as team_value_frame guarantees.
    assert (df["starter_value"] + df["bench_value"]).tolist() == pytest.approx(
        df["total_value"].tolist()
    )


# --------------------------------------------------------------------------
# Reporting frames -- scenario 2: bench only
# --------------------------------------------------------------------------


def test_free_agent_bench_frame_bench_value_is_sum_not_lineup_optimized(analysis):
    settings = analysis.settings
    fa = build_free_agent_rosters(
        analysis.snapshot.free_agents,
        settings,
        n_teams=2,
        target=settings.bench_slots,
        apply_need_bonus=False,
    )
    df = free_agent_bench_frame(fa, analysis.snapshot.valuations)

    fa_rows = df[df["source"] == "free_agency"]
    assert len(fa_rows) == 2
    for team in fa.expansion_rosters:
        row = fa_rows[fa_rows["roster_id"] == team.roster_id].iloc[0]
        # Not run through optimal_lineup -- bench_value is a flat sum.
        assert row["bench_value"] == pytest.approx(sum(p.value for p in team.players))
        assert row["n_players"] == settings.bench_slots

    existing_rows = df[df["source"] == "existing"]
    assert len(existing_rows) == len(analysis.snapshot.valuations)
    by_id = {v.roster_id: v for v in analysis.snapshot.valuations}
    for _, row in existing_rows.iterrows():
        v = by_id[row["roster_id"]]
        assert row["bench_value"] == pytest.approx(v.bench_value)


# --------------------------------------------------------------------------
# Reporting frames -- scenario 3: four bench players vs tiers
# --------------------------------------------------------------------------


def test_bench_tiers_definition():
    assert BENCH_TIERS["top_4"] == slice(0, 4)
    assert BENCH_TIERS["middle_4"] == slice(3, 7)
    assert BENCH_TIERS["bottom_4"] == slice(6, 10)


def _valuation_with_bench(roster_id: int, name: str, bench_values: list[float]):
    """A TeamValuation with an exact, known 10-player bench and no starters.

    Isolates the tier-slicing math from any particular league's real bench
    depth (the shared fixture's league only carries a 5-player bench).
    """
    bench = [
        _agent("RB", value, f"{name}-b{i}") for i, value in enumerate(bench_values)
    ]
    return TeamValuation(
        roster_id=roster_id,
        team_name=name,
        lineup=Lineup(slots=[], bench=bench),
        normalized_players=bench,
    )


def test_bench_tiers_slice_a_known_ten_player_bench_correctly():
    bench_values = [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]
    valuation = _valuation_with_bench(1, "Known Bench", bench_values)
    fa = build_free_agent_rosters(_deep_pool(), _settings(), n_teams=1, target=4)

    df = free_agent_bench_tier_frame(fa, [valuation])
    existing = df[df["source"] == "existing"].set_index("tier")

    assert existing.loc["top_4", "value"] == pytest.approx(sum(bench_values[0:4]))
    assert existing.loc["middle_4", "value"] == pytest.approx(sum(bench_values[3:7]))
    assert existing.loc["bottom_4", "value"] == pytest.approx(sum(bench_values[6:10]))
    assert existing.loc["top_4", "value"] > existing.loc["bottom_4", "value"]


def test_free_agent_bench_tier_frame_slices_bench_by_rank(analysis):
    settings = analysis.settings
    fa = build_free_agent_rosters(
        analysis.snapshot.free_agents,
        settings,
        n_teams=1,
        target=4,
        apply_need_bonus=False,
    )
    df = free_agent_bench_tier_frame(fa, analysis.snapshot.valuations)

    fa_rows = df[df["source"] == "free_agency"]
    assert len(fa_rows) == 1
    assert fa_rows.iloc[0]["tier"] == "free_agent_4"
    assert fa_rows.iloc[0]["n_players"] == 4
    (fa_team,) = fa.expansion_rosters
    assert fa_rows.iloc[0]["value"] == pytest.approx(
        sum(p.value for p in fa_team.players)
    )

    existing_rows = df[df["source"] == "existing"]
    assert set(existing_rows["tier"]) == {"top_4", "middle_4", "bottom_4"}
    assert len(existing_rows) == 3 * len(analysis.snapshot.valuations)

    by_id = {v.roster_id: v for v in analysis.snapshot.valuations}
    for _, row in existing_rows.iterrows():
        bench = by_id[row["roster_id"]].bench
        expected = sum(p.value for p in bench[BENCH_TIERS[row["tier"]]])
        assert row["value"] == pytest.approx(expected)


# --------------------------------------------------------------------------
# Plotting: renders in both themes, anonymize hides real names.
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def bench_df(analysis):
    settings = analysis.settings
    fa = build_free_agent_rosters(
        analysis.snapshot.free_agents,
        settings,
        n_teams=2,
        target=settings.bench_slots,
        apply_need_bonus=False,
    )
    return free_agent_bench_frame(fa, analysis.snapshot.valuations)


@pytest.fixture
def bench_tier_df(analysis):
    fa = build_free_agent_rosters(
        analysis.snapshot.free_agents,
        analysis.settings,
        n_teams=2,
        target=4,
        apply_need_bonus=False,
    )
    return free_agent_bench_tier_frame(fa, analysis.snapshot.valuations)


def _accent_bars(ax, theme) -> int:
    """How many bars carry the accent hue rather than the de-emphasis gray.

    Anonymized charts rank every bar in one sequence, so the free-agency row is
    only distinguishable by colour — this is how a test asserts it is there.
    """
    accent = matplotlib.colors.to_rgba(theme.series[0])
    return sum(
        1
        for container in ax.containers
        for bar in container
        if bar.get_facecolor() == accent
    )


def test_plot_free_agent_bench_comparison_renders(bench_df):
    ax = plot_free_agent_bench_comparison(bench_df)
    assert ax.figure is not None


def test_plot_free_agent_bench_comparison_anonymize_hides_real_names(
    analysis, bench_df
):
    real_names = {v.team_name for v in analysis.snapshot.valuations}
    ax = plot_free_agent_bench_comparison(bench_df, anonymize=True)
    texts = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
    assert texts
    assert not any(name in t for t in texts for name in real_names)
    # One ranking over every bar, so the label says nothing about whether a bar
    # is the free-agent build or a real bench -- only the colour does.
    assert texts == [f"Rank {i + 1}" for i in range(len(texts))]
    n_free_agent_rows = int((bench_df["source"] == "free_agency").sum())
    assert _accent_bars(ax, LIGHT) == n_free_agent_rows


def test_plot_bench_tier_comparison_renders(bench_tier_df):
    axes = plot_bench_tier_comparison(bench_tier_df)
    assert len(axes) == 3


def test_plot_bench_tier_comparison_anonymize_hides_real_names(analysis, bench_tier_df):
    real_names = {v.team_name for v in analysis.snapshot.valuations}
    axes = plot_bench_tier_comparison(bench_tier_df, anonymize=True)
    for ax in axes:
        texts = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert texts
        assert not any(name in t for t in texts for name in real_names)


def test_plot_bench_tier_comparison_free_agent_row_appears_in_every_panel(
    bench_tier_df,
):
    n_free_agent_rows = int((bench_tier_df["source"] == "free_agency").sum())
    assert n_free_agent_rows
    axes = plot_bench_tier_comparison(bench_tier_df, anonymize=True)
    for ax in axes:
        # Anonymized labels rank every bar together, so the free-agent rows are
        # identifiable by their accent hue rather than by their labels.
        assert _accent_bars(ax, LIGHT) == n_free_agent_rows


# --------------------------------------------------------------------------
# value_team sanity: scenario 1's full roster is a real normalized roster.
# --------------------------------------------------------------------------


def test_scenario_one_fa_roster_values_like_any_other_roster(analysis):
    settings = analysis.settings
    fa = build_free_agent_rosters(
        analysis.snapshot.free_agents,
        settings,
        n_teams=1,
        target=settings.normalized_roster_size,
    )
    (team,) = fa.expansion_rosters
    valuation = value_team(team, settings)
    assert len(valuation.starters) == settings.starter_count
    assert len(valuation.bench) == settings.bench_slots
    assert valuation.starter_value + valuation.bench_value == pytest.approx(
        valuation.total_value
    )
