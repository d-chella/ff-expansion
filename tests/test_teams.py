"""Lineup optimization and per-team value breakdowns."""

from __future__ import annotations

import pytest

from ff_expansion.models import Asset, AssetGroup, AssetKind, LeagueSettings, TeamRoster
from ff_expansion.teams import optimal_lineup, value_team


def _p(name: str, position: str, value: float) -> Asset:
    return Asset(
        asset_id=name,
        name=name,
        kind=AssetKind.PLAYER,
        group=AssetGroup.ACTIVE,
        position=position,
        value=value,
    )


def _settings(slots: list[str]) -> LeagueSettings:
    return LeagueSettings(
        league_id="x",
        name="x",
        season=2026,
        num_teams=12,
        roster_positions=(*slots, "BN", "BN"),
        starter_slots=tuple(slots),
        bench_slots=2,
        taxi_slots=0,
        reserve_slots=0,
        is_superflex="SUPER_FLEX" in slots,
        qb_slots=2 if "SUPER_FLEX" in slots else 1,
        te_premium=0.0,
        ppr=1.0,
        draft_rounds=4,
    )


def test_superflex_slot_takes_the_second_quarterback():
    settings = _settings(["QB", "RB", "SUPER_FLEX"])
    players = [
        _p("QB1", "QB", 9000),
        _p("QB2", "QB", 7000),
        _p("RB1", "RB", 6000),
        _p("WR1", "WR", 6500),
    ]
    lineup = optimal_lineup(players, settings)
    assigned = {slot: a.name for slot, a in lineup.slots}
    assert assigned == {"QB": "QB1", "RB": "RB1", "SUPER_FLEX": "QB2"}
    assert [a.name for a in lineup.bench] == ["WR1"]


def test_restrictive_slots_are_filled_before_flex():
    """The greedy order must not spend the only TE in the FLEX."""
    settings = _settings(["TE", "FLEX"])
    players = [_p("TE1", "TE", 8000), _p("RB1", "RB", 4000)]
    lineup = optimal_lineup(players, settings)
    assigned = {slot: a.name for slot, a in lineup.slots}
    assert assigned == {"TE": "TE1", "FLEX": "RB1"}
    assert lineup.starter_value == 12_000


def test_lineup_maximizes_starter_value():
    settings = _settings(["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "SUPER_FLEX"])
    players = [
        _p("QB1", "QB", 9000),
        _p("QB2", "QB", 8000),
        _p("RB1", "RB", 7000),
        _p("RB2", "RB", 6000),
        _p("RB3", "RB", 1000),
        _p("WR1", "WR", 6500),
        _p("WR2", "WR", 5000),
        _p("WR3", "WR", 4500),
        _p("TE1", "TE", 3000),
    ]
    lineup = optimal_lineup(players, settings)
    assert len(lineup.starters) == 8
    # Everything except the worst player starts.
    assert [a.name for a in lineup.bench] == ["RB3"]
    assert lineup.starter_value == pytest.approx(49_000)


def test_unfillable_slots_are_reported():
    settings = _settings(["QB", "TE"])
    lineup = optimal_lineup([_p("QB1", "QB", 100)], settings)
    assert lineup.unfilled == ["TE"]
    assert len(lineup.starters) == 1


def test_team_valuation_splits_components(snapshot):
    team = snapshot.valuations[0]
    assert len(team.starters) == snapshot.settings.starter_count
    assert len(team.normalized_players) == snapshot.settings.normalized_roster_size
    assert team.normalized_value == pytest.approx(team.starter_value + team.bench_value)
    assert team.pick_value > 0
    assert team.taxi_value > 0
    # total_value is the normalized roster only; picks/taxi don't feed it.
    assert team.total_value == pytest.approx(team.normalized_value)
    assert team.full_value > team.total_value


def test_stronger_teams_rank_higher(snapshot):
    """Fixture roster 1 is seeded strongest; valuations should agree."""
    by_id = {v.roster_id: v.normalized_value for v in snapshot.valuations}
    assert by_id[1] == max(by_id.values())
    assert by_id[max(by_id)] == min(by_id.values())


def test_total_value_excludes_taxi_and_picks_but_reports_them_separately():
    """Taxi and pick value are visible on the team but don't feed total_value."""
    settings = _settings(["QB", "RB", "FLEX"])  # normalized size = 3 starters + 2 bench
    roster = TeamRoster(
        roster_id=1,
        team_name="T",
        assets=[
            _p("QB1", "QB", 1000),
            _p("RB1", "RB", 900),
            _p("RB2", "RB", 800),
            _p("WR1", "WR", 700),
            _p("WR2", "WR", 600),
            Asset(
                asset_id="taxi1",
                name="Taxi Guy",
                kind=AssetKind.PLAYER,
                group=AssetGroup.TAXI,
                position="WR",
                value=5000,
            ),
            Asset(
                asset_id="2027-1-1",
                name="2027 1st",
                kind=AssetKind.PICK,
                group=AssetGroup.PICK,
                value=3000,
            ),
        ],
    )
    team = value_team(roster, settings)
    assert len(team.normalized_players) == 5
    assert not team.surplus
    assert team.taxi_value == pytest.approx(5000)
    assert team.pick_value == pytest.approx(3000)
    assert team.total_value == pytest.approx(team.starter_value + team.bench_value)
    assert team.total_value == pytest.approx(4000)  # 1000+900+800+700+600
    assert team.full_value == pytest.approx(team.total_value + 5000 + 3000)
    assert team.full_value > team.total_value


def test_surplus_players_excluded_from_total_value():
    """Active players trimmed off by normalization don't count toward total_value."""
    settings = _settings(["QB", "RB", "FLEX"])  # normalized size = 3 starters + 2 bench
    roster = TeamRoster(
        roster_id=1,
        team_name="T",
        # 7 active players for 5 normalized slots -> 2 are surplus.
        assets=[_p(f"P{i}", "RB", 1000 - i * 10) for i in range(7)],
    )
    team = value_team(roster, settings)
    assert len(team.normalized_players) == 5
    assert len(team.surplus) == 2
    assert team.surplus_value == pytest.approx(950 + 940)
    assert team.total_value == pytest.approx(team.starter_value + team.bench_value)
    assert team.total_value == pytest.approx(1000 + 990 + 980 + 970 + 960)
    assert team.full_value == pytest.approx(team.total_value + team.surplus_value)
    assert team.full_value > team.total_value


def test_as_row_has_exactly_the_expected_keys(snapshot):
    team = snapshot.valuations[0]
    assert list(team.as_row().keys()) == [
        "roster_id",
        "team_name",
        "total_value",
        "starter_value",
        "bench_value",
        "taxi_value",
        "pick_value",
        "extra_value",
        "starter_plus_extra",
        "total_plus_extra",
        "full_value",
        "n_starters",
        "n_bench",
        "n_taxi",
        "n_picks",
    ]


def test_extras_are_taxi_plus_picks_and_stay_out_of_the_roster(snapshot):
    """The development slot lands here, so it must not touch starter/bench."""
    for team in snapshot.valuations:
        assert team.extra_value == pytest.approx(team.taxi_value + team.pick_value)
        assert team.starter_plus_extra_value == pytest.approx(
            team.starter_value + team.extra_value
        )
        assert team.total_plus_extra_value == pytest.approx(
            team.total_value + team.extra_value
        )
        # total_value is the normalized roster alone.
        assert team.total_value == pytest.approx(team.starter_value + team.bench_value)
