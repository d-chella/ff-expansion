"""Lineup optimization and per-team value breakdowns."""

from __future__ import annotations

import pytest

from ff_expansion.models import Asset, AssetGroup, AssetKind, LeagueSettings
from ff_expansion.teams import optimal_lineup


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
    assert team.total_value > team.normalized_value


def test_stronger_teams_rank_higher(snapshot):
    """Fixture roster 1 is seeded strongest; valuations should agree."""
    by_id = {v.roster_id: v.normalized_value for v in snapshot.valuations}
    assert by_id[1] == max(by_id.values())
    assert by_id[max(by_id)] == min(by_id.values())
