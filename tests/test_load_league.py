"""``load_league`` wiring, with both API clients stubbed out.

Covers the seams the other tests skip: Superflex/TE-premium detection feeding
the fantasycalc request, pick reconstruction from ``/traded_picks``, and the
free-agent pool falling out of the value book.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from ff_expansion.config import ExpansionConfig
from ff_expansion.fantasycalc import ValueEntry
from ff_expansion.pipeline import load_league


@dataclass
class StubSleeper:
    league_payload: dict
    roster_payload: list[dict]
    user_payload: list[dict]
    traded: list[dict] = field(default_factory=list)
    player_dict: dict[str, dict[str, Any]] = field(default_factory=dict)
    players_called: int = 0

    def league(self, league_id: str) -> dict:
        return self.league_payload

    def rosters(self, league_id: str) -> list[dict]:
        return self.roster_payload

    def users(self, league_id: str) -> list[dict]:
        return self.user_payload

    def traded_picks(self, league_id: str) -> list[dict]:
        return self.traded

    def players(self, sport: str = "nfl") -> dict:
        self.players_called += 1
        return self.player_dict


@dataclass
class StubFantasyCalc:
    entries: list[ValueEntry]
    calls: list[dict] = field(default_factory=list)

    def values(self, **kwargs: Any) -> list[ValueEntry]:
        self.calls.append(kwargs)
        return self.entries


@pytest.fixture
def stubs(league_payload, roster_payload, user_payload, value_entries):
    return (
        StubSleeper(league_payload, roster_payload, user_payload),
        StubFantasyCalc(value_entries),
    )


@pytest.fixture
def config():
    return ExpansionConfig(league_id="test-league", new_teams=2)


def test_values_are_requested_at_the_expanded_league_size(stubs, config):
    sleeper, fantasycalc = stubs
    load_league(config, sleeper=sleeper, fantasycalc=fantasycalc)

    (call,) = fantasycalc.calls
    assert call["num_teams"] == 10  # 8 existing + 2 new
    assert call["num_qbs"] == 2  # the fixture league is Superflex
    assert call["ppr"] == 1.0  # always full PPR
    assert call["is_dynasty"] is True


def test_te_premium_flows_from_scoring_settings_into_valuation(stubs, config):
    sleeper, fantasycalc = stubs
    snapshot = load_league(config, sleeper=sleeper, fantasycalc=fantasycalc)
    # bonus_rec_te of 0.5 in the fixture -> +8%
    assert snapshot.valuation_config.te_premium_multiplier == pytest.approx(1.08)
    assert snapshot.settings.te_premium == 0.5


def test_te_premium_multiplier_is_overridable(stubs, config):
    sleeper, fantasycalc = stubs
    snapshot = load_league(
        config, sleeper=sleeper, fantasycalc=fantasycalc, te_premium_per_half_point=0.0
    )
    assert snapshot.valuation_config.te_premium_multiplier == 1.0


def test_every_roster_gets_picks_and_values(stubs, config):
    sleeper, fantasycalc = stubs
    snapshot = load_league(config, sleeper=sleeper, fantasycalc=fantasycalc)

    assert len(snapshot.rosters) == 8
    for roster in snapshot.rosters:
        assert roster.picks, f"{roster.team_name} has no picks"
        assert all(a.value > 0 for a in roster.picks)
        assert all(a.name != a.asset_id for a in roster.players)


def test_traded_picks_are_reflected_in_ownership(
    league_payload, roster_payload, user_payload, value_entries, config
):
    sleeper = StubSleeper(
        league_payload,
        roster_payload,
        user_payload,
        traded=[{"season": "2027", "round": 1, "roster_id": 3, "owner_id": 1}],
    )
    snapshot = load_league(
        config, sleeper=sleeper, fantasycalc=StubFantasyCalc(value_entries)
    )

    def owns(roster_id: int, original: int) -> bool:
        team = next(r for r in snapshot.rosters if r.roster_id == roster_id)
        return any(
            a.pick_id
            and a.pick_id.season == 2027
            and a.pick_id.round == 1
            and a.pick_id.original_roster_id == original
            for a in team.picks
        )

    assert owns(1, 3)
    assert not owns(3, 3)


def test_free_agents_exclude_everyone_rostered(stubs, config):
    sleeper, fantasycalc = stubs
    snapshot = load_league(config, sleeper=sleeper, fantasycalc=fantasycalc)

    rostered = {a.asset_id for r in snapshot.rosters for a in r.assets if a.is_player}
    assert snapshot.free_agents
    assert not {a.asset_id for a in snapshot.free_agents} & rostered


def test_player_dictionary_is_only_fetched_when_asked(stubs, config):
    sleeper, fantasycalc = stubs
    load_league(config, sleeper=sleeper, fantasycalc=fantasycalc)
    assert sleeper.players_called == 0

    load_league(
        config, sleeper=sleeper, fantasycalc=fantasycalc, fetch_player_names=True
    )
    assert sleeper.players_called == 1


def test_unranked_rostered_players_are_named_from_sleeper(
    league_payload, roster_payload, user_payload, value_entries, config
):
    """A player fantasycalc doesn't rank still gets a name and a position."""
    roster_payload[0]["players"].append("deep-bench-guy")
    sleeper = StubSleeper(
        league_payload,
        roster_payload,
        user_payload,
        player_dict={
            "deep-bench-guy": {
                "full_name": "Deep Bench Guy",
                "position": "WR",
                "team": "SEA",
                "age": 24,
            }
        },
    )
    snapshot = load_league(
        config,
        sleeper=sleeper,
        fantasycalc=StubFantasyCalc(value_entries),
        fetch_player_names=True,
    )
    asset = next(
        a for a in snapshot.rosters[0].assets if a.asset_id == "deep-bench-guy"
    )
    assert asset.name == "Deep Bench Guy"
    assert asset.position == "WR"
    assert asset.value == 0.0  # replacement level


def test_expansion_config_reads_the_environment(monkeypatch):
    monkeypatch.setenv("FF_LEAGUE_ID", "from-env")
    monkeypatch.setenv("FF_NEW_TEAMS", "3")
    config = ExpansionConfig.from_env()
    assert config.league_id == "from-env"
    assert config.new_teams == 3


def test_expansion_config_requires_a_league_id(monkeypatch):
    monkeypatch.delenv("FF_LEAGUE_ID", raising=False)
    with pytest.raises(ValueError, match="No league id"):
        ExpansionConfig.from_env(new_teams=2)
