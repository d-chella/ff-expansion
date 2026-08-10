"""Saving a league locally and rebuilding it offline."""

from __future__ import annotations

import json

import pytest

from ff_expansion.config import DEFAULT_DISCOUNT_PCT, DiscountFactor, ExpansionConfig
from ff_expansion.store import META_FILE, VALUES_FILE, LeagueStore, StoreError


class _StubSleeper:
    """Enough of SleeperClient to drive a save."""

    def __init__(self, league, rosters, users, traded=(), players=None):
        self._league = league
        self._rosters = rosters
        self._users = users
        self._traded = list(traded)
        self._players = players or {}
        self.players_called = 0

    def league(self, league_id):
        return self._league

    def rosters(self, league_id):
        return self._rosters

    def users(self, league_id):
        return self._users

    def traded_picks(self, league_id):
        return self._traded

    def players(self, sport="nfl"):
        self.players_called += 1
        return self._players


class _StubResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _StubHttp:
    def __init__(self, payload):
        self._payload = payload
        self.calls = []

    def get(self, url, params=None):
        self.calls.append((url, params))
        return _StubResponse(self._payload)


class _StubFantasyCalc:
    base_url = "https://example.invalid"

    def __init__(self, payload):
        self.client = _StubHttp(payload)


@pytest.fixture
def raw_values(value_entries):
    """fantasycalc-shaped rows, so the saved file round-trips through from_api."""
    return [
        {
            "player": {
                "id": e.fantasycalc_id,
                "name": e.name,
                "position": e.position,
                "sleeperId": e.sleeper_id,
                "maybeTeam": e.nfl_team,
                "maybeAge": e.age,
                "maybeYoe": 4,
                "maybeDraftInfo": {"year": 2022},
            },
            "value": e.value,
            "overallRank": e.overall_rank,
            "positionRank": e.position_rank,
        }
        for e in value_entries
    ]


@pytest.fixture
def saved(tmp_path, league_payload, roster_payload, user_payload, raw_values):
    store = LeagueStore(tmp_path / "league")
    config = ExpansionConfig(league_id="test-league", new_teams=2)
    sleeper = _StubSleeper(
        league_payload,
        roster_payload,
        user_payload,
        traded=[{"season": "2027", "round": 1, "roster_id": 3, "owner_id": 1}],
        players={"p0000": {"full_name": "Someone", "position": "QB", "team": "SF"}},
    )
    store.save(config, sleeper=sleeper, fantasycalc=_StubFantasyCalc(raw_values))
    return store, config


# ------------------------------------------------------------------ defaults


def test_default_discount_is_fifteen_percent():
    assert DEFAULT_DISCOUNT_PCT == 0.15
    config = ExpansionConfig(league_id="x", new_teams=2)
    assert config.starter_discount.pct == 0.15
    assert config.bench_discount.pct == 0.15


def test_a_bare_discount_factor_is_still_the_identity():
    """``compute_baselines`` uses it as the no-discount fallback."""
    assert DiscountFactor().apply(1000) == 1000
    assert DiscountFactor().amount(1000) == 0


def test_discounts_can_still_be_overridden():
    config = ExpansionConfig(
        league_id="x", new_teams=2, starter_discount=DiscountFactor(pct=0.05)
    )
    assert config.starter_discount.pct == 0.05
    assert config.bench_discount.pct == 0.15


# --------------------------------------------------------------------- save


def test_save_writes_every_payload(saved):
    store, _ = saved
    written = {p.name for p in store.path.iterdir()}
    assert written == {
        "league.json",
        "rosters.json",
        "users.json",
        "traded_picks.json",
        "players.json",
        "fantasycalc_values.json",
        "metadata.json",
    }
    assert store.exists


def test_metadata_records_the_league_shape(saved):
    store, config = saved
    meta = store.metadata
    assert meta["league_id"] == config.league_id
    assert meta["new_teams"] == 2
    assert meta["n_rosters"] == 8
    assert meta["is_superflex"] is True
    assert meta["fantasycalc"]["num_qbs"] == 2
    assert meta["fantasycalc"]["num_teams"] == 10  # 8 existing + 2 new
    assert meta["fantasycalc"]["ppr"] == 1.0
    assert meta["fetched_at"]


def test_values_are_requested_at_the_expanded_size(
    tmp_path, league_payload, roster_payload, user_payload, raw_values
):
    fantasycalc = _StubFantasyCalc(raw_values)
    LeagueStore(tmp_path / "l").save(
        ExpansionConfig(league_id="test-league", new_teams=2),
        sleeper=_StubSleeper(league_payload, roster_payload, user_payload),
        fantasycalc=fantasycalc,
    )
    ((_, params),) = fantasycalc.client.calls
    assert params["numTeams"] == 10
    assert params["numQbs"] == 2
    assert params["ppr"] == 1.0


def test_player_names_are_trimmed_to_the_rostered(
    tmp_path, league_payload, roster_payload, user_payload, raw_values
):
    sleeper = _StubSleeper(
        league_payload,
        roster_payload,
        user_payload,
        players={
            "p0000": {"full_name": "Rostered"},
            "nobody": {"full_name": "Not On A Roster"},
        },
    )
    store = LeagueStore(tmp_path / "l")
    store.save(
        ExpansionConfig(league_id="test-league", new_teams=2),
        sleeper=sleeper,
        fantasycalc=_StubFantasyCalc(raw_values),
    )
    saved_players = json.loads((store.path / "players.json").read_text())
    assert "p0000" in saved_players
    assert "nobody" not in saved_players


def test_player_names_can_be_skipped(
    tmp_path, league_payload, roster_payload, user_payload, raw_values
):
    sleeper = _StubSleeper(league_payload, roster_payload, user_payload)
    store = LeagueStore(tmp_path / "l")
    store.save(
        ExpansionConfig(league_id="test-league", new_teams=2),
        sleeper=sleeper,
        fantasycalc=_StubFantasyCalc(raw_values),
        save_player_names=False,
    )
    assert sleeper.players_called == 0
    assert not (store.path / "players.json").exists()
    assert store.metadata["has_player_names"] is False


# --------------------------------------------------------------------- load


def test_offline_load_reproduces_the_league(saved):
    store, config = saved
    snapshot = store.load(config)

    assert len(snapshot.rosters) == 8
    assert snapshot.settings.is_superflex
    assert snapshot.free_agents
    for roster in snapshot.rosters:
        assert roster.picks
        assert all(a.name != a.asset_id for a in roster.players)


def test_offline_load_needs_no_network(saved):
    """The offline clients are the only thing the rebuild touches."""
    store, config = saved
    analysis = store.analysis(config)
    assert analysis.baselines.starter_baseline > 0
    assert len(analysis.snapshot.valuations) == 8


def test_traded_picks_survive_the_round_trip(saved):
    store, config = saved
    snapshot = store.load(config)
    team = next(r for r in snapshot.rosters if r.roster_id == 1)
    assert any(
        a.pick_id
        and a.pick_id.season == 2027
        and a.pick_id.round == 1
        and a.pick_id.original_roster_id == 3
        for a in team.picks
    )


def test_load_rejects_a_different_league(saved):
    store, _ = saved
    other = ExpansionConfig(league_id="some-other-league", new_teams=2)
    with pytest.raises(StoreError, match="Saved data is for league"):
        store.load(other)


def test_load_rejects_a_different_expansion_size(saved):
    """Values were fetched at one league size; reusing them at another is wrong."""
    store, config = saved
    with pytest.raises(StoreError, match="fetched for 2 new teams"):
        store.load(ExpansionConfig(league_id=config.league_id, new_teams=4))


def test_mismatched_value_files_are_caught(saved):
    store, config = saved
    meta = store.metadata
    meta["fantasycalc"]["num_qbs"] = 1  # as if fetched for a 1QB league
    (store.path / META_FILE).write_text(json.dumps(meta))

    with pytest.raises(StoreError, match="do not match this league shape"):
        store.load(config)


def test_missing_data_gives_a_useful_error(tmp_path):
    store = LeagueStore(tmp_path / "never-saved")
    assert not store.exists
    with pytest.raises(StoreError, match="run the data-loading notebook"):
        _ = store.metadata


def test_missing_player_names_are_reported_clearly(saved):
    store, config = saved
    (store.path / "players.json").unlink()
    with pytest.raises(StoreError, match="No player names were saved"):
        store.load(config, fetch_player_names=True)


def test_saved_values_are_readable_json(saved):
    store, _ = saved
    payload = json.loads((store.path / VALUES_FILE).read_text())
    assert isinstance(payload, list)
    assert payload[0]["player"]["name"]
