"""Value lookup, TE premium, pick valuation and roster normalization."""

from __future__ import annotations

import pytest

from ff_expansion.config import ValuationConfig
from ff_expansion.fantasycalc import parse_pick_name, snap_team_count
from ff_expansion.models import Asset, AssetGroup, AssetKind, DraftPickId, TeamRoster
from ff_expansion.valuation import (
    build_value_book,
    free_agent_pool,
    normalize_roster,
    tiers_from_standings,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("2026 Pick 1.05", (2026, 1, 5, None)),
        ("2027 1st (Early)", (2027, 1, None, "Early")),
        ("2028 3rd", (2028, 3, None, None)),
        ("Josh Allen", None),
    ],
)
def test_parse_pick_name(name, expected):
    assert parse_pick_name(name) == expected


@pytest.mark.parametrize(
    ("requested", "expected"), [(9, 8), (11, 10), (12, 12), (13, 12), (18, 16)]
)
def test_snap_team_count(requested, expected):
    assert snap_team_count(requested) == expected


def test_te_premium_applied_only_to_tight_ends(value_entries):
    config = ValuationConfig(num_teams=10, te_premium_multiplier=1.2)
    book = build_value_book(value_entries, config)

    te_id = next(k for k, v in book.by_sleeper_id.items() if v.position == "TE")
    wr_id = next(k for k, v in book.by_sleeper_id.items() if v.position == "WR")

    te_value, te_base = book.player_value(te_id)
    wr_value, wr_base = book.player_value(wr_id)
    assert te_value == pytest.approx(te_base * 1.2)
    assert wr_value == pytest.approx(wr_base)


def test_unranked_player_gets_replacement_value(value_entries):
    config = ValuationConfig(num_teams=10, replacement_value=50.0)
    book = build_value_book(value_entries, config)
    assert book.player_value("not-a-real-id") == (50.0, 50.0)


def test_pick_value_prefers_most_specific_quote(value_entries):
    book = build_value_book(value_entries, ValuationConfig(num_teams=10))
    pick = DraftPickId(2027, 1, 3)

    generic = book.pick_value(pick)
    early = book.pick_value(pick, tier="Early")
    late = book.pick_value(pick, tier="Late")

    assert early > generic > late


def test_pick_value_extrapolates_unquoted_round(value_entries):
    book = build_value_book(value_entries, ValuationConfig(num_teams=10))
    fourth = book.pick_value(DraftPickId(2026, 4, 1))
    fifth = book.pick_value(DraftPickId(2026, 5, 1))
    assert 0 < fifth < fourth


def test_tiers_from_standings_gives_worst_teams_early_picks():
    tiers = tiers_from_standings([1, 2, 3, 4, 5, 6])
    assert tiers[6] == "Early"
    assert tiers[1] == "Late"


def _player(idx: int, value: float, group=AssetGroup.ACTIVE) -> Asset:
    return Asset(
        asset_id=f"x{idx}",
        name=f"P{idx}",
        kind=AssetKind.PLAYER,
        group=group,
        position="WR",
        value=value,
        roster_id=1,
    )


def test_normalize_trims_surplus_to_roster_size(settings):
    roster = TeamRoster(
        roster_id=1,
        team_name="T",
        assets=[_player(i, 1000 - i) for i in range(20)],
    )
    normalized = normalize_roster(roster, settings)
    assert len(normalized) == settings.normalized_roster_size
    # The most valuable players survive.
    assert [a.asset_id for a in normalized] == [f"x{i}" for i in range(13)]


def test_normalize_pads_short_roster_with_replacements(settings):
    roster = TeamRoster(
        roster_id=1, team_name="T", assets=[_player(i, 500) for i in range(4)]
    )
    normalized = normalize_roster(roster, settings, replacement_value=0.0)
    assert len(normalized) == settings.normalized_roster_size
    assert sum(a.is_replacement for a in normalized) == 9
    assert sum(a.value for a in normalized) == pytest.approx(2000)


def test_normalize_excludes_taxi_and_picks(settings):
    roster = TeamRoster(
        roster_id=1,
        team_name="T",
        assets=[
            *[_player(i, 500) for i in range(13)],
            _player(99, 9999, group=AssetGroup.TAXI),
            Asset(
                asset_id="2027-1-1",
                name="2027 1st",
                kind=AssetKind.PICK,
                group=AssetGroup.PICK,
                value=9999,
            ),
        ],
    )
    normalized = normalize_roster(roster, settings)
    assert all(a.value == 500 for a in normalized)


def test_free_agent_pool_excludes_rostered_players(snapshot):
    pool = free_agent_pool(snapshot.book, snapshot.rosters)
    rostered = {a.asset_id for r in snapshot.rosters for a in r.assets}
    assert pool
    assert not {a.asset_id for a in pool} & rostered
    assert pool == sorted(pool, key=lambda a: (-a.value, a.name))
