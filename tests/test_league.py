"""League settings parsing, Superflex/TE-premium detection, pick reconstruction."""

from __future__ import annotations

import pytest

from ff_expansion.league import (
    detect_superflex,
    detect_te_premium,
    parse_league_settings,
    parse_rosters,
    reconstruct_pick_ownership,
    te_premium_multiplier,
)
from ff_expansion.models import AssetGroup, DraftPickId


def test_parses_slot_counts(settings):
    assert settings.starter_count == 8
    assert settings.bench_slots == 5
    assert settings.taxi_slots == 3
    assert settings.normalized_roster_size == 13
    assert settings.slot_counts()["RB"] == 2


@pytest.mark.parametrize(
    ("positions", "expected"),
    [
        (["QB", "RB", "WR", "TE", "FLEX", "BN"], False),
        (["QB", "QB", "RB", "WR", "BN"], True),
        (["QB", "RB", "WR", "SUPER_FLEX", "BN"], True),
    ],
)
def test_detect_superflex(positions, expected):
    assert detect_superflex(positions) is expected


def test_superflex_drives_fantasycalc_num_qbs(settings):
    assert settings.is_superflex is True
    assert settings.qb_slots == 2


def test_te_premium_detected_and_converted():
    assert detect_te_premium({"rec": 1.0, "bonus_rec_te": 0.5}) == 0.5
    assert detect_te_premium({"rec": 1.0}) == 0.0
    assert te_premium_multiplier(0.0) == 1.0
    assert te_premium_multiplier(0.5) == pytest.approx(1.08)
    assert te_premium_multiplier(1.0) == pytest.approx(1.16)


def test_bench_only_league_has_no_taxi(league_payload):
    league_payload["settings"]["taxi_slots"] = 0
    assert parse_league_settings(league_payload).taxi_slots == 0


def test_parse_rosters_assigns_groups(roster_payload, user_payload):
    rosters = parse_rosters(roster_payload, user_payload)
    assert [r.roster_id for r in rosters] == list(range(1, 9))
    assert rosters[0].team_name == "Team A"
    assert len(rosters[0].taxi) == 2
    assert all(a.group is AssetGroup.ACTIVE for a in rosters[0].active)


def test_pick_ownership_defaults_to_own_picks():
    owned = reconstruct_pick_ownership(
        roster_ids=[1, 2, 3], seasons=[2026, 2027], rounds=4
    )
    assert len(owned[1]) == 8
    assert all(p.original_roster_id == 1 for p in owned[1])


def test_traded_picks_move_ownership():
    owned = reconstruct_pick_ownership(
        roster_ids=[1, 2],
        seasons=[2026],
        rounds=2,
        traded_picks=[{"season": "2026", "round": 1, "roster_id": 1, "owner_id": 2}],
    )
    assert DraftPickId(2026, 1, 1) in owned[2]
    assert DraftPickId(2026, 1, 1) not in owned[1]
    assert len(owned[1]) == 1
    assert len(owned[2]) == 3


def test_traded_picks_outside_horizon_are_ignored():
    owned = reconstruct_pick_ownership(
        roster_ids=[1, 2],
        seasons=[2026],
        rounds=2,
        traded_picks=[
            {"season": "2025", "round": 1, "roster_id": 1, "owner_id": 2},
            {"season": "2026", "round": 9, "roster_id": 1, "owner_id": 2},
            {"malformed": True},
        ],
    )
    assert len(owned[1]) == 2
    assert len(owned[2]) == 2
