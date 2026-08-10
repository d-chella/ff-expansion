"""Synthetic league fixtures, shaped like the real Sleeper/fantasycalc payloads."""

from __future__ import annotations

import pytest

from ff_expansion.config import ExpansionConfig, ValuationConfig
from ff_expansion.fantasycalc import ValueEntry
from ff_expansion.league import (
    parse_league_settings,
    parse_rosters,
    reconstruct_pick_ownership,
)
from ff_expansion.pipeline import ExpansionAnalysis, LeagueSnapshot
from ff_expansion.teams import value_teams
from ff_expansion.valuation import (
    attach_picks,
    build_pick_assets,
    build_value_book,
    free_agent_pool,
    value_rosters,
)

N_TEAMS = 8
ROSTER_SIZE = 14  # players per team in the fixture

ROSTER_POSITIONS = [
    "QB",
    "RB",
    "RB",
    "WR",
    "WR",
    "TE",
    "FLEX",
    "SUPER_FLEX",
    "BN",
    "BN",
    "BN",
    "BN",
    "BN",
]


@pytest.fixture
def league_payload() -> dict:
    return {
        "league_id": "test-league",
        "name": "Test Dynasty",
        "season": "2026",
        "total_rosters": N_TEAMS,
        "roster_positions": list(ROSTER_POSITIONS),
        "settings": {
            "num_teams": N_TEAMS,
            "taxi_slots": 3,
            "reserve_slots": 2,
            "draft_rounds": 4,
        },
        "scoring_settings": {"rec": 1.0, "bonus_rec_te": 0.5},
    }


def _position_for(index: int) -> str:
    # Repeating QB/RB/WR/WR/TE keeps every team startable.
    return ["QB", "RB", "WR", "WR", "TE"][index % 5]


@pytest.fixture
def value_entries() -> list[ValueEntry]:
    """A ranked player list plus a full pick ladder, like fantasycalc's."""
    entries: list[ValueEntry] = []
    total_players = N_TEAMS * ROSTER_SIZE + 40  # rostered + free agents
    for i in range(total_players):
        position = _position_for(i)
        entries.append(
            ValueEntry(
                fantasycalc_id=i,
                name=f"{position} Player {i:03d}",
                position=position,
                value=float(10_000 - i * 60),
                overall_rank=i + 1,
                position_rank=i // 5 + 1,
                sleeper_id=f"p{i:04d}",
                nfl_team="NFL",
                age=25.0,
            )
        )

    rank = total_players
    ordinals = ("1st", "2nd", "3rd", "4th")
    for season, base in ((2026, 3000), (2027, 2700), (2028, 2100)):
        for rnd, factor in ((1, 1.0), (2, 0.55), (3, 0.37), (4, 0.28)):
            round_name = f"{season} {ordinals[rnd - 1]}"
            rank += 1
            entries.append(
                ValueEntry(
                    fantasycalc_id=rank,
                    name=round_name,
                    position="PICK",
                    value=base * factor,
                    overall_rank=rank,
                    position_rank=rnd,
                )
            )
            for tier in ("Early", "Mid", "Late"):
                rank += 1
                multiplier = {"Early": 1.4, "Mid": 1.0, "Late": 0.75}[tier]
                entries.append(
                    ValueEntry(
                        fantasycalc_id=rank,
                        name=f"{round_name} ({tier})",
                        position="PICK",
                        value=base * factor * multiplier,
                        overall_rank=rank,
                        position_rank=rnd,
                    )
                )
    return entries


@pytest.fixture
def roster_payload() -> list[dict]:
    """Teams are seeded in strength order: roster 1 is the strongest."""
    rosters = []
    for team in range(N_TEAMS):
        players = [f"p{team + N_TEAMS * slot:04d}" for slot in range(ROSTER_SIZE)]
        rosters.append(
            {
                "roster_id": team + 1,
                "owner_id": f"u{team}",
                "players": players,
                "starters": players[:8],
                "taxi": players[-2:],
                "reserve": [],
            }
        )
    return rosters


@pytest.fixture
def user_payload() -> list[dict]:
    return [
        {
            "user_id": f"u{i}",
            "display_name": f"manager{i}",
            "metadata": {"team_name": f"Team {chr(65 + i)}"},
        }
        for i in range(N_TEAMS)
    ]


@pytest.fixture
def settings(league_payload):
    return parse_league_settings(league_payload)


@pytest.fixture
def snapshot(settings, roster_payload, user_payload, value_entries) -> LeagueSnapshot:
    """A fully valued league, built without touching the network."""
    config = ValuationConfig(
        num_teams=N_TEAMS + 2,
        num_qbs=settings.qb_slots,
        te_premium_multiplier=1.08,
    )
    book = build_value_book(value_entries, config)
    rosters = value_rosters(parse_rosters(roster_payload, user_payload), book)
    ownership = reconstruct_pick_ownership(
        roster_ids=[r.roster_id for r in rosters],
        seasons=[2026, 2027, 2028],
        rounds=settings.draft_rounds,
        traded_picks=[],
    )
    rosters = attach_picks(rosters, build_pick_assets(ownership, book))
    return LeagueSnapshot(
        settings=settings,
        rosters=rosters,
        valuations=value_teams(rosters, settings),
        book=book,
        free_agents=free_agent_pool(book, rosters),
        valuation_config=config,
    )


@pytest.fixture
def expansion_config() -> ExpansionConfig:
    from ff_expansion.config import DiscountFactor

    return ExpansionConfig(
        league_id="test-league",
        new_teams=2,
        starter_discount=DiscountFactor(pct=0.10),
        bench_discount=DiscountFactor(pct=0.10),
    )


@pytest.fixture
def analysis(snapshot, expansion_config) -> ExpansionAnalysis:
    return ExpansionAnalysis(snapshot=snapshot, config=expansion_config)
