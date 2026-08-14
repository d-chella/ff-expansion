"""Turn raw Sleeper payloads into :class:`LeagueSettings` and rosters.

Also reconstructs each roster's future rookie picks from league settings plus
``/traded_picks``, since Sleeper's roster objects don't carry picks.
"""

from __future__ import annotations

from typing import Any

from .models import (
    RESERVE_SLOTS,
    Asset,
    AssetGroup,
    AssetKind,
    DraftPickId,
    LeagueSettings,
    TeamRoster,
    is_starting_slot,
)

__all__ = [
    "detect_superflex",
    "detect_te_premium",
    "parse_league_settings",
    "parse_rosters",
    "reconstruct_pick_ownership",
]


def detect_superflex(roster_positions: list[str] | tuple[str, ...]) -> bool:
    """A league is Superflex if it starts 2+ QBs or has a SUPER_FLEX slot."""
    slots = [s for s in roster_positions if is_starting_slot(s)]
    if "SUPER_FLEX" in slots or "QB/RB/WR/TE" in slots:
        return True
    return slots.count("QB") >= 2


def effective_qb_slots(roster_positions: list[str] | tuple[str, ...]) -> int:
    """fantasycalc's ``numQbs``: 2 for Superflex leagues, else 1."""
    return 2 if detect_superflex(roster_positions) else 1


def detect_te_premium(scoring_settings: dict[str, Any]) -> float:
    """Extra PPR points a TE gets per reception, or 0.0.

    Sleeper stores this as ``bonus_rec_te``.
    """
    return float(scoring_settings.get("bonus_rec_te", 0.0) or 0.0)


def te_premium_multiplier(te_premium: float, *, per_half_point: float = 0.08) -> float:
    """Convert a TE-premium bonus into a value multiplier.

    fantasycalc has no TE-premium API parameter, so the adjustment is applied
    locally. The default of +8% per half point of premium is a convention, not
    a fitted number — override it (or pass ``1.0``) if you disagree.
    """
    if te_premium <= 0:
        return 1.0
    return 1.0 + per_half_point * (te_premium / 0.5)


def parse_league_settings(league: dict[str, Any]) -> LeagueSettings:
    """Normalize a Sleeper ``/league/{id}`` payload."""
    roster_positions = tuple(league.get("roster_positions") or ())
    if not roster_positions:
        raise ValueError("League payload has no roster_positions")

    settings = league.get("settings") or {}
    scoring = {k: float(v) for k, v in (league.get("scoring_settings") or {}).items()}

    starter_slots = tuple(s for s in roster_positions if is_starting_slot(s))
    bench_slots = sum(1 for s in roster_positions if s == "BN")
    reserve_slots = sum(
        1 for s in roster_positions if s in RESERVE_SLOTS and s != "TAXI"
    )
    # Taxi size lives in settings, not roster_positions, on modern Sleeper.
    taxi_slots = int(settings.get("taxi_slots", 0) or 0) or sum(
        1 for s in roster_positions if s == "TAXI"
    )
    reserve_slots = reserve_slots or int(settings.get("reserve_slots", 0) or 0)

    season = int(league.get("season") or 0)
    num_teams = int(settings.get("num_teams") or league.get("total_rosters") or 0)

    return LeagueSettings(
        league_id=str(league.get("league_id", "")),
        name=league.get("name", "League"),
        season=season,
        num_teams=num_teams,
        roster_positions=roster_positions,
        starter_slots=starter_slots,
        bench_slots=bench_slots,
        taxi_slots=taxi_slots,
        reserve_slots=reserve_slots,
        is_superflex=detect_superflex(roster_positions),
        qb_slots=effective_qb_slots(roster_positions),
        te_premium=detect_te_premium(scoring),
        ppr=float(scoring.get("rec", 0.0) or 0.0),
        taxi_years=int(settings.get("taxi_years", 0) or 0),
        taxi_allow_vets=bool(settings.get("taxi_allow_vets", 0)),
        draft_rounds=int(settings.get("draft_rounds", 4) or 4),
        scoring_settings=scoring,
        raw=league,
    )


def _team_name(user: dict[str, Any] | None, roster_id: int) -> str:
    if not user:
        return f"Team {roster_id}"
    metadata = user.get("metadata") or {}
    return (
        metadata.get("team_name")
        or user.get("display_name")
        or user.get("username")
        or f"Team {roster_id}"
    )


def parse_rosters(
    rosters: list[dict[str, Any]],
    users: list[dict[str, Any]] | None = None,
) -> list[TeamRoster]:
    """Build :class:`TeamRoster` objects with bare (unvalued) player assets.

    Values are attached later by :func:`ff_expansion.valuation.value_rosters`.
    """
    users_by_id = {u["user_id"]: u for u in (users or []) if u.get("user_id")}
    out: list[TeamRoster] = []

    for raw in rosters:
        roster_id = int(raw["roster_id"])
        owner_id = raw.get("owner_id")
        user = users_by_id.get(owner_id) if owner_id else None

        all_players = [str(p) for p in (raw.get("players") or [])]
        taxi = {str(p) for p in (raw.get("taxi") or [])}
        reserve = {str(p) for p in (raw.get("reserve") or [])}

        assets: list[Asset] = []
        for player_id in all_players:
            if player_id in taxi:
                group = AssetGroup.TAXI
            elif player_id in reserve:
                group = AssetGroup.RESERVE
            else:
                group = AssetGroup.ACTIVE
            assets.append(
                Asset(
                    asset_id=player_id,
                    name=player_id,
                    kind=AssetKind.PLAYER,
                    group=group,
                    roster_id=roster_id,
                )
            )

        out.append(
            TeamRoster(
                roster_id=roster_id,
                team_name=_team_name(user, roster_id),
                owner_id=owner_id,
                display_name=(user or {}).get("display_name"),
                assets=assets,
            )
        )

    return sorted(out, key=lambda r: r.roster_id)


def reconstruct_pick_ownership(
    *,
    roster_ids: list[int],
    seasons: list[int],
    rounds: int,
    traded_picks: list[dict[str, Any]] | None = None,
) -> dict[int, list[DraftPickId]]:
    """Work out who owns which future rookie pick.

    Every roster starts owning its own pick in each (season, round); each entry
    in Sleeper's ``/traded_picks`` reassigns one of those to ``owner_id``.
    Returns ``{current_owner_roster_id: [DraftPickId, ...]}``.
    """
    owner_of: dict[DraftPickId, int] = {}
    for season in seasons:
        for rnd in range(1, rounds + 1):
            for roster_id in roster_ids:
                pick = DraftPickId(
                    season=season, round=rnd, original_roster_id=roster_id
                )
                owner_of[pick] = roster_id

    season_set = set(seasons)
    for trade in traded_picks or []:
        try:
            season = int(trade["season"])
            rnd = int(trade["round"])
            original = int(trade["roster_id"])
            owner = int(trade["owner_id"])
        except KeyError, TypeError, ValueError:
            continue
        if season not in season_set or not 1 <= rnd <= rounds:
            continue
        if original not in set(roster_ids) or owner not in set(roster_ids):
            continue
        owner_of[DraftPickId(season=season, round=rnd, original_roster_id=original)] = (
            owner
        )

    by_owner: dict[int, list[DraftPickId]] = {rid: [] for rid in roster_ids}
    for pick, owner in owner_of.items():
        by_owner[owner].append(pick)
    for picks in by_owner.values():
        picks.sort()
    return by_owner
