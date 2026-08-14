"""Attach fantasycalc values to Sleeper rosters, and normalize roster sizes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from .config import ValuationConfig
from .fantasycalc import PICK_TIERS, ValueEntry, ordinal, parse_pick_name
from .models import (
    Asset,
    AssetGroup,
    AssetKind,
    DraftPickId,
    LeagueSettings,
    TeamRoster,
)

__all__ = [
    "PlayerInfo",
    "ValueBook",
    "build_pick_assets",
    "build_value_book",
    "free_agent_pool",
    "normalize_roster",
    "value_rosters",
]


@dataclass(frozen=True, slots=True)
class PlayerInfo:
    """Name/position metadata, from Sleeper's player dictionary when available."""

    name: str
    position: str | None = None
    nfl_team: str | None = None
    age: float | None = None


@dataclass(slots=True)
class ValueBook:
    """Looks up an adjusted value for any player or pick in the league.

    Player values come from fantasycalc keyed by Sleeper id, with the league's
    TE premium applied on top. Pick values fall back from the most specific
    quote fantasycalc offers to the least: exact slot → Early/Mid/Late tier →
    plain round.
    """

    config: ValuationConfig
    by_sleeper_id: dict[str, ValueEntry] = field(default_factory=dict)
    exact_picks: dict[tuple[int, int, int], float] = field(default_factory=dict)
    tier_picks: dict[tuple[int, int, str], float] = field(default_factory=dict)
    round_picks: dict[tuple[int, int], float] = field(default_factory=dict)
    player_info: Mapping[str, PlayerInfo] = field(default_factory=dict, repr=False)

    # -------------------------------------------------------------- players

    def player_value(self, sleeper_id: str) -> tuple[float, float]:
        """``(adjusted_value, base_value)`` for a Sleeper player id."""
        entry = self.by_sleeper_id.get(sleeper_id)
        if entry is None:
            return self.config.replacement_value, self.config.replacement_value
        base = entry.value
        return self.adjust(base, entry.position), base

    def adjust(self, value: float, position: str | None) -> float:
        """Apply league-specific adjustments fantasycalc cannot express."""
        if position == "TE":
            return value * self.config.te_premium_multiplier
        return value

    def player_asset(
        self,
        sleeper_id: str,
        *,
        group: AssetGroup = AssetGroup.ACTIVE,
        roster_id: int | None = None,
    ) -> Asset:
        entry = self.by_sleeper_id.get(sleeper_id)
        info = self.player_info.get(sleeper_id)
        value, base = self.player_value(sleeper_id)
        name = (entry.name if entry else None) or (info.name if info else None)
        position = (entry.position if entry else None) or (
            info.position if info else None
        )
        return Asset(
            asset_id=sleeper_id,
            name=name or f"Player {sleeper_id}",
            kind=AssetKind.PLAYER,
            group=group,
            position=position,
            value=value,
            base_value=base,
            nfl_team=(entry.nfl_team if entry else None)
            or (info.nfl_team if info else None),
            age=(entry.age if entry else None) or (info.age if info else None),
            roster_id=roster_id,
            years_experience=entry.years_experience if entry else None,
            draft_year=entry.draft_year if entry else None,
        )

    # ---------------------------------------------------------------- picks

    def pick_value(
        self,
        pick: DraftPickId,
        *,
        slot: int | None = None,
        tier: str | None = None,
    ) -> float:
        key_exact = (pick.season, pick.round, slot or -1)
        value = self.exact_picks.get(key_exact)
        if value is None and tier:
            value = self.tier_picks.get((pick.season, pick.round, tier))
        if value is None:
            value = self.round_picks.get((pick.season, pick.round))
        if value is None:
            value = self._extrapolate_round(pick.season, pick.round)
        decay = self.config.pick_discount_per_season
        if decay:
            horizon = max(0, pick.season - self._first_pick_season())
            value *= (1.0 - decay) ** horizon
        return float(value)

    def _first_pick_season(self) -> int:
        seasons = {season for season, _ in self.round_picks}
        return min(seasons) if seasons else 0

    def _extrapolate_round(self, season: int, rnd: int) -> float:
        """Value a round fantasycalc doesn't quote (e.g. a 5th)."""
        same_season = {r: v for (s, r), v in self.round_picks.items() if s == season}
        if not same_season:
            return 0.0
        deepest = max(same_season)
        if rnd <= deepest:
            return same_season[deepest]
        # Decay past the deepest quoted round at the same ratio as the last step.
        value = same_season[deepest]
        if deepest - 1 in same_season and same_season[deepest - 1] > 0:
            ratio = value / same_season[deepest - 1]
        else:
            ratio = 0.9
        return value * (ratio ** (rnd - deepest))

    def pick_asset(
        self,
        pick: DraftPickId,
        *,
        owner_roster_id: int,
        slot: int | None = None,
        tier: str | None = None,
    ) -> Asset:
        return Asset(
            asset_id=pick.key,
            name=pick.label(slot=slot, tier=tier),
            kind=AssetKind.PICK,
            group=AssetGroup.PICK,
            position="PICK",
            value=self.pick_value(pick, slot=slot, tier=tier),
            base_value=self.pick_value(pick, slot=slot, tier=tier),
            roster_id=owner_roster_id,
            pick_id=pick,
        )

    # -------------------------------------------------------------- helpers

    @property
    def pick_seasons(self) -> list[int]:
        return sorted({season for season, _ in self.round_picks})

    @property
    def quoted_rounds(self) -> int:
        rounds = {rnd for _, rnd in self.round_picks}
        return max(rounds) if rounds else 0


def build_value_book(
    entries: Sequence[ValueEntry],
    config: ValuationConfig,
    *,
    player_info: Mapping[str, PlayerInfo] | None = None,
) -> ValueBook:
    """Index a fantasycalc response into a :class:`ValueBook`."""
    book = ValueBook(config=config, player_info=player_info or {})
    for entry in entries:
        if entry.is_pick:
            parsed = parse_pick_name(entry.name)
            if parsed is None:
                continue
            season, rnd, slot, tier = parsed
            if slot is not None:
                book.exact_picks[(season, rnd, slot)] = entry.value
            elif tier is not None:
                book.tier_picks[(season, rnd, tier)] = entry.value
            else:
                book.round_picks[(season, rnd)] = entry.value
        elif entry.sleeper_id:
            book.by_sleeper_id[entry.sleeper_id] = entry
    return book


def value_rosters(rosters: Iterable[TeamRoster], book: ValueBook) -> list[TeamRoster]:
    """Return copies of ``rosters`` with valued, named player assets."""
    out: list[TeamRoster] = []
    for roster in rosters:
        assets = [
            book.player_asset(a.asset_id, group=a.group, roster_id=roster.roster_id)
            if a.is_player
            else a
            for a in roster.assets
        ]
        out.append(replace(roster, assets=assets))
    return out


def build_pick_assets(
    pick_ownership: Mapping[int, Sequence[DraftPickId]],
    book: ValueBook,
    *,
    pick_slots: Mapping[str, int] | None = None,
    pick_tiers: Mapping[int, str] | None = None,
) -> dict[int, list[Asset]]:
    """Value each roster's owned picks.

    ``pick_slots`` maps a :attr:`DraftPickId.key` to a known 1-indexed draft
    slot (use it once the rookie draft order is set). ``pick_tiers`` maps the
    pick's *original* roster id to ``"Early"``/``"Mid"``/``"Late"`` — a
    projection of how that team will finish. Both are optional; without them
    picks are valued at the plain round quote.
    """
    pick_slots = pick_slots or {}
    pick_tiers = pick_tiers or {}
    out: dict[int, list[Asset]] = {}
    for owner_id, picks in pick_ownership.items():
        out[owner_id] = [
            book.pick_asset(
                pick,
                owner_roster_id=owner_id,
                slot=pick_slots.get(pick.key),
                tier=pick_tiers.get(pick.original_roster_id),
            )
            for pick in picks
        ]
    return out


def tiers_from_standings(
    standings: Sequence[int], tiers: Sequence[str] = PICK_TIERS
) -> dict[int, str]:
    """Assign Early/Mid/Late pick tiers from a finish order.

    ``standings`` is roster ids ordered best-finish-first, so the *worst*
    finishers get ``"Early"`` picks.
    """
    n = len(standings)
    if n == 0:
        return {}
    result: dict[int, str] = {}
    for rank, roster_id in enumerate(reversed(standings)):
        bucket = min(len(tiers) - 1, rank * len(tiers) // n)
        result[roster_id] = tiers[bucket]
    return result


def attach_picks(
    rosters: Iterable[TeamRoster], picks_by_roster: Mapping[int, Sequence[Asset]]
) -> list[TeamRoster]:
    """Append valued pick assets onto each roster."""
    out: list[TeamRoster] = []
    for roster in rosters:
        extra = list(picks_by_roster.get(roster.roster_id, ()))
        out.append(replace(roster, assets=[*roster.assets, *extra]))
    return out


def normalize_roster(
    roster: TeamRoster,
    settings: LeagueSettings,
    *,
    replacement_value: float = 0.0,
    include_reserve: bool = True,
) -> list[Asset]:
    """The team's top ``starters + bench`` players, padded or trimmed to size.

    Taxi players and draft picks are excluded — they are tracked separately and
    are not part of the normalized roster used for lineup/bench math. Teams
    carrying extra bodies (via IR, or a short taxi) have their surplus trimmed;
    teams carrying fewer are padded with zero-value replacement players so that
    every team is compared over the same number of slots.
    """
    size = settings.normalized_roster_size
    groups = {AssetGroup.ACTIVE}
    if include_reserve:
        groups.add(AssetGroup.RESERVE)

    pool = [a for a in roster.assets if a.is_player and a.group in groups]
    pool.sort(key=lambda a: (-a.value, a.name))
    kept = [a.with_group(AssetGroup.ACTIVE) for a in pool[:size]]

    for i in range(len(kept), size):
        kept.append(
            Asset(
                asset_id=f"replacement-{roster.roster_id}-{i}",
                name="(replacement)",
                kind=AssetKind.PLAYER,
                group=AssetGroup.ACTIVE,
                position=None,
                value=replacement_value,
                base_value=replacement_value,
                roster_id=roster.roster_id,
                is_replacement=True,
            )
        )
    return kept


def free_agent_pool(
    book: ValueBook,
    rosters: Iterable[TeamRoster],
    *,
    limit: int | None = None,
    positions: Iterable[str] | None = None,
    exclude_rookie_class: int | None = None,
) -> list[Asset]:
    """Valued players not on any roster, best first.

    Derived by subtracting all rostered Sleeper ids from fantasycalc's ranked
    player list, which avoids downloading Sleeper's full player dictionary.

    ``exclude_rookie_class`` drops players entering the NFL in that season.
    Before a rookie draft they are unrostered but *not* available — they are
    allocated by rookie picks — and in a shallow league they would otherwise
    dominate the free-agent pool and make expansion look painless.
    """
    rostered = {a.asset_id for r in rosters for a in r.assets if a.is_player}
    allowed = set(positions) if positions else None

    pool: list[Asset] = []
    for sleeper_id, entry in book.by_sleeper_id.items():
        if sleeper_id in rostered:
            continue
        if allowed and entry.position not in allowed:
            continue
        if exclude_rookie_class and entry.is_rookie_class(exclude_rookie_class):
            continue
        pool.append(
            book.player_asset(sleeper_id, group=AssetGroup.FREE_AGENT, roster_id=None)
        )
    pool.sort(key=lambda a: (-a.value, a.name))
    return pool[:limit] if limit else pool


def pick_label_for(season: int, rnd: int) -> str:
    """``(2027, 1) -> '2027 1st'`` — matches fantasycalc's naming."""
    return f"{season} {ordinal(rnd)}"
