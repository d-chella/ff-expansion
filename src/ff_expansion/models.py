"""Core data types shared across the library.

Everything downstream of the API clients speaks in :class:`Asset` objects, so
players and draft picks can flow through the same valuation, exposure and draft
machinery.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

__all__ = [
    "BENCH_SLOTS",
    "RESERVE_SLOTS",
    "SLOT_ELIGIBILITY",
    "TAXI_SLOT",
    "Asset",
    "AssetGroup",
    "AssetKind",
    "DraftPickId",
    "LeagueSettings",
    "TeamRoster",
    "is_starting_slot",
]


class AssetKind(StrEnum):
    """What sort of thing is being valued."""

    PLAYER = "player"
    PICK = "pick"


class AssetGroup(StrEnum):
    """Where an asset currently sits on a roster."""

    ACTIVE = "active"
    """On the active roster (a starter or a bench player)."""

    TAXI = "taxi"
    """On the taxi/practice squad."""

    RESERVE = "reserve"
    """On IR / injured reserve."""

    PICK = "pick"
    """A future rookie draft pick."""

    FREE_AGENT = "free_agent"
    """Unrostered."""


# Sleeper's ``roster_positions`` uses these tokens for non-starting slots.
BENCH_SLOTS = frozenset({"BN"})
TAXI_SLOT = "TAXI"
RESERVE_SLOTS = frozenset({"IR", "RES", "TAXI"})

#: Which player positions may fill each Sleeper starting-lineup slot.
SLOT_ELIGIBILITY: dict[str, frozenset[str]] = {
    "QB": frozenset({"QB"}),
    "RB": frozenset({"RB"}),
    "WR": frozenset({"WR"}),
    "TE": frozenset({"TE"}),
    "K": frozenset({"K"}),
    "DEF": frozenset({"DEF"}),
    "WRRB_FLEX": frozenset({"RB", "WR"}),
    "REC_FLEX": frozenset({"WR", "TE"}),
    "FLEX": frozenset({"RB", "WR", "TE"}),
    "SUPER_FLEX": frozenset({"QB", "RB", "WR", "TE"}),
    "IDP_FLEX": frozenset({"DL", "LB", "DB"}),
    "DL": frozenset({"DL", "DE", "DT"}),
    "LB": frozenset({"LB"}),
    "DB": frozenset({"DB", "CB", "S"}),
}


def is_starting_slot(slot: str) -> bool:
    """True if a ``roster_positions`` entry is a startable lineup slot."""
    return slot not in BENCH_SLOTS and slot not in RESERVE_SLOTS


@dataclass(frozen=True, slots=True, order=True)
class DraftPickId:
    """Identifies one future rookie pick: a season, a round, and whose it was."""

    season: int
    round: int
    original_roster_id: int

    @property
    def key(self) -> str:
        return f"{self.season}-{self.round}-{self.original_roster_id}"

    def label(self, *, slot: int | None = None, tier: str | None = None) -> str:
        base = f"{self.season} {_ordinal(self.round)}"
        if slot is not None:
            return f"{base} (pick {slot})"
        if tier is not None:
            return f"{base} ({tier})"
        return base


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


@dataclass(frozen=True, slots=True)
class Asset:
    """A valued player or draft pick.

    ``asset_id`` is a Sleeper player id for players and a
    :attr:`DraftPickId.key` for picks, so it is unique within a league.
    """

    asset_id: str
    name: str
    kind: AssetKind = AssetKind.PLAYER
    group: AssetGroup = AssetGroup.ACTIVE
    position: str | None = None
    value: float = 0.0
    base_value: float = 0.0
    """Value before league adjustments (e.g. TE premium) were applied."""
    nfl_team: str | None = None
    age: float | None = None
    roster_id: int | None = None
    """Which league roster currently holds the asset (``None`` for free agents)."""
    pick_id: DraftPickId | None = None
    is_replacement: bool = False
    """True for synthetic zero-value filler used when a roster is short."""
    years_experience: int | None = None
    """Completed NFL seasons; ``0`` for an incoming rookie. ``None`` if unknown."""
    draft_year: int | None = None
    """NFL draft class, if known — a steadier signal than ``years_experience``."""

    @property
    def is_player(self) -> bool:
        return self.kind is AssetKind.PLAYER

    @property
    def is_pick(self) -> bool:
        return self.kind is AssetKind.PICK

    def with_group(self, group: AssetGroup) -> Asset:
        return replace(self, group=group)

    def with_roster(self, roster_id: int | None) -> Asset:
        return replace(self, roster_id=roster_id)

    def __str__(self) -> str:  # pragma: no cover - display only
        pos = self.position or "PICK"
        return f"{self.name} ({pos}, {self.value:,.0f})"


def total_value(assets: Iterable[Asset]) -> float:
    """Sum of ``value`` over ``assets``."""
    return float(sum(a.value for a in assets))


@dataclass(frozen=True, slots=True)
class LeagueSettings:
    """Normalized view of the Sleeper league configuration we care about."""

    league_id: str
    name: str
    season: int
    num_teams: int
    roster_positions: tuple[str, ...]
    starter_slots: tuple[str, ...]
    bench_slots: int
    taxi_slots: int
    reserve_slots: int
    is_superflex: bool
    qb_slots: int
    """Effective QB starting slots, i.e. what fantasycalc calls ``numQbs``."""
    te_premium: float
    """Bonus PPR points per TE reception (0.0 when the league has no premium)."""
    ppr: float
    draft_rounds: int
    taxi_years: int = 0
    """Completed NFL seasons a player may have and still sit on the taxi squad."""
    taxi_allow_vets: bool = False
    """When set, the league lets anyone onto the taxi squad regardless of age."""
    scoring_settings: dict[str, float] = field(default_factory=dict, repr=False)
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def starter_count(self) -> int:
        return len(self.starter_slots)

    @property
    def normalized_roster_size(self) -> int:
        """Players per team once rosters are normalized: starters + bench.

        Taxi players, IR and picks are deliberately excluded — see
        :func:`ff_expansion.valuation.normalize_roster`.
        """
        return self.starter_count + self.bench_slots

    @property
    def active_roster_size(self) -> int:
        """Alias of :attr:`normalized_roster_size`, kept for readability."""
        return self.normalized_roster_size

    def is_taxi_eligible(self, asset: Asset) -> bool:
        """Could this player be stashed on the taxi squad?

        Sleeper allows players within ``taxi_years`` completed seasons, unless
        ``taxi_allow_vets`` opens it to everyone. Draft class is preferred over
        the experience count where both are known, since fantasycalc reports
        experience as of its own snapshot. A player whose experience is unknown
        is treated as ineligible rather than guessed into eligibility.
        """
        if not asset.is_player:
            return False
        if self.taxi_allow_vets:
            return True
        if not self.taxi_slots:
            return False
        if asset.draft_year is not None and self.season:
            return asset.draft_year >= self.season - self.taxi_years
        if asset.years_experience is not None:
            return asset.years_experience <= self.taxi_years
        return False

    def slot_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for slot in self.starter_slots:
            counts[slot] = counts.get(slot, 0) + 1
        return counts

    def describe(self) -> str:  # pragma: no cover - display only
        flags = []
        if self.is_superflex:
            flags.append("Superflex")
        if self.te_premium:
            flags.append(f"TE premium (+{self.te_premium:g})")
        # Note the league's own scoring; valuations always use full PPR.
        flags.append(f"{self.ppr:g} PPR scoring")
        return (
            f"{self.name} ({self.season}) — {self.num_teams} teams, "
            f"{self.starter_count} starters + {self.bench_slots} bench "
            f"+ {self.taxi_slots} taxi. {', '.join(flags)}"
        )


@dataclass(slots=True)
class TeamRoster:
    """One existing team's assets, before any normalization."""

    roster_id: int
    team_name: str
    owner_id: str | None = None
    display_name: str | None = None
    assets: list[Asset] = field(default_factory=list)

    def _by_group(self, group: AssetGroup) -> list[Asset]:
        return [a for a in self.assets if a.group is group]

    @property
    def active(self) -> list[Asset]:
        return self._by_group(AssetGroup.ACTIVE)

    @property
    def taxi(self) -> list[Asset]:
        return self._by_group(AssetGroup.TAXI)

    @property
    def reserve(self) -> list[Asset]:
        return self._by_group(AssetGroup.RESERVE)

    @property
    def picks(self) -> list[Asset]:
        return self._by_group(AssetGroup.PICK)

    @property
    def players(self) -> list[Asset]:
        return [a for a in self.assets if a.is_player]

    def sorted_assets(self, assets: Sequence[Asset] | None = None) -> list[Asset]:
        pool = list(self.assets if assets is None else assets)
        return sorted(pool, key=lambda a: (-a.value, a.name))

    def remove(self, asset_ids: Iterable[str]) -> None:
        drop = set(asset_ids)
        self.assets = [a for a in self.assets if a.asset_id not in drop]

    def add(self, asset: Asset) -> None:
        self.assets.append(asset.with_roster(self.roster_id))
