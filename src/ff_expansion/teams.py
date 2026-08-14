"""Optimal starting lineups and per-team value breakdowns."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .models import (
    SLOT_ELIGIBILITY,
    Asset,
    AssetGroup,
    LeagueSettings,
    TeamRoster,
    total_value,
)
from .valuation import normalize_roster

__all__ = ["Lineup", "TeamValuation", "optimal_lineup", "value_team", "value_teams"]


def _eligible(slot: str, asset: Asset) -> bool:
    allowed = SLOT_ELIGIBILITY.get(slot)
    if allowed is None:
        # Unknown slot token (custom league): treat as an open flex.
        return asset.position is not None
    return asset.position in allowed


@dataclass(slots=True)
class Lineup:
    """A filled starting lineup plus whatever is left on the bench."""

    slots: list[tuple[str, Asset | None]] = field(default_factory=list)
    bench: list[Asset] = field(default_factory=list)

    @property
    def starters(self) -> list[Asset]:
        return [a for _, a in self.slots if a is not None]

    @property
    def starter_value(self) -> float:
        return total_value(self.starters)

    @property
    def bench_value(self) -> float:
        return total_value(self.bench)

    @property
    def unfilled(self) -> list[str]:
        return [slot for slot, a in self.slots if a is None]


def optimal_lineup(players: Sequence[Asset], settings: LeagueSettings) -> Lineup:
    """Fill the league's starting slots to maximize total starter value.

    Slots are filled most-restrictive first (fewest eligible positions), taking
    the highest-value eligible player at each step. Sleeper's slot eligibility
    sets are nested (``QB`` ⊂ ``SUPER_FLEX``, ``RB`` ⊂ ``FLEX`` ⊂
    ``SUPER_FLEX``), which is exactly the condition under which this greedy
    order is optimal.
    """
    available = sorted(players, key=lambda a: (-a.value, a.name))
    used: set[int] = set()

    indexed_slots = list(enumerate(settings.starter_slots))
    order = sorted(
        indexed_slots,
        key=lambda pair: (
            len(SLOT_ELIGIBILITY.get(pair[1], SLOT_ELIGIBILITY["FLEX"])),
            pair[1],
        ),
    )

    assigned: dict[int, Asset] = {}
    for index, slot in order:
        for i, asset in enumerate(available):
            if i in used or not _eligible(slot, asset):
                continue
            assigned[index] = asset
            used.add(i)
            break

    slots = [(slot, assigned.get(i)) for i, slot in indexed_slots]
    bench = [a for i, a in enumerate(available) if i not in used]
    bench.sort(key=lambda a: (-a.value, a.name))
    return Lineup(slots=slots, bench=bench)


@dataclass(slots=True)
class TeamValuation:
    """Every value figure we track for one team."""

    roster_id: int
    team_name: str
    lineup: Lineup
    normalized_players: list[Asset]
    taxi: list[Asset] = field(default_factory=list)
    picks: list[Asset] = field(default_factory=list)
    surplus: list[Asset] = field(default_factory=list)
    """Active players trimmed off during normalization."""

    @property
    def starters(self) -> list[Asset]:
        return self.lineup.starters

    @property
    def bench(self) -> list[Asset]:
        return self.lineup.bench

    @property
    def starter_value(self) -> float:
        return self.lineup.starter_value

    @property
    def bench_value(self) -> float:
        return self.lineup.bench_value

    @property
    def normalized_value(self) -> float:
        """Starters + bench of the normalized top-N roster."""
        return total_value(self.normalized_players)

    @property
    def taxi_value(self) -> float:
        return total_value(self.taxi)

    @property
    def pick_value(self) -> float:
        return total_value(self.picks)

    @property
    def surplus_value(self) -> float:
        return total_value(self.surplus)

    @property
    def total_value(self) -> float:
        """The team's value: the normalized top-N roster, and nothing else.

        Starters + bench only — identical to :attr:`normalized_value`. Taxi
        players, picks and surplus (active players trimmed off during
        normalization) are excluded, though each is still reported
        separately via :attr:`taxi_value`, :attr:`pick_value` and
        :attr:`surplus_value`. Use :attr:`full_value` for everything the team
        owns.
        """
        return self.normalized_value

    @property
    def full_value(self) -> float:
        """Everything the team owns: normalized roster, surplus, taxi and picks."""
        return (
            self.normalized_value
            + self.surplus_value
            + self.taxi_value
            + self.pick_value
        )

    @property
    def players(self) -> list[Asset]:
        return [*self.normalized_players, *self.surplus, *self.taxi]

    @property
    def extra_value(self) -> float:
        """Value held outside the active roster: taxi players plus picks.

        For an expansion team this is what the development slot handed over;
        for an existing team it is whatever taxi and picks they still hold. The
        same definition either way, so the two are comparable.
        """
        return self.taxi_value + self.pick_value

    @property
    def starter_plus_extra_value(self) -> float:
        """Starting lineup plus everything held outside the active roster."""
        return self.starter_value + self.extra_value

    @property
    def total_plus_extra_value(self) -> float:
        """Normalized roster plus everything held outside it."""
        return self.total_value + self.extra_value

    def as_row(self) -> dict[str, object]:
        return {
            "roster_id": self.roster_id,
            "team_name": self.team_name,
            "total_value": self.total_value,
            "starter_value": self.starter_value,
            "bench_value": self.bench_value,
            "taxi_value": self.taxi_value,
            "pick_value": self.pick_value,
            "extra_value": self.extra_value,
            "starter_plus_extra": self.starter_plus_extra_value,
            "total_plus_extra": self.total_plus_extra_value,
            "full_value": self.full_value,
            "n_starters": len(self.starters),
            "n_bench": len(self.bench),
            "n_taxi": len(self.taxi),
            "n_picks": len(self.picks),
        }


def value_team(
    roster: TeamRoster,
    settings: LeagueSettings,
    *,
    replacement_value: float = 0.0,
) -> TeamValuation:
    """Normalize a roster and compute its lineup/bench/taxi/pick values."""
    normalized = normalize_roster(roster, settings, replacement_value=replacement_value)
    kept_ids = {a.asset_id for a in normalized}
    surplus = [
        a
        for a in roster.assets
        if a.is_player
        and a.group in {AssetGroup.ACTIVE, AssetGroup.RESERVE}
        and a.asset_id not in kept_ids
    ]
    return TeamValuation(
        roster_id=roster.roster_id,
        team_name=roster.team_name,
        lineup=optimal_lineup(normalized, settings),
        normalized_players=normalized,
        taxi=list(roster.taxi),
        picks=list(roster.picks),
        surplus=surplus,
    )


def value_teams(
    rosters: Iterable[TeamRoster],
    settings: LeagueSettings,
    *,
    replacement_value: float = 0.0,
) -> list[TeamValuation]:
    return [
        value_team(r, settings, replacement_value=replacement_value) for r in rosters
    ]
