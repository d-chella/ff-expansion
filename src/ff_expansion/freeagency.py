"""Post-draft free agency.

The expansion teams get first crack at the free-agent pool to round out their
rosters. Once they are full, the existing teams replace what they lost, in the
order their players came off the board — the team hit first picks first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .config import DraftOrder
from .draft import DraftResult
from .models import SLOT_ELIGIBILITY, Asset, AssetGroup, LeagueSettings, TeamRoster
from .teams import optimal_lineup

__all__ = ["FreeAgencyResult", "FreeAgentSigning", "run_free_agency"]


@dataclass(frozen=True, slots=True)
class FreeAgentSigning:
    order: int
    roster_id: int
    team_name: str
    asset: Asset
    phase: str
    """``"expansion"`` or ``"existing"``."""

    def as_row(self) -> dict[str, object]:
        return {
            "order": self.order,
            "phase": self.phase,
            "team_name": self.team_name,
            "roster_id": self.roster_id,
            "player": self.asset.name,
            "position": self.asset.position,
            "value": self.asset.value,
        }


@dataclass(slots=True)
class FreeAgencyResult:
    signings: list[FreeAgentSigning] = field(default_factory=list)
    expansion_rosters: list[TeamRoster] = field(default_factory=list)
    existing_rosters: list[TeamRoster] = field(default_factory=list)
    remaining_pool: list[Asset] = field(default_factory=list)

    @property
    def all_rosters(self) -> list[TeamRoster]:
        return [*self.existing_rosters, *self.expansion_rosters]

    def by_team(self) -> dict[int, list[Asset]]:
        out: dict[int, list[Asset]] = {}
        for signing in self.signings:
            out.setdefault(signing.roster_id, []).append(signing.asset)
        return out


def _active_count(roster: TeamRoster) -> int:
    return sum(
        1
        for a in roster.assets
        if a.is_player and a.group in {AssetGroup.ACTIVE, AssetGroup.RESERVE}
    )


def _needed_positions(roster: TeamRoster, settings: LeagueSettings) -> set[str]:
    players = [a for a in roster.assets if a.is_player and a.group is AssetGroup.ACTIVE]
    needed: set[str] = set()
    for slot in optimal_lineup(players, settings).unfilled:
        needed |= SLOT_ELIGIBILITY.get(slot, frozenset())
    return needed


def _best_available(
    pool: list[Asset], needed: set[str], *, need_bonus: float
) -> Asset | None:
    if not pool:
        return None

    def score(asset: Asset) -> tuple[float, str]:
        bonus = need_bonus if asset.position in needed else 1.0
        return (-asset.value * bonus, asset.name)

    return min(pool, key=score)


def run_free_agency(
    result: DraftResult,
    free_agents: Sequence[Asset],
    settings: LeagueSettings,
    *,
    draft_order: DraftOrder | None = None,
    expansion_target: int | None = None,
    need_bonus: float = 1.15,
    max_signings_per_existing_team: int | None = None,
) -> FreeAgencyResult:
    """Fill rosters from the free-agent pool.

    Expansion teams sign first, in snake order, until each reaches
    ``expansion_target`` active players (defaults to a full active roster).
    Existing teams then sign one-for-one replacements for the players they
    lost, ordered by :meth:`DraftResult.loss_order`.
    """
    draft_order = draft_order or DraftOrder()
    target = expansion_target or settings.normalized_roster_size

    pool = sorted(free_agents, key=lambda a: (-a.value, a.name))
    signings: list[FreeAgentSigning] = []
    order_counter = 0

    expansion = [
        TeamRoster(
            roster_id=r.roster_id,
            team_name=r.team_name,
            owner_id=r.owner_id,
            display_name=r.display_name,
            assets=list(r.assets),
        )
        for r in result.expansion_rosters
    ]

    # --- Phase 1: expansion teams fill out their rosters ------------------
    needs = {t.roster_id: max(0, target - _active_count(t)) for t in expansion}
    rounds = max(needs.values(), default=0)
    if rounds:
        sequence = draft_order.sequence(len(expansion), rounds)
        for team_index in sequence:
            team = expansion[team_index]
            if needs[team.roster_id] <= 0:
                continue
            pick = _best_available(
                pool, _needed_positions(team, settings), need_bonus=need_bonus
            )
            if pick is None:
                break
            pool.remove(pick)
            team.add(pick.with_group(AssetGroup.ACTIVE))
            needs[team.roster_id] -= 1
            order_counter += 1
            signings.append(
                FreeAgentSigning(
                    order=order_counter,
                    roster_id=team.roster_id,
                    team_name=team.team_name,
                    asset=pick,
                    phase="expansion",
                )
            )

    # --- Phase 2: existing teams replace what they lost --------------------
    existing = [
        TeamRoster(
            roster_id=r.roster_id,
            team_name=r.team_name,
            owner_id=r.owner_id,
            display_name=r.display_name,
            assets=list(r.assets),
        )
        for r in result.remaining_rosters
    ]
    by_id = {t.roster_id: t for t in existing}

    losses = result.losses_by_team()
    player_losses = {
        rid: sum(1 for a in assets if a.is_player) for rid, assets in losses.items()
    }
    if max_signings_per_existing_team is not None:
        player_losses = {
            rid: min(n, max_signings_per_existing_team)
            for rid, n in player_losses.items()
        }

    priority = [rid for rid in result.loss_order() if player_losses.get(rid, 0) > 0]
    priority += [rid for rid in player_losses if rid not in priority]

    remaining_needs = dict(player_losses)
    while any(n > 0 for n in remaining_needs.values()) and pool:
        progressed = False
        for rid in priority:
            if remaining_needs.get(rid, 0) <= 0:
                continue
            team = by_id.get(rid)
            if team is None:
                remaining_needs[rid] = 0
                continue
            pick = _best_available(
                pool, _needed_positions(team, settings), need_bonus=need_bonus
            )
            if pick is None:
                break
            pool.remove(pick)
            team.add(pick.with_group(AssetGroup.ACTIVE))
            remaining_needs[rid] -= 1
            progressed = True
            order_counter += 1
            signings.append(
                FreeAgentSigning(
                    order=order_counter,
                    roster_id=rid,
                    team_name=team.team_name,
                    asset=pick,
                    phase="existing",
                )
            )
        if not progressed:
            break

    return FreeAgencyResult(
        signings=signings,
        expansion_rosters=expansion,
        existing_rosters=existing,
        remaining_pool=pool,
    )
