"""Post-draft free agency.

The expansion teams get first crack at the free-agent pool to round out their
rosters. Once they are full, the existing teams replace what they lost, in the
order their players came off the board — the team hit first picks first.

Expansion signings are also shaped to look like a manager building a roster
from scratch rather than a pure value-maximizer: ``position_limits`` caps how
deep any one position can go, and ``min_new_positions`` prefers covering a
position nobody has been signed at yet over stacking a second one at another.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .config import DraftOrder
from .draft import FREE_AGENCY_POOL, DraftResult, expansion_roster_ids
from .models import SLOT_ELIGIBILITY, Asset, AssetGroup, LeagueSettings, TeamRoster
from .teams import optimal_lineup

__all__ = [
    "DEFAULT_POSITION_LIMITS",
    "FreeAgencyResult",
    "FreeAgentSigning",
    "build_free_agent_rosters",
    "run_free_agency",
]

#: Hard ceiling on how many players an expansion roster may hold at a position
#: once free agency ends, checked against the whole roster (drafted plus
#: signed) rather than just this session's signings. A position missing from
#: the mapping is uncapped. Pass ``position_limits={}`` to ``run_free_agency``
#: to disable the caps entirely.
DEFAULT_POSITION_LIMITS: dict[str, int] = {"QB": 5, "TE": 4}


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

    def value_added(self) -> dict[int, float]:
        """Total signed value per roster id, expansion and existing alike."""
        out: dict[int, float] = {}
        for signing in self.signings:
            out[signing.roster_id] = (
                out.get(signing.roster_id, 0.0) + signing.asset.value
            )
        return out

    def value_added_by_phase(self) -> dict[str, float]:
        """Total signed value for each phase: ``"expansion"`` and ``"existing"``."""
        out: dict[str, float] = {"expansion": 0.0, "existing": 0.0}
        for signing in self.signings:
            out[signing.phase] = out.get(signing.phase, 0.0) + signing.asset.value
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


def _position_counts(roster: TeamRoster) -> dict[str, int]:
    """Per-position counts of the active roster (drafted plus signed players).

    Same group filter as :func:`_active_count`, so a cap means "of the roster
    spots that count toward the target" — not taxi players or picks the team
    happens to be holding.
    """
    counts: dict[str, int] = {}
    for a in roster.assets:
        if a.is_player and a.group in {AssetGroup.ACTIVE, AssetGroup.RESERVE}:
            counts[a.position] = counts.get(a.position, 0) + 1
    return counts


def _capped_positions(counts: dict[str, int], limits: dict[str, int]) -> frozenset[str]:
    """Positions where the roster has already reached its configured limit."""
    return frozenset(
        pos for pos, limit in limits.items() if counts.get(pos, 0) >= limit
    )


def _best_available(
    pool: list[Asset],
    needed: set[str],
    *,
    need_bonus: float,
    exclude: frozenset[str] = frozenset(),
    prefer: frozenset[str] = frozenset(),
) -> Asset | None:
    """Highest-value pick in ``pool``, weighted toward ``needed`` positions.

    ``exclude`` drops positions outright — a roster cap already hit, a hard
    constraint. ``prefer`` narrows the field to those positions when any are
    still available — a positional-coverage nudge; when none are, the full
    (``exclude``-filtered) pool is used instead, so the coverage preference
    never stalls a pick that could otherwise be made.
    """
    candidates = [a for a in pool if a.position not in exclude]
    if prefer:
        narrowed = [a for a in candidates if a.position in prefer]
        if narrowed:
            candidates = narrowed
    if not candidates:
        return None

    def score(asset: Asset) -> tuple[float, str]:
        bonus = need_bonus if asset.position in needed else 1.0
        return (-asset.value * bonus, asset.name)

    return min(candidates, key=score)


def _fill_from_free_agency(
    expansion: list[TeamRoster],
    pool: list[Asset],
    settings: LeagueSettings,
    *,
    draft_order: DraftOrder,
    target: int,
    need_bonus: float,
    position_limits: dict[str, int],
    min_new_positions: Sequence[str],
    apply_need_bonus: bool = True,
    order_start: int = 0,
) -> tuple[list[FreeAgentSigning], int]:
    """Alternate picks from ``pool`` into ``expansion`` (both mutated) until
    every roster reaches ``target`` active players or the pool runs out.

    This is phase 1 of :func:`run_free_agency` — signing expansion teams
    before existing teams replace their losses — pulled out so
    :func:`build_free_agent_rosters` can reuse the exact same rules against
    rosters that start empty rather than partly filled by a draft.

    ``apply_need_bonus`` controls whether picks are weighted toward whatever
    would fill an unfilled *starting* slot (:func:`_needed_positions`). That
    weighting makes sense when the roster being built is a real lineup+bench;
    it makes no sense when the team is only ever filling bench spots (there is
    no lineup to complete), so callers building bench-only rosters should pass
    ``False`` and let need-agnostic best-available-with-caps drive the picks.

    Returns the signings made and the next ``order`` value a caller should
    continue numbering from.
    """
    coverage_targets = frozenset(min_new_positions)
    signings: list[FreeAgentSigning] = []
    order_counter = order_start

    needs = {t.roster_id: max(0, target - _active_count(t)) for t in expansion}
    signed_positions: dict[int, set[str]] = {t.roster_id: set() for t in expansion}
    # Every team gets exactly `rounds` turns below, and — since a hit-the-cap
    # miss just skips that team's turn rather than consuming a pool asset —
    # any team still short of its need on a given turn is guaranteed a pick as
    # long as *some* uncapped free agent remains for it. So this is the same
    # round count the unconstrained version used; the caps/coverage rules
    # below never cost a team turns it needs, only which asset fills them.
    rounds = max(needs.values(), default=0)
    if not rounds:
        return signings, order_counter

    sequence = draft_order.sequence(len(expansion), rounds, pool=FREE_AGENCY_POOL)
    for team_index in sequence:
        if not pool:
            break
        team = expansion[team_index]
        if needs[team.roster_id] <= 0:
            continue
        capped = _capped_positions(_position_counts(team), position_limits)
        uncovered = coverage_targets - signed_positions[team.roster_id]
        needed = _needed_positions(team, settings) if apply_need_bonus else set()
        pick = _best_available(
            pool,
            needed,
            need_bonus=need_bonus,
            exclude=capped,
            prefer=uncovered,
        )
        if pick is None:
            # Every free agent left is at a position this team is capped
            # on. Leave the turn for someone else instead of stopping the
            # whole phase — another team may still have room to sign.
            continue
        pool.remove(pick)
        team.add(pick.with_group(AssetGroup.ACTIVE))
        needs[team.roster_id] -= 1
        if pick.position:
            signed_positions[team.roster_id].add(pick.position)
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
    return signings, order_counter


def build_free_agent_rosters(
    free_agents: Sequence[Asset],
    settings: LeagueSettings,
    *,
    n_teams: int,
    target: int,
    draft_order: DraftOrder | None = None,
    position_limits: dict[str, int] | None = None,
    min_new_positions: Sequence[str] = ("QB", "RB", "WR", "TE"),
    need_bonus: float = 1.15,
    apply_need_bonus: bool = True,
    existing_roster_ids: Sequence[int] = (),
    names: Sequence[str] | None = None,
) -> FreeAgencyResult:
    """Fill ``n_teams`` brand-new expansion rosters straight from free agency.

    There is no expansion draft here — every roster starts empty, and free
    agency alone fills each one up to ``target`` active players, alternating
    picks in ``draft_order`` exactly the way :func:`run_free_agency`'s
    expansion phase does (same position caps, same positional-coverage
    preference). Useful on its own to answer "how strong would the new teams
    be if they got nothing but the waiver wire?" — a floor on expansion-team
    strength, independent of whatever draft or dispersal mechanism is used.

    ``existing_roster_ids`` should be the real league's roster ids when this
    is used alongside real data, so the synthetic rosters get ids via the same
    :func:`~ff_expansion.draft.expansion_roster_ids` scheme
    :func:`~ff_expansion.draft.simulate_expansion_draft` uses and never
    collide with a real roster. Left empty (the default), ids start at 1 —
    fine for standalone use (e.g. in tests) where nothing else shares the
    numbering.

    ``names`` defaults to ``"Expansion 1"``, ``"Expansion 2"``, ... , matching
    the naming :func:`~ff_expansion.draft.simulate_expansion_draft` uses.

    The returned :class:`FreeAgencyResult` has no ``existing_rosters`` and no
    ``"existing"``-phase signings — this models expansion teams in isolation,
    not a full draft-plus-free-agency scenario.
    """
    draft_order = draft_order or DraftOrder()
    position_limits = (
        DEFAULT_POSITION_LIMITS if position_limits is None else position_limits
    )

    new_ids = expansion_roster_ids(existing_roster_ids, n_teams)
    team_names = (
        list(names)
        if names is not None
        else [f"Expansion {i + 1}" for i in range(n_teams)]
    )
    if len(team_names) != n_teams:
        raise ValueError("names must have exactly n_teams entries")

    expansion = [
        TeamRoster(roster_id=rid, team_name=name)
        for rid, name in zip(new_ids, team_names, strict=True)
    ]

    pool = sorted(free_agents, key=lambda a: (-a.value, a.name))
    signings, _ = _fill_from_free_agency(
        expansion,
        pool,
        settings,
        draft_order=draft_order,
        target=target,
        need_bonus=need_bonus,
        position_limits=position_limits,
        min_new_positions=min_new_positions,
        apply_need_bonus=apply_need_bonus,
    )

    return FreeAgencyResult(
        signings=signings,
        expansion_rosters=expansion,
        existing_rosters=[],
        remaining_pool=pool,
    )


def run_free_agency(
    result: DraftResult,
    free_agents: Sequence[Asset],
    settings: LeagueSettings,
    *,
    draft_order: DraftOrder | None = None,
    expansion_target: int | None = None,
    need_bonus: float = 1.15,
    max_signings_per_existing_team: int | None = None,
    position_limits: dict[str, int] | None = None,
    min_new_positions: Sequence[str] = ("QB", "RB", "WR", "TE"),
) -> FreeAgencyResult:
    """Fill rosters from the free-agent pool.

    Expansion teams sign first, in snake order, until each reaches
    ``expansion_target`` active players (defaults to a full active roster).
    Existing teams then sign one-for-one replacements for the players they
    lost, ordered by :meth:`DraftResult.loss_order`.

    Two rules shape *how* an expansion team fills that bench out, so free
    agency reads like a manager building a roster rather than a pure
    value-maximizer:

    - ``position_limits`` (default :data:`DEFAULT_POSITION_LIMITS`) hard-caps
      how many players a team may hold at a position, counting its whole
      roster — players drafted plus players already signed this phase, not
      just the pick being made. A position absent from the mapping is
      uncapped; pass ``position_limits={}`` to turn the caps off entirely.
    - ``min_new_positions`` (default ``("QB", "RB", "WR", "TE")``) is a soft
      preference: while a team hasn't signed a free agent at one of these
      positions yet, its next pick is restricted to the positions it still
      lacks, subject to availability and the caps above. Once every listed
      position is covered, picking reverts to best-available-with-need
      weighting. If the only free agents left at an uncovered position are
      gone, the restriction falls away rather than stalling the team's pick.

    Existing-team replacement signings are not subject to either rule — those
    teams are making up specific losses, not building a roster from scratch.
    """
    draft_order = draft_order or DraftOrder()
    target = expansion_target or settings.normalized_roster_size
    position_limits = (
        DEFAULT_POSITION_LIMITS if position_limits is None else position_limits
    )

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
    phase1_signings, order_counter = _fill_from_free_agency(
        expansion,
        pool,
        settings,
        draft_order=draft_order,
        target=target,
        need_bonus=need_bonus,
        position_limits=position_limits,
        min_new_positions=min_new_positions,
        order_start=order_counter,
    )
    signings.extend(phase1_signings)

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
