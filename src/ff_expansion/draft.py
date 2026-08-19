"""Expansion draft simulation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from .config import DraftOrder, RosterTarget
from .models import (
    SLOT_ELIGIBILITY,
    Asset,
    AssetGroup,
    LeagueSettings,
    TeamRoster,
    total_value,
)
from .scenarios import ExposurePlan
from .teams import optimal_lineup

__all__ = [
    "DEVELOPMENT_POOL",
    "FREE_AGENCY_POOL",
    "GAP_DONATION_POOL",
    "LINEUP_POOL",
    "DraftResult",
    "DraftSelection",
    "expansion_roster_ids",
    "simulate_expansion_draft",
]

#: How much a pick is favoured when it fills an unfilled starting slot.
DEFAULT_NEED_BONUS = 1.15

#: Pool indices for :meth:`~ff_expansion.config.DraftOrder.sequence`. Each pool
#: the expansion teams pick from starts with a different team, so whoever opens
#: the lineup draft does not also open the development round or free agency.
LINEUP_POOL = 0
DEVELOPMENT_POOL = 1
FREE_AGENCY_POOL = 2
GAP_DONATION_POOL = 3


def expansion_roster_ids(existing: Sequence[int], count: int) -> list[int]:
    """Roster ids for the new teams, continuing on from the existing ones."""
    start = (max(existing) if existing else 0) + 1
    return list(range(start, start + count))


@dataclass(frozen=True, slots=True)
class DraftSelection:
    """One expansion-draft pick."""

    overall: int
    round: int
    pick_in_round: int
    expansion_roster_id: int
    expansion_team_name: str
    asset: Asset
    from_roster_id: int | None
    from_team_name: str

    def as_row(self) -> dict[str, object]:
        return {
            "overall": self.overall,
            "round": self.round,
            "pick_in_round": self.pick_in_round,
            "expansion_team": self.expansion_team_name,
            "player": self.asset.name,
            "position": self.asset.position,
            "value": self.asset.value,
            "from_team": self.from_team_name,
            "from_roster_id": self.from_roster_id,
        }


@dataclass(slots=True)
class DraftResult:
    """Everything that came out of the draft."""

    selections: list[DraftSelection] = field(default_factory=list)
    expansion_rosters: list[TeamRoster] = field(default_factory=list)
    remaining_rosters: list[TeamRoster] = field(default_factory=list)
    """The existing teams with drafted players (and donations) removed."""
    undrafted: list[Asset] = field(default_factory=list)
    """Exposed assets nobody took."""
    donations: dict[int, list[Asset]] = field(default_factory=dict)
    """Donated picks/taxi, keyed by receiving expansion roster id."""
    development: dict[int, list[Asset]] = field(default_factory=dict)
    """Development-slot assets drafted after the lineups, by expansion roster id.

    Held outside the active roster — players as taxi, picks as picks — so they
    never count toward starter or bench value. They are still losses for the
    team that nominated them.
    """
    gap_donations: dict[int, list[Asset]] = field(default_factory=dict)
    """Synthetic top-up picks, keyed by receiving expansion roster id.

    Populated after the fact by
    :func:`~ff_expansion.reporting.apply_protection_gap_donation` for
    protect-style scenarios: the average pick each existing team would owe to
    close the post-draft starting-lineup gap. Not real picks anyone currently
    holds — a hypothetical, priced from the gap itself — so they are tracked
    separately from :attr:`donations` and never touch a real roster.
    """
    target_roster_size: int = 0
    plan_name: str = ""

    def losses_by_team(self) -> dict[int, list[Asset]]:
        """Assets each existing team gave up — drafted plus donated."""
        losses: dict[int, list[Asset]] = {}
        for sel in self.selections:
            if sel.from_roster_id is None:
                continue
            losses.setdefault(sel.from_roster_id, []).append(sel.asset)
        for source in (self.donations, self.development, self.gap_donations):
            for assets in source.values():
                for asset in assets:
                    if asset.roster_id is not None:
                        losses.setdefault(asset.roster_id, []).append(asset)
        return losses

    def loss_order(self) -> list[int]:
        """Existing roster ids ordered by when they first lost a player.

        Used to seed the post-draft free-agency order: whoever was hit first
        picks first.
        """
        seen: list[int] = []
        for sel in sorted(self.selections, key=lambda s: s.overall):
            if sel.from_roster_id is not None and sel.from_roster_id not in seen:
                seen.append(sel.from_roster_id)
        return seen


def _slot_eligibility(slot: str) -> frozenset[str]:
    return SLOT_ELIGIBILITY.get(slot, SLOT_ELIGIBILITY["SUPER_FLEX"])


def _unfilled_positions(roster: list[Asset], settings: LeagueSettings) -> set[str]:
    """Positions that would fill a currently-empty starting slot."""
    needed: set[str] = set()
    for slot in optimal_lineup(roster, settings).unfilled:
        needed |= _slot_eligibility(slot)
    return needed


def _can_still_fill_lineup(
    roster: list[Asset],
    pool: Sequence[Asset],
    picks_left: int,
    settings: LeagueSettings,
) -> bool:
    """Could this roster still fill every starting slot with ``picks_left`` picks?

    Guards against the greedy spending its last picks on a flex-eligible player
    while a scarce slot (a second RB, say) goes begging. Unfilled slots are
    matched against the pool most-restrictive first, which is exact for
    Sleeper's nested eligibility sets.
    """
    unfilled = optimal_lineup(roster, settings).unfilled
    if len(unfilled) > picks_left:
        return False
    used: set[int] = set()
    for slot in sorted(unfilled, key=lambda s: len(_slot_eligibility(s))):
        allowed = _slot_eligibility(slot)
        match = next(
            (i for i, a in enumerate(pool) if i not in used and a.position in allowed),
            None,
        )
        if match is None:
            return False
        used.add(match)
    return True


def _within_position_limits(
    candidates: Sequence[Asset],
    current_players: Sequence[Asset],
    limits: Mapping[str, int],
) -> list[Asset]:
    """Candidates at a position the team has not already filled up on.

    This models how a manager actually builds a lineup, not a rule of the
    draft. Taking the best asset on the board will happily start three tight
    ends in a lineup with a TE slot and two flexes, because a flex is
    TE-eligible and the board does not care what the roster already looks
    like; nobody drafts that way. Capping the position leaves the flexes to
    backs and receivers, which is what a real team would do.

    Positions absent from ``limits`` are uncapped.
    """
    taken = Counter(a.position for a in current_players)
    return [
        a
        for a in candidates
        if limits.get(a.position) is None or taken[a.position] < limits[a.position]
    ]


def simulate_expansion_draft(
    plan: ExposurePlan,
    rosters: Sequence[TeamRoster],
    settings: LeagueSettings,
    *,
    new_teams: int,
    roster_target: RosterTarget | None = None,
    draft_order: DraftOrder | None = None,
    max_losses_per_team: int | None = None,
    need_bonus: float = DEFAULT_NEED_BONUS,
    position_limits: Mapping[str, int] | None = None,
    team_names: Sequence[str] | None = None,
) -> DraftResult:
    """Run the expansion draft against an :class:`ExposurePlan`.

    Expansion teams take the highest-value available asset, nudged toward
    players who fill an empty starting slot, and hard-constrained to fill their
    lineup once they have only as many picks left as they have empty slots.

    ``max_losses_per_team`` caps how many players any single existing team can
    lose; once a team hits the cap its remaining exposed players are pulled off
    the board. ``None`` means no cap.

    ``position_limits`` caps how many players at a position one expansion team
    will draft — ``{"TE": 1}`` stops a flex-eligible position being stacked
    just because the board says so (see :func:`_within_position_limits`). The
    cap is a preference, not a hard rule: if honouring it would leave nothing
    to pick, it yields rather than stalling the draft.
    """
    roster_target = roster_target or RosterTarget.full()
    draft_order = draft_order or DraftOrder()

    target_size = roster_target.resolve(
        starter_count=settings.starter_count,
        active_roster_size=settings.normalized_roster_size,
    )
    existing_ids = [r.roster_id for r in rosters]
    new_ids = expansion_roster_ids(existing_ids, new_teams)
    names = (
        list(team_names)
        if team_names
        else [f"Expansion {i + 1}" for i in range(new_teams)]
    )
    team_name_by_id = {r.roster_id: r.team_name for r in rosters}

    expansion = [
        TeamRoster(roster_id=rid, team_name=name)
        for rid, name in zip(new_ids, names, strict=True)
    ]

    # Donations are handed over before the draft, spread snake-style by value so
    # the new teams start out even.
    donations = _distribute_donations(plan, expansion, draft_order)
    for team in expansion:
        for asset in donations.get(team.roster_id, []):
            team.add(asset)

    available = plan.pool()
    losses_count: dict[int, int] = dict.fromkeys(existing_ids, 0)

    order = draft_order.sequence(new_teams, target_size, pool=LINEUP_POOL)
    selections: list[DraftSelection] = []
    overall = 0
    picks_taken = dict.fromkeys(new_ids, 0)

    for slot_index, team_index in enumerate(order):
        team = expansion[team_index]
        if picks_taken[team.roster_id] >= target_size:
            continue

        candidates = [
            a
            for a in available
            if a.roster_id is None
            or max_losses_per_team is None
            or losses_count.get(a.roster_id, 0) < max_losses_per_team
        ]
        if not candidates:
            break

        current_players = [a for a in team.assets if a.is_player]
        if position_limits:
            candidates = (
                _within_position_limits(candidates, current_players, position_limits)
                or candidates
            )
        picks_left = target_size - len(current_players)
        unfilled = optimal_lineup(current_players, settings).unfilled
        needed = set()
        for slot in unfilled:
            needed |= _slot_eligibility(slot)

        # Only pay for the feasibility check when the lineup is close to being
        # squeezed; earlier in the draft any pick still leaves room.
        viable = candidates
        if unfilled and picks_left <= len(unfilled) + 1:
            viable = [
                a
                for a in candidates
                if _can_still_fill_lineup(
                    [*current_players, a],
                    [c for c in candidates if c.asset_id != a.asset_id],
                    picks_left - 1,
                    settings,
                )
            ] or candidates

        pick = _choose(viable, needed, must_fill=bool(unfilled), need_bonus=need_bonus)
        if pick is None:
            break

        available = [a for a in available if a.asset_id != pick.asset_id]
        if pick.roster_id is not None:
            losses_count[pick.roster_id] = losses_count.get(pick.roster_id, 0) + 1

        team.add(pick.with_group(AssetGroup.ACTIVE))
        picks_taken[team.roster_id] += 1
        overall += 1
        selections.append(
            DraftSelection(
                overall=overall,
                round=slot_index // new_teams + 1,
                pick_in_round=slot_index % new_teams + 1,
                expansion_roster_id=team.roster_id,
                expansion_team_name=team.team_name,
                asset=pick,
                from_roster_id=pick.roster_id,
                from_team_name=team_name_by_id.get(pick.roster_id or -1, "—"),
            )
        )

    # Development assets go last, once every lineup is filled: they are future
    # value, not lineup help, so spending an early pick on one would be wrong.
    development = _distribute_development(plan, expansion, draft_order)
    for team in expansion:
        for asset in development.get(team.roster_id, []):
            team.add(asset)

    taken_ids = {s.asset.asset_id for s in selections}
    donated_ids = {a.asset_id for assets in donations.values() for a in assets}
    development_ids = {a.asset_id for assets in development.values() for a in assets}
    gone = taken_ids | donated_ids | development_ids

    remaining = [
        replace(r, assets=[a for a in r.assets if a.asset_id not in gone])
        for r in rosters
    ]

    return DraftResult(
        selections=selections,
        expansion_rosters=expansion,
        remaining_rosters=remaining,
        undrafted=[a for a in plan.pool() if a.asset_id not in gone],
        donations=donations,
        development=development,
        target_roster_size=target_size,
        plan_name=plan.name,
    )


def _choose(
    candidates: Sequence[Asset],
    needed: set[str],
    *,
    must_fill: bool,
    need_bonus: float,
) -> Asset | None:
    """Best available, weighted by positional need."""
    pool = candidates
    if must_fill and needed:
        constrained = [a for a in candidates if a.position in needed]
        if constrained:
            pool = constrained

    def score(asset: Asset) -> tuple[float, str]:
        bonus = need_bonus if asset.position in needed else 1.0
        return (-asset.value * bonus, asset.name)

    return min(pool, key=score) if pool else None


def _distribute_donations(
    plan: ExposurePlan, expansion: Sequence[TeamRoster], draft_order: DraftOrder
) -> dict[int, list[Asset]]:
    """Spread donated picks/taxi across the expansion teams, best-first snake.

    Keeps each asset's original ``roster_id`` (the donating existing team) in
    the returned dict, even though :meth:`TeamRoster.add` will stamp its own
    copy with the receiving team's id when it lands on a roster — the asset
    referenced here is a separate, frozen instance, and it is this one
    :meth:`DraftResult.losses_by_team` reads to credit the right team. Rewriting
    it to the receiver here (as an earlier version did) silently broke that
    attribution: every donated asset counted as a loss for the team that
    *received* it instead of the team that gave it up.
    """
    donations = sorted(plan.donations(), key=lambda a: (-a.value, a.name))
    out: dict[int, list[Asset]] = {t.roster_id: [] for t in expansion}
    if not donations or not expansion:
        return out

    n = len(expansion)
    rounds = -(-len(donations) // n)
    order = replace(draft_order, randomize_first_round=False).sequence(n, rounds)
    for asset, team_index in zip(donations, order, strict=False):
        team = expansion[team_index]
        out[team.roster_id].append(asset)
    return out


def _distribute_development(
    plan: ExposurePlan, expansion: Sequence[TeamRoster], draft_order: DraftOrder
) -> dict[int, list[Asset]]:
    """Share the development nominations out, best first, in draft order.

    Every nominated extra is taken — the whole point of the slot is that these
    assets change hands — so this is a distribution rather than a selection.
    Players land on the taxi squad and picks stay picks, which keeps them out
    of the starter/bench maths downstream.
    """
    assets = plan.development_pool()
    out: dict[int, list[Asset]] = {t.roster_id: [] for t in expansion}
    if not assets or not expansion:
        return out

    n = len(expansion)
    rounds = -(-len(assets) // n)
    order = replace(draft_order, randomize_first_round=False).sequence(
        n, rounds, pool=DEVELOPMENT_POOL
    )
    for asset, team_index in zip(assets, order, strict=False):
        team = expansion[team_index]
        group = AssetGroup.PICK if asset.is_pick else AssetGroup.TAXI
        out[team.roster_id].append(asset.with_group(group))
    return out


def draft_value_by_team(result: DraftResult) -> dict[int, float]:
    """Total drafted value per expansion roster id."""
    out: dict[int, float] = {t.roster_id: 0.0 for t in result.expansion_rosters}
    for sel in result.selections:
        out[sel.expansion_roster_id] = (
            out.get(sel.expansion_roster_id, 0.0) + sel.asset.value
        )
    for rid, assets in result.donations.items():
        out[rid] = out.get(rid, 0.0) + total_value(assets)
    return out
