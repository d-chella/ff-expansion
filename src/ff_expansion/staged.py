"""Staged expansion draft: protection rounds interleaved with draft rounds.

The rules in :mod:`ff_expansion.scenarios` fix what each team exposes once, up
front, and then run a single draft against it. This module models the other
shape a real expansion draft takes: the original teams protect an opening set,
the expansion teams draft a few players, the original teams protect *again* in
light of what just happened, and so on.

Two rules make it work:

- **Loss parity.** The moment a player is taken from an original team, that
  team is off the board until every other team has lost as many. Losses are
  therefore dealt in cycles — with six original teams, every sixth pick
  completes a cycle and everybody is back in play — so the damage is spread by
  construction rather than landing on whoever happened to expose the best
  players. Each :class:`DraftRound` can add a cap on top, though with the round
  sized to a whole number of cycles parity already produces it.
- **Interleaved protection.** Between draft rounds every original team pulls
  more players off the table. Protecting later is worth more than protecting
  early, because by then a manager knows which of their players survived.

The output is an ordinary :class:`~ff_expansion.draft.DraftResult`, so every
existing report, chart and gap calculation works unchanged; the staged detail
(who protected whom, and when) rides alongside in :class:`StagedDraftResult`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from .config import DraftOrder
from .draft import (
    DEFAULT_NEED_BONUS,
    LINEUP_POOL,
    DraftResult,
    DraftSelection,
    _choose,
    _distribute_development,
    _distribute_donations,
    _slot_eligibility,
    expansion_roster_ids,
)
from .models import Asset, AssetGroup, LeagueSettings, TeamRoster, total_value
from .scenarios import ExposurePlan
from .teams import optimal_lineup

__all__ = [
    "DraftRound",
    "ProtectRound",
    "ProtectionEvent",
    "Stage",
    "StagedDraftResult",
    "StagedFormat",
    "simulate_staged_draft",
]


@dataclass(frozen=True, slots=True)
class DraftRound:
    """One draft round: ``picks_per_team`` picks for each expansion team.

    ``max_losses_per_team`` caps how many players any single original team can
    lose *in this round*; the cap resets when the next round starts. Left as
    ``None`` it is the even share — with two expansion teams taking three
    players each out of six original rosters, one player per team.

    The cap is a ceiling on top of the loss parity the draft always enforces
    (see :func:`simulate_staged_draft`), not a substitute for it. Where a round
    is a whole number of parity cycles — its picks divide evenly by the number
    of original teams — parity already hands out exactly this many losses and
    the cap never binds. It is here for rounds that do not divide evenly, and
    for callers who want a tighter limit than parity gives.
    """

    picks_per_team: int
    max_losses_per_team: int | None = None

    def __post_init__(self) -> None:
        if self.picks_per_team < 1:
            raise ValueError("DraftRound.picks_per_team must be >= 1")

    def cap(self, *, new_teams: int, n_existing_teams: int) -> int | None:
        """How many players one original team may lose in this round.

        Doubles as the description of what parity works out to: a three-pick
        round shared between two expansion teams is six players out of six
        rosters, so one each.
        """
        if self.max_losses_per_team is not None:
            return self.max_losses_per_team
        if n_existing_teams <= 0:
            return None
        return math.ceil(self.picks_per_team * new_teams / n_existing_teams)

    @property
    def label(self) -> str:
        return f"draft {self.picks_per_team}"


@dataclass(frozen=True, slots=True)
class ProtectRound:
    """One protection round: every original team pulls ``count`` more players.

    Managers protect the most valuable players they still have on the table.
    Nothing in the draft is reversed — a player already taken is gone — so a
    protection round only shields what survived the rounds before it.
    """

    count: int = 1

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("ProtectRound.count must be >= 1")

    @property
    def label(self) -> str:
        return f"protect {self.count}"


Stage = DraftRound | ProtectRound

_SPEC = re.compile(r"^(draft|protect)\s+(\d+)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class StagedFormat:
    """An ordered run of draft and protection rounds.

    ``StagedFormat.parse("draft 3, protect 1, draft 6")`` is the readable way to
    build one; :attr:`name` round-trips back to the same string.
    """

    stages: tuple[Stage, ...]
    name: str = ""

    def __post_init__(self) -> None:
        if not any(isinstance(s, DraftRound) for s in self.stages):
            raise ValueError("a StagedFormat needs at least one draft round")
        if not self.name:
            object.__setattr__(self, "name", ", ".join(s.label for s in self.stages))

    @classmethod
    def parse(cls, spec: str, *, name: str = "") -> StagedFormat:
        """Build a format from ``"draft 3, protect 1, draft 6"``."""
        stages: list[Stage] = []
        for part in spec.split(","):
            match = _SPEC.match(part.strip())
            if match is None:
                raise ValueError(
                    f"cannot parse {part.strip()!r}: expected 'draft N' or 'protect N'"
                )
            kind, count = match.group(1).lower(), int(match.group(2))
            stages.append(DraftRound(count) if kind == "draft" else ProtectRound(count))
        return cls(stages=tuple(stages), name=name)

    @property
    def picks_per_team(self) -> int:
        """Total picks each expansion team makes across every draft round."""
        return sum(s.picks_per_team for s in self.stages if isinstance(s, DraftRound))

    @property
    def draft_rounds(self) -> tuple[DraftRound, ...]:
        return tuple(s for s in self.stages if isinstance(s, DraftRound))

    @property
    def protect_rounds(self) -> tuple[ProtectRound, ...]:
        return tuple(s for s in self.stages if isinstance(s, ProtectRound))

    @property
    def protected_in_rounds(self) -> int:
        """Players each original team protects across the protection rounds.

        On top of whatever the opening exposure rule already protected.
        """
        return sum(s.count for s in self.protect_rounds)


@dataclass(frozen=True, slots=True)
class ProtectionEvent:
    """What one original team pulled off the table in one protection round."""

    round: int
    roster_id: int
    team_name: str
    assets: tuple[Asset, ...]

    @property
    def value(self) -> float:
        return total_value(self.assets)

    def as_row(self) -> dict[str, object]:
        return {
            "protection_round": self.round,
            "roster_id": self.roster_id,
            "team_name": self.team_name,
            "n_protected": len(self.assets),
            "value_protected": self.value,
            "players": ", ".join(a.name for a in self.assets) or "—",
        }


@dataclass(slots=True)
class StagedDraftResult:
    """A staged draft: the ordinary result, plus what happened between rounds."""

    draft: DraftResult
    draft_format: StagedFormat
    protections: list[ProtectionEvent] = field(default_factory=list)
    unfilled: dict[int, list[str]] = field(default_factory=dict)
    """Starting slots each expansion team could not fill, by roster id.

    Empty lists everywhere is the expected outcome — the draft is sized to a
    full starting lineup and picks are constrained to fill one. A non-empty
    entry means the protection rounds took a position off the board faster than
    the expansion teams could draft it, which is a finding about the format
    rather than a bug.
    """

    @property
    def lineups_complete(self) -> bool:
        return not any(self.unfilled.values())

    def protected_value_by_team(self) -> dict[int, float]:
        """Value each original team shielded in the protection rounds."""
        out: dict[int, float] = {}
        for event in self.protections:
            out[event.roster_id] = out.get(event.roster_id, 0.0) + event.value
        return out


def _protect(
    available: Sequence[Asset],
    *,
    count: int,
    round_index: int,
    team_names: Mapping[int, str],
) -> tuple[list[Asset], list[ProtectionEvent]]:
    """Every original team pulls its ``count`` most valuable survivors.

    Highest value first, because that is what a manager does when the rule is
    "protect one more": the player they would most hate to lose is the best one
    still exposed. Returns the thinned pool and one event per team.
    """
    by_team: dict[int, list[Asset]] = {}
    for asset in available:
        if asset.roster_id is not None:
            by_team.setdefault(asset.roster_id, []).append(asset)

    events: list[ProtectionEvent] = []
    protected_ids: set[str] = set()
    for roster_id in sorted(by_team):
        assets = sorted(by_team[roster_id], key=lambda a: (-a.value, a.name))[:count]
        if not assets:
            continue
        protected_ids.update(a.asset_id for a in assets)
        events.append(
            ProtectionEvent(
                round=round_index,
                roster_id=roster_id,
                team_name=team_names.get(roster_id, "—"),
                assets=tuple(assets),
            )
        )
    remaining = [a for a in available if a.asset_id not in protected_ids]
    return remaining, events


def _slots_fillable(slots: Sequence[str], pool: Sequence[Asset]) -> bool:
    """Could every slot in ``slots`` be given a different player from ``pool``?

    The slots come from *all* the expansion teams at once, so this asks whether
    the league can still hand everybody a complete starting lineup — not just
    whether the team picking can fill its own. That distinction is what stops
    two teams both needing a tight end from both waiting on the same one.

    Matched most-restrictive-slot first, which is exact for Sleeper's nested
    eligibility sets.
    """
    used: set[int] = set()
    for slot in sorted(slots, key=lambda s: len(_slot_eligibility(s))):
        allowed = _slot_eligibility(slot)
        match = next(
            (i for i, a in enumerate(pool) if i not in used and a.position in allowed),
            None,
        )
        if match is None:
            return False
        used.add(match)
    return True


def _teams_in_turn(
    available: Sequence[Asset], losses: Mapping[int, int]
) -> frozenset[int]:
    """Original teams whose turn it is to lose a player.

    A team that has just been drafted from is off the board until every other
    team has lost as many, so the teams in turn are those sitting at the
    fewest losses. Teams with nothing left on the table are ignored rather than
    holding the cycle open forever — they cannot lose anyone, so waiting for
    them to catch up would stall the draft.
    """
    owners = {a.roster_id for a in available if a.roster_id is not None}
    if not owners:
        return frozenset()
    floor = min(losses.get(rid, 0) for rid in owners)
    return frozenset(rid for rid in owners if losses.get(rid, 0) == floor)


def _survivors(available: Sequence[Asset], protections_ahead: int) -> list[Asset]:
    """The pool as it will look once the remaining protection rounds have run.

    Protection is public and deterministic — every manager protects their best
    survivors — so an expansion team weighing whether it can still fill a slot
    later should discount the players that are about to be pulled. Without this
    a team defers the last tight end on the board and then watches it get
    protected.
    """
    if protections_ahead <= 0:
        return list(available)
    by_team: dict[int | None, list[Asset]] = {}
    for asset in available:
        by_team.setdefault(asset.roster_id, []).append(asset)
    doomed: set[str] = set()
    for roster_id, assets in by_team.items():
        if roster_id is None:
            continue
        for asset in sorted(assets, key=lambda a: (-a.value, a.name))[
            :protections_ahead
        ]:
            doomed.add(asset.asset_id)
    return [a for a in available if a.asset_id not in doomed]


def simulate_staged_draft(
    plan: ExposurePlan,
    rosters: Sequence[TeamRoster],
    settings: LeagueSettings,
    *,
    new_teams: int,
    draft_format: StagedFormat,
    draft_order: DraftOrder | None = None,
    need_bonus: float = DEFAULT_NEED_BONUS,
    team_names: Sequence[str] | None = None,
) -> StagedDraftResult:
    """Run ``draft_format``'s draft and protection rounds against an exposure plan.

    ``plan`` supplies the opening pool — what is left after the original teams
    protect their first set. From there the format takes over: each draft round
    takes its picks, and each protection round thins the pool before the next
    one.

    **Losses are kept level.** An original team that has just lost a player is
    off the board until every other team has lost as many, so losses come in
    cycles of one per team and no manager is hit twice while another is
    untouched. The count runs across the whole draft rather than resetting each
    round, so a protection round does not give anybody a fresh turn. Where a
    round's picks divide evenly by the number of original teams — six picks
    across six rosters, or twelve — this is exactly the round's even share,
    handed out in a rotation rather than all at once.

    Expansion teams draft the best available player who fills a starting slot
    they have not filled yet, exactly as in
    :func:`~ff_expansion.draft.simulate_expansion_draft`, and the draft is sized
    to :attr:`StagedFormat.picks_per_team` — nine picks for a nine-slot lineup
    means every pick has to be startable.
    """
    draft_order = draft_order or DraftOrder()
    target_size = draft_format.picks_per_team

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

    donations = _distribute_donations(plan, expansion, draft_order)
    for team in expansion:
        for asset in donations.get(team.roster_id, []):
            team.add(asset)

    available = plan.pool()
    # One continuous pick order for the whole draft, sliced up by round, so the
    # snake keeps turning across round boundaries instead of restarting.
    sequence = draft_order.sequence(new_teams, target_size, pool=LINEUP_POOL)

    selections: list[DraftSelection] = []
    protections: list[ProtectionEvent] = []
    # Losses run across the whole draft, not per round: a protection round in
    # between does not hand anybody a fresh turn.
    losses = dict.fromkeys(existing_ids, 0)
    overall = 0
    cursor = 0
    draft_round = 0
    protect_round = 0

    for index, stage in enumerate(draft_format.stages):
        if isinstance(stage, ProtectRound):
            protect_round += 1
            available, events = _protect(
                available,
                count=stage.count,
                round_index=protect_round,
                team_names=team_name_by_id,
            )
            protections.extend(events)
            continue

        draft_round += 1
        cap = stage.cap(new_teams=new_teams, n_existing_teams=len(rosters))
        lost_this_round = dict.fromkeys(existing_ids, 0)
        picks_left_in_draft = target_size * new_teams - len(selections)
        # What the pool will still hold after the protection rounds that follow
        # this one — the horizon a pick has to plan against.
        protections_ahead = sum(
            s.count
            for s in draft_format.stages[index + 1 :]
            if isinstance(s, ProtectRound)
        )

        picks_in_round = stage.picks_per_team * new_teams
        round_order = sequence[cursor : cursor + picks_in_round]
        cursor += picks_in_round

        for pick_index, team_index in enumerate(round_order):
            team = expansion[team_index]

            def under_cap(
                asset: Asset,
                *,
                lost: dict[int, int] = lost_this_round,
                cap: int | None = cap,
            ) -> bool:
                """Is this original team still under the round's own ceiling?"""
                if asset.roster_id is None or cap is None:
                    return True
                return lost.get(asset.roster_id, 0) < cap

            in_turn = _teams_in_turn(available, losses)
            candidates = [
                a
                for a in available
                if (a.roster_id is None or a.roster_id in in_turn) and under_cap(a)
            ]
            if not candidates:
                break

            players_by_team = {
                t.roster_id: [a for a in t.assets if a.is_player] for t in expansion
            }
            current_players = players_by_team[team.roster_id]
            unfilled = optimal_lineup(current_players, settings).unfilled
            needed: set[str] = set()
            for slot in unfilled:
                needed |= _slot_eligibility(slot)

            def safe(
                candidate: Asset,
                *,
                team: TeamRoster = team,
                pool: list[Asset] = available,
                rosters: dict[int, list[Asset]] = players_by_team,
                taken: Mapping[int, int] = losses,
                left: int = picks_left_in_draft,
                ahead: int = protections_ahead,
            ) -> bool:
                """Would this pick still leave every new team a full lineup?

                Parity decides *when* a team can be drafted from, not whether,
                so the horizon is the whole remaining pool as long as the draft
                runs long enough for the cycle to come back round. Only in the
                last few picks — fewer left than the teams still due to lose
                someone — does being out of turn put a player permanently out
                of reach, and there the horizon narrows to the teams in turn.
                """
                rest = [a for a in pool if a.asset_id != candidate.asset_id]
                after = dict(taken)
                if candidate.roster_id is not None:
                    after[candidate.roster_id] = after.get(candidate.roster_id, 0) + 1
                in_turn_after = _teams_in_turn(rest, after)
                if left - 1 <= len(in_turn_after):
                    rest = [
                        a
                        for a in rest
                        if a.roster_id is None or a.roster_id in in_turn_after
                    ]
                horizon = _survivors(rest, ahead)
                slots: list[str] = []
                for roster_id, players in rosters.items():
                    roster = (
                        [*players, candidate]
                        if roster_id == team.roster_id
                        else players
                    )
                    still_needed = optimal_lineup(roster, settings).unfilled
                    if len(still_needed) > target_size - len(roster):
                        return False
                    slots.extend(still_needed)
                return _slots_fillable(slots, horizon)

            # Only a filter: early on nothing threatens a lineup and every
            # candidate passes, so the pick stays best-available. It bites at
            # the end, where a scarce position has to be claimed before the
            # caps strand it. If nothing is safe the draft carries on rather
            # than stalling, and the empty slot is reported.
            viable = candidates
            if unfilled:
                viable = [a for a in candidates if safe(a)] or candidates

            pick = _choose(
                viable, needed, must_fill=bool(unfilled), need_bonus=need_bonus
            )
            if pick is None:
                break

            available = [a for a in available if a.asset_id != pick.asset_id]
            picks_left_in_draft -= 1
            if pick.roster_id is not None:
                losses[pick.roster_id] = losses.get(pick.roster_id, 0) + 1
                lost_this_round[pick.roster_id] = (
                    lost_this_round.get(pick.roster_id, 0) + 1
                )

            team.add(pick.with_group(AssetGroup.ACTIVE))
            overall += 1
            selections.append(
                DraftSelection(
                    overall=overall,
                    round=draft_round,
                    pick_in_round=pick_index + 1,
                    expansion_roster_id=team.roster_id,
                    expansion_team_name=team.team_name,
                    asset=pick,
                    from_roster_id=pick.roster_id,
                    from_team_name=team_name_by_id.get(pick.roster_id or -1, "—"),
                )
            )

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
    unfilled_by_team = {
        team.roster_id: optimal_lineup(
            [a for a in team.assets if a.is_player], settings
        ).unfilled
        for team in expansion
    }

    draft = DraftResult(
        selections=selections,
        expansion_rosters=expansion,
        remaining_rosters=remaining,
        undrafted=[a for a in plan.pool() if a.asset_id not in gone],
        donations=donations,
        development=development,
        target_roster_size=target_size,
        plan_name=f"{plan.name} / {draft_format.name}",
    )
    return StagedDraftResult(
        draft=draft,
        draft_format=draft_format,
        protections=protections,
        unfilled=unfilled_by_team,
    )
