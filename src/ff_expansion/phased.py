"""The phased protect-and-draft expansion mechanic.

The other expansion-draft rules in :mod:`ff_expansion.scenarios` all make
protection a single, up-front decision: an :class:`~ff_expansion.scenarios.ExposurePlan`
is built once, and :func:`~ff_expansion.draft.simulate_expansion_draft` runs
against it start to finish. This mechanic is different — protection and
drafting alternate. Existing teams protect a shape of roster up front, the
expansion teams draft a few rounds against what is left, the existing teams
protect again in light of what just happened, and so on until the expansion
lineups are full. A manager here is reacting to the draft, not just guessing
what an expansion team might want before it starts.

Because the draft and the protection decisions are interleaved, this module
cannot reuse :func:`~ff_expansion.draft.simulate_expansion_draft` wholesale —
there is no single pool to hand it. It does reuse that module's per-pick
machinery (need-weighted selection, the lineup-feasibility guard) and produces
a real :class:`~ff_expansion.draft.DraftResult` at the end, so every existing
reporting and plotting path keeps working unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import cast

from .draft import (
    DEFAULT_NEED_BONUS,
    DraftResult,
    DraftSelection,
    _can_still_fill_lineup,
    _choose,
    _unfilled_positions,
    expansion_roster_ids,
)
from .models import Asset, AssetGroup, LeagueSettings, TeamRoster
from .scenarios import (
    DEFAULT_POSITION_PROTECTIONS,
    PositionalProtectStrategy,
    ScenarioContext,
)
from .teams import TeamValuation, optimal_lineup

__all__ = [
    "DEFAULT_POSITION_PROTECTIONS",
    "DraftRound",
    "Phase",
    "PhasedDraftResult",
    "ProtectionRound",
    "simulate_phased_draft",
]


@dataclass(frozen=True, slots=True)
class DraftRound:
    """One round of drafting: every expansion team takes ``picks_per_team``.

    Picks alternate between expansion teams within the round — team A, team B,
    team A, ... — and ``max_per_existing_team`` caps how many of those picks
    may come from any single existing team, so one round cannot strip a team
    down while another goes untouched. The cap resets at the start of every
    :class:`DraftRound`; a later round can still take a second player from a
    team an earlier round already hit.
    """

    picks_per_team: int = 3
    max_per_existing_team: int = 1


@dataclass(frozen=True, slots=True)
class ProtectionRound:
    """Existing teams protect more of their still-exposed players.

    Falls between :class:`DraftRound`\\ s, so the protection is a reaction to
    what the draft has already taken — not a guess made before any of it
    happened. Each existing team protects its ``protect`` most valuable
    players still in the pool; a team with fewer than ``protect`` left simply
    protects the rest of what it has.
    """

    protect: int = 1


#: A phased draft alternates these two round types in whatever order the
#: caller supplies.
Phase = DraftRound | ProtectionRound


@dataclass(slots=True)
class PhasedDraftResult:
    """Everything that came out of a phased protect-and-draft expansion draft.

    ``draft`` is a normal :class:`~ff_expansion.draft.DraftResult` — selections,
    rosters, undrafted leftovers — so every existing reporting and plotting
    path (losses, value lost, undrafted pools, ...) works on it exactly as it
    would on a single-phase draft. ``initial_protected`` and
    ``round_protected`` are the extra bookkeeping unique to a phased draft:
    what each existing team held back, and when.
    """

    draft: DraftResult
    initial_protected: dict[int, list[Asset]] = field(default_factory=dict)
    """Per existing roster id, what it protected before drafting began."""
    round_protected: list[dict[int, list[Asset]]] = field(default_factory=list)
    """One entry per :class:`ProtectionRound`, in the order it happened, each
    keyed by existing roster id."""
    phases: tuple[Phase, ...] = field(default_factory=tuple)

    def describe(self) -> str:  # pragma: no cover - display only
        """Short plain-English summary of the phase sequence and its outcome."""
        draft_rounds = [p for p in self.phases if isinstance(p, DraftRound)]
        protection_rounds = [p for p in self.phases if isinstance(p, ProtectionRound)]
        picks_per_team = sum(p.picks_per_team for p in draft_rounds)
        protect_sizes = (
            ", ".join(str(p.protect) for p in protection_rounds)
            if protection_rounds
            else "none"
        )
        return (
            f"{len(draft_rounds)} draft round(s) totalling {picks_per_team} "
            f"picks per expansion team, {len(protection_rounds)} protection "
            f"round(s) (protecting {protect_sizes} each), "
            f"{len(self.draft.selections)} players taken in total."
        )


def simulate_phased_draft(
    valuations: Sequence[TeamValuation],
    rosters: Sequence[TeamRoster],
    settings: LeagueSettings,
    *,
    new_teams: int,
    phases: Sequence[Phase],
    position_protections: Mapping[str, int] = DEFAULT_POSITION_PROTECTIONS,
    need_bonus: float = DEFAULT_NEED_BONUS,
    team_names: Sequence[str] | None = None,
) -> PhasedDraftResult:
    """Run the phased protect-and-draft mechanic.

    Existing teams protect their top ``position_protections`` up front (via
    :class:`~ff_expansion.scenarios.PositionalProtectStrategy`, so this and the
    notebook's up-front exposure view share one definition of "initial
    protection"). Taxi players are excluded from the pool entirely, same as
    the other protect-style rules' default. ``phases`` then alternates
    :class:`DraftRound` and :class:`ProtectionRound` however the caller likes
    — the whole point of the mechanic is that a league can choose that shape.

    Every pick reuses :func:`~ff_expansion.draft.simulate_expansion_draft`'s
    per-pick logic: need-weighted selection among the available players
    (:func:`~ff_expansion.draft._choose`), hard-guarded near the end of a
    roster so a team cannot spend its last picks on flex filler while a scarce
    starting slot goes unfilled
    (:func:`~ff_expansion.draft._can_still_fill_lineup`).

    The draft rounds must add up to exactly ``settings.starter_count`` picks
    per expansion team — the whole mechanic is defined by expansion teams
    finishing with a full starting lineup, so a phase sequence that comes up
    short (or runs long) is a configuration mistake, not a result to report.
    Raises :class:`ValueError` rather than silently handing back a short
    roster.
    """
    total_picks = sum(p.picks_per_team for p in phases if isinstance(p, DraftRound))
    if total_picks != settings.starter_count:
        raise ValueError(
            "Draft rounds must add up to a full starting lineup per expansion "
            f"team: got {total_picks} picks per team across the draft rounds, "
            f"but the league starts {settings.starter_count}. Adjust the "
            "DraftRound phases so their picks_per_team sum to starter_count."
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

    # Initial protection, by position. `ctx` is unused by
    # PositionalProtectStrategy.build (same as ProtectStrategy's own build),
    # so there is nothing to construct here beyond the type-checker's due.
    strategy = PositionalProtectStrategy(position_protections=position_protections)
    initial_protected: dict[int, list[Asset]] = {}
    available: list[Asset] = []
    for team in valuations:
        exposure = strategy.build(team, cast(ScenarioContext, None))
        initial_protected[team.roster_id] = exposure.protected
        available.extend(exposure.exposed)
    available.sort(key=lambda a: (-a.value, a.name))

    target_size = settings.starter_count
    selections: list[DraftSelection] = []
    round_protected: list[dict[int, list[Asset]]] = []
    overall = 0
    draft_round_number = 0
    leading_first = True

    for phase in phases:
        if isinstance(phase, DraftRound):
            draft_round_number += 1
            team_order = (
                list(range(new_teams))
                if leading_first
                else list(reversed(range(new_teams)))
            )
            # Which team opens flips every draft round; within a round the
            # order below just repeats, so picks alternate A, B, A, B, ...
            leading_first = not leading_first
            pick_order = team_order * phase.picks_per_team

            # Resets every DraftRound: a team hit in an earlier round is fair
            # game again once a new round starts.
            hit_counts: dict[int, int] = {}

            for pick_in_round, team_index in enumerate(pick_order, start=1):
                team = expansion[team_index]
                current_players = [a for a in team.assets if a.is_player]
                if len(current_players) >= target_size:
                    continue

                picks_left = target_size - len(current_players)
                lineup = optimal_lineup(current_players, settings)
                unfilled = lineup.unfilled
                targets = _unfilled_positions(current_players, settings)

                # The one-per-existing-team cap is a preference, not a rule of
                # the draft — same convention `position_limits` uses in
                # simulate_expansion_draft. It yields in two situations: no
                # candidate remains under the cap at all, or what remains
                # under it cannot complete this team's still-unfilled slots
                # (e.g. the only RB left in the whole pool belongs to a team
                # this round already hit). Either way, stalling the pick or
                # stranding a player the wider pool could have supplied is
                # worse than letting one team lose a second player to the
                # same existing team. The cap still resets at the start of
                # every DraftRound.
                constrained = [
                    a
                    for a in available
                    if hit_counts.get(a.roster_id, 0) < phase.max_per_existing_team
                ]
                if constrained and _can_still_fill_lineup(
                    current_players, constrained, picks_left, settings
                ):
                    candidates = constrained
                else:
                    candidates = available
                if not candidates:
                    break

                # As in simulate_expansion_draft: only pay for the full
                # feasibility check once the lineup is close to being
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

                pick = _choose(
                    viable,
                    targets,
                    must_fill=bool(unfilled),
                    need_bonus=need_bonus,
                )
                if pick is None:
                    break

                available = [a for a in available if a.asset_id != pick.asset_id]
                if pick.roster_id is not None:
                    hit_counts[pick.roster_id] = hit_counts.get(pick.roster_id, 0) + 1

                team.add(pick.with_group(AssetGroup.ACTIVE))
                overall += 1
                selections.append(
                    DraftSelection(
                        overall=overall,
                        round=draft_round_number,
                        pick_in_round=pick_in_round,
                        expansion_roster_id=team.roster_id,
                        expansion_team_name=team.team_name,
                        asset=pick,
                        from_roster_id=pick.roster_id,
                        from_team_name=team_name_by_id.get(pick.roster_id or -1, "—"),
                    )
                )
        else:
            # ProtectionRound: each existing team pulls its most valuable
            # still-exposed players off the board for good.
            newly_protected: dict[int, list[Asset]] = {}
            for roster_id in existing_ids:
                theirs = sorted(
                    (a for a in available if a.roster_id == roster_id),
                    key=lambda a: (-a.value, a.name),
                )
                take = theirs[: phase.protect]
                newly_protected[roster_id] = take
                if take:
                    taken_ids = {a.asset_id for a in take}
                    available = [a for a in available if a.asset_id not in taken_ids]
            round_protected.append(newly_protected)

    taken_ids = {s.asset.asset_id for s in selections}
    remaining = [
        replace(r, assets=[a for a in r.assets if a.asset_id not in taken_ids])
        for r in rosters
    ]

    draft = DraftResult(
        selections=selections,
        expansion_rosters=expansion,
        remaining_rosters=remaining,
        undrafted=list(available),
        target_roster_size=target_size,
        plan_name=strategy.name,
    )

    return PhasedDraftResult(
        draft=draft,
        initial_protected=initial_protected,
        round_protected=round_protected,
        phases=tuple(phases),
    )
