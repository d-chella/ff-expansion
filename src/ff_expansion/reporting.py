"""pandas views over valuations, exposure plans and draft results."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from .baselines import BASELINE_POSITIONS, Baselines
from .draft import DraftResult
from .freeagency import FreeAgencyResult
from .models import Asset, total_value
from .pipeline import ScenarioOutcome
from .scenarios import ExposurePlan
from .teams import TeamValuation, optimal_lineup

__all__ = [
    "BENCH_TIERS",
    "ExpansionGap",
    "baseline_frame",
    "before_after_frame",
    "compare_scenarios",
    "development_frame",
    "draft_frame",
    "drafted_lineup_frame",
    "expansion_gap",
    "expansion_gap_frame",
    "exposed_players_frame",
    "exposure_frame",
    "free_agency_frame",
    "free_agent_bench_frame",
    "free_agent_bench_tier_frame",
    "free_agent_roster_frame",
    "free_agent_value_frame",
    "grid_frame",
    "grid_matrix",
    "losses_frame",
    "positional_baseline_frame",
    "positional_starter_comparison",
    "positional_starter_frame",
    "protected_by_position_frame",
    "protection_frame",
    "roster_frame",
    "scenario_summary",
    "signings_by_team_frame",
    "staged_comparison",
    "team_value_frame",
]


def positional_starter_frame(
    valuations: Sequence[TeamValuation],
    *,
    positions: Sequence[str] = BASELINE_POSITIONS,
    phase: str = "before",
    expansion_roster_ids: Collection[int] | None = None,
) -> pd.DataFrame:
    """One row per team and position: how many starters, and their mean value.

    Only players actually occupying a starting slot count, so a team carrying
    four quarterbacks but starting two is measured on the two. A position a
    team starts nobody at gets a row with ``n_starters == 0`` and a mean of
    zero, so every team has the same shape and the charts line up.
    """
    expansion = set(expansion_roster_ids or ())
    rows = []
    for team in valuations:
        for position in positions:
            values = [a.value for a in team.starters if a.position == position]
            rows.append(
                {
                    "roster_id": team.roster_id,
                    "team_name": team.team_name,
                    "position": position,
                    "phase": phase,
                    "n_starters": len(values),
                    "avg_value": sum(values) / len(values) if values else 0.0,
                    "total_value": sum(values),
                    "is_expansion": team.roster_id in expansion,
                }
            )
    return pd.DataFrame(rows)


def positional_starter_comparison(
    outcome: ScenarioOutcome, *, positions: Sequence[str] = BASELINE_POSITIONS
) -> pd.DataFrame:
    """:func:`positional_starter_frame` before and after the draft, stacked.

    Expansion teams appear only in the ``"after"`` rows — they had no starters
    to average beforehand.
    """
    expansion_ids = {v.roster_id for v in outcome.after_expansion}
    return pd.concat(
        [
            positional_starter_frame(outcome.before, positions=positions),
            positional_starter_frame(
                outcome.after,
                positions=positions,
                phase="after",
                expansion_roster_ids=expansion_ids,
            ),
        ],
        ignore_index=True,
    )


def team_value_frame(valuations: Sequence[TeamValuation]) -> pd.DataFrame:
    """One row per team: total (normalized roster), starter, bench, taxi,
    pick and full value."""
    df = pd.DataFrame([v.as_row() for v in valuations])
    return df.sort_values("total_value", ascending=False).reset_index(drop=True)


def roster_frame(valuations: Sequence[TeamValuation]) -> pd.DataFrame:
    """One row per asset, tagged with the slot it occupies."""
    rows = []
    for team in valuations:
        starter_ids = {a.asset_id for a in team.starters}
        slot_by_id = {
            a.asset_id: slot for slot, a in team.lineup.slots if a is not None
        }
        groups = (
            ("starter", team.starters),
            ("bench", team.bench),
            ("taxi", team.taxi),
            ("pick", team.picks),
            ("surplus", team.surplus),
        )
        for role, assets in groups:
            for asset in assets:
                rows.append(
                    {
                        "roster_id": team.roster_id,
                        "team_name": team.team_name,
                        "role": role,
                        "slot": slot_by_id.get(asset.asset_id)
                        if asset.asset_id in starter_ids
                        else None,
                        "player": asset.name,
                        "position": asset.position,
                        "value": asset.value,
                        "age": asset.age,
                        "nfl_team": asset.nfl_team,
                    }
                )
    return pd.DataFrame(rows)


def baseline_frame(baselines: Baselines) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "metric": "starter",
                "league_min": baselines.min_starter_value,
                "min_team": baselines.min_starter_team,
                "discount": baselines.starter_discount_amount,
                "baseline": baselines.starter_baseline,
            },
            {
                "metric": "bench",
                "league_min": baselines.min_bench_value,
                "min_team": baselines.min_bench_team,
                "discount": baselines.bench_discount_amount,
                "baseline": baselines.bench_baseline,
            },
        ]
    )


def development_frame(outcome: ScenarioOutcome) -> pd.DataFrame:
    """What each expansion team drafted into the development slot, and its effect.

    One row per asset, with the receiving team's totals repeated alongside so
    the value held outside the active roster can be read against the roster
    itself. Empty when the rule in play has no development slot.
    """
    by_id = {v.roster_id: v for v in outcome.after_expansion}
    columns = [
        "roster_id",
        "team_name",
        "asset",
        "position",
        "value",
        "extra_value",
        "starter_plus_extra",
        "total_plus_extra",
    ]
    rows = []
    for roster_id, assets in outcome.draft.development.items():
        team = by_id.get(roster_id)
        for asset in assets:
            rows.append(
                {
                    "roster_id": roster_id,
                    "team_name": team.team_name if team else "",
                    "asset": asset.name,
                    "position": asset.position,
                    "value": asset.value,
                    "extra_value": team.extra_value if team else 0.0,
                    "starter_plus_extra": (
                        team.starter_plus_extra_value if team else 0.0
                    ),
                    "total_plus_extra": team.total_plus_extra_value if team else 0.0,
                }
            )
    df = pd.DataFrame(rows, columns=columns)
    if df.empty:
        return df
    return df.sort_values(["team_name", "value"], ascending=[True, False]).reset_index(
        drop=True
    )


def positional_baseline_frame(baselines: Baselines) -> pd.DataFrame:
    """The weakest per-team starter average at each position, and their total.

    ``weakest_team`` is whose average set each position's floor — they need not
    be the same team, and usually aren't. The last row is
    :attr:`~ff_expansion.baselines.Baselines.positional_baseline`, what a set of
    one starter at every position is priced at.
    """
    rows = [
        {
            "position": position,
            "weakest_team": baselines.positional_starter_teams.get(position, ""),
            "avg_starter_value": value,
        }
        for position, value in baselines.positional_starter_averages.items()
    ]
    rows.append(
        {
            "position": "total",
            "weakest_team": "",
            "avg_starter_value": baselines.positional_baseline,
        }
    )
    return pd.DataFrame(rows)


def exposure_frame(plan: ExposurePlan) -> pd.DataFrame:
    df = pd.DataFrame([e.as_row() for e in plan.by_team.values()])
    return df.sort_values("exposed_value", ascending=False).reset_index(drop=True)


def exposed_players_frame(plan: ExposurePlan) -> pd.DataFrame:
    rows = []
    for exposure in plan.by_team.values():
        for kind, assets in (
            ("exposed", exposure.exposed),
            ("donated", exposure.donated),
        ):
            for asset in assets:
                rows.append(
                    {
                        "roster_id": exposure.roster_id,
                        "team_name": exposure.team_name,
                        "kind": kind,
                        "player": asset.name,
                        "position": asset.position,
                        "value": asset.value,
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("value", ascending=False).reset_index(drop=True)


def draft_frame(result: DraftResult) -> pd.DataFrame:
    if not result.selections:
        return pd.DataFrame(
            columns=[
                "overall",
                "round",
                "pick_in_round",
                "expansion_team",
                "player",
                "position",
                "value",
                "from_team",
                "from_roster_id",
            ]
        )
    return pd.DataFrame([s.as_row() for s in result.selections])


def _slot_labels(slots: Sequence[str]) -> list[str]:
    """Starting-slot names, numbered where a league starts more than one.

    ``QB, RB, RB, WR, WR, TE, FLEX, FLEX, SUPER_FLEX`` reads back as
    ``QB, RB 1, RB 2, WR 1, WR 2, TE, FLEX 1, FLEX 2, SUPER_FLEX`` — unique row
    labels, without inventing numbers for the slots a league only has one of.
    """
    totals = Counter(slots)
    seen: Counter[str] = Counter()
    labels = []
    for slot in slots:
        if totals[slot] == 1:
            labels.append(slot)
            continue
        seen[slot] += 1
        labels.append(f"{slot} {seen[slot]}")
    return labels


def drafted_lineup_frame(
    outcome: ScenarioOutcome, *, cell: str = "{name} ({overall})"
) -> pd.DataFrame:
    """The starting lineup each expansion team built out of its own picks.

    One row per starting slot, one column per expansion team, each cell the
    player filling that slot and the overall pick they were taken at. Free
    agents are deliberately excluded — this answers "what did the draft
    produce", not "what does the roster look like in September".

    Slots are filled by :func:`~ff_expansion.teams.optimal_lineup`, so a player
    appears wherever they are worth the most, not wherever they were drafted
    for. A slot nobody can fill shows an em dash.
    """
    settings = outcome.settings
    picks_by_team: dict[int, list] = {}
    for selection in outcome.draft.selections:
        picks_by_team.setdefault(selection.expansion_roster_id, []).append(selection)

    columns: dict[str, list[str]] = {}
    for team in outcome.draft.expansion_rosters:
        picks = picks_by_team.get(team.roster_id, [])
        overall = {p.asset.asset_id: p.overall for p in picks}
        lineup = optimal_lineup([p.asset for p in picks], settings)
        columns[team.team_name] = [
            cell.format(name=asset.name, overall=overall.get(asset.asset_id, 0))
            if asset is not None
            else "—"
            for _, asset in lineup.slots
        ]
    index = pd.Index(_slot_labels(settings.starter_slots), name="slot")
    return pd.DataFrame(columns, index=index)


def protected_by_position_frame(
    plan: ExposurePlan,
    *,
    positions: Sequence[str] = BASELINE_POSITIONS,
    cell: str = "{name}",
) -> pd.DataFrame:
    """Who each team kept back, one column per team and one row per slot.

    Built for the positional protection rules, where every team is asked for
    the same shape — two quarterbacks, two running backs, two receivers, one
    tight end — so the table reads across as well as down: each row is the same
    slot on every roster, and a column is one team's whole protected list.

    Rows are numbered where more than one player is protected at a position
    (``QB 1``, ``QB 2``, ...), best first, so a row is a rank as well as a
    slot. How many rows a position gets is taken from the plan rather than
    assumed, and a team holding fewer players there than the deepest team gets
    an em dash — that team simply did not have another to keep.

    Players at a position outside ``positions`` are left out, so a rule that
    protects by value rather than by position is better read through
    :func:`exposure_frame`.
    """
    by_team: dict[str, dict[str, list[Asset]]] = {}
    for exposure in plan.by_team.values():
        held: dict[str, list[Asset]] = {}
        for asset in sorted(exposure.protected, key=lambda a: (-a.value, a.name)):
            if asset.position in positions:
                held.setdefault(asset.position, []).append(asset)
        by_team[exposure.team_name] = held

    depth = {
        position: max((len(h.get(position, ())) for h in by_team.values()), default=0)
        for position in positions
    }
    labels = [
        (position, rank)
        for position in positions
        for rank in range(depth[position])
        if depth[position]
    ]
    index = pd.Index(
        [
            f"{position} {rank + 1}" if depth[position] > 1 else position
            for position, rank in labels
        ],
        name="protected",
    )
    columns = {
        team: [
            cell.format(
                name=held[position][rank].name,
                position=position,
                value=held[position][rank].value,
            )
            if rank < len(held.get(position, ()))
            else "—"
            for position, rank in labels
        ]
        for team, held in by_team.items()
    }
    return pd.DataFrame(columns, index=index)


def protection_frame(outcome: ScenarioOutcome) -> pd.DataFrame:
    """Who each original team pulled off the table in each protection round.

    Empty when the scenario's draft ran in a single pass — there are no
    protection rounds to report.
    """
    columns = [
        "protection_round",
        "roster_id",
        "team_name",
        "n_protected",
        "value_protected",
        "players",
    ]
    staged = outcome.staged
    if staged is None or not staged.protections:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame([e.as_row() for e in staged.protections], columns=columns)
    return df.sort_values(
        ["protection_round", "value_protected"], ascending=[True, False]
    ).reset_index(drop=True)


def staged_comparison(outcomes: Mapping[str, ScenarioOutcome]) -> pd.DataFrame:
    """Several staged formats side by side, on what the new teams end up with.

    ``players_pulled_back`` counts the whole league's protection-round picks, not
    one team's, so it reads against ``pool_at_start`` rather than against a
    format's per-team :attr:`~ff_expansion.staged.StagedFormat.protected_in_rounds`.

    The two gap columns are the headline: ``per_team_starter_gap`` is what each
    original team would have to donate on top to lift the expansion starting
    lineups to the weakest post-draft existing lineup, and
    ``per_team_total_gap`` the same for whole-roster value (see
    :class:`ExpansionGap`). Lower is a format that hands over more.
    """
    rows = []
    for label, outcome in outcomes.items():
        gap = expansion_gap(outcome)
        expansion = outcome.after_expansion
        staged = outcome.staged
        rows.append(
            {
                "scenario": label,
                "picks_per_team": outcome.draft.target_roster_size,
                "pool_at_start": len(outcome.plan.pool()),
                "players_pulled_back": sum(len(e.assets) for e in staged.protections)
                if staged
                else 0,
                "drafted_value": total_value(
                    [s.asset for s in outcome.draft.selections]
                ),
                "expansion_starters": _mean(v.starter_value for v in expansion),
                "expansion_total": _mean(v.total_value for v in expansion),
                "per_team_starter_gap": gap.per_existing_team_starter,
                "per_team_total_gap": gap.per_existing_team,
                "lineups_complete": staged.lineups_complete if staged else True,
            }
        )
    return pd.DataFrame(rows)


def free_agency_frame(result: FreeAgencyResult) -> pd.DataFrame:
    if not result.signings:
        return pd.DataFrame(
            columns=[
                "order",
                "phase",
                "team_name",
                "roster_id",
                "player",
                "position",
                "value",
            ]
        )
    return pd.DataFrame([s.as_row() for s in result.signings])


def free_agent_value_frame(outcome: ScenarioOutcome) -> pd.DataFrame:
    """One row per team that signed a free agent, ranked by value added.

    Answers "how much value could the expansion teams add from the free-agent
    pool?" alongside what the existing teams clawed back replacing their
    losses. Built on top of :meth:`FreeAgencyResult.value_added`, so the
    totals here are always exactly what that method reports.
    """
    columns = ["roster_id", "team_name", "phase", "n_signed", "value_added"]
    signings = outcome.free_agency.signings
    if not signings:
        return pd.DataFrame(columns=columns)

    value_added = outcome.free_agency.value_added()
    team_name: dict[int, str] = {}
    phase: dict[int, str] = {}
    n_signed: dict[int, int] = {}
    for s in signings:
        team_name[s.roster_id] = s.team_name
        phase[s.roster_id] = s.phase
        n_signed[s.roster_id] = n_signed.get(s.roster_id, 0) + 1

    rows = [
        {
            "roster_id": roster_id,
            "team_name": team_name[roster_id],
            "phase": phase[roster_id],
            "n_signed": n_signed[roster_id],
            "value_added": added,
        }
        for roster_id, added in value_added.items()
    ]
    df = pd.DataFrame(rows, columns=columns)
    return df.sort_values("value_added", ascending=False).reset_index(drop=True)


#: How a 10-player bench (already sorted best-to-worst) splits into three
#: 4-player tiers for :func:`free_agent_bench_tier_frame`. 10 doesn't divide
#: evenly into three quartets, so the tiers overlap by one player at each
#: boundary rather than leaving a player out of every tier: top is ranks 1-4,
#: middle is ranks 4-7 (centered on the bench, sharing its edges with top and
#: bottom), bottom is ranks 7-10. Ranks are 1-indexed; the slices below are the
#: 0-indexed equivalent.
BENCH_TIERS: dict[str, slice] = {
    "top_4": slice(0, 4),
    "middle_4": slice(3, 7),
    "bottom_4": slice(6, 10),
}


def free_agent_roster_frame(
    free_agent_valuations: Sequence[TeamValuation],
    existing_valuations: Sequence[TeamValuation],
) -> pd.DataFrame:
    """Scenario 1: full 19-player rosters built entirely from free agency.

    One row per team, both groups, tagged by ``source`` so the frame can be
    sorted or plotted without re-deriving which rows are which. Built on
    :meth:`TeamValuation.as_row`, so starter/bench/total values are computed
    exactly the way they are everywhere else in this library.
    """
    rows = []
    for source, valuations in (
        ("existing", existing_valuations),
        ("free_agency", free_agent_valuations),
    ):
        for v in valuations:
            row = v.as_row()
            row["source"] = source
            rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values("total_value", ascending=False).reset_index(drop=True)


def free_agent_bench_frame(
    fa_result: FreeAgencyResult,
    existing_valuations: Sequence[TeamValuation],
) -> pd.DataFrame:
    """Scenario 2: a whole bench (all ``bench_slots`` players) built from free
    agency alone, compared against each existing team's real bench.

    ``fa_result.expansion_rosters`` is expected to hold nothing but the signed
    free agents (see :func:`~ff_expansion.freeagency.build_free_agent_rosters`
    with ``target=settings.bench_slots``) — there is no starting lineup here to
    optimize around, so ``bench_value`` is simply the sum of what was signed,
    not run through :func:`~ff_expansion.teams.optimal_lineup`. The existing
    side uses each team's real (lineup-optimized) bench for a fair comparison.
    """
    rows = []
    for team in fa_result.expansion_rosters:
        players = team.players
        rows.append(
            {
                "roster_id": team.roster_id,
                "team_name": team.team_name,
                "source": "free_agency",
                "n_players": len(players),
                "bench_value": total_value(players),
            }
        )
    for v in existing_valuations:
        rows.append(
            {
                "roster_id": v.roster_id,
                "team_name": v.team_name,
                "source": "existing",
                "n_players": len(v.bench),
                "bench_value": v.bench_value,
            }
        )
    df = pd.DataFrame(rows)
    return df.sort_values("bench_value", ascending=False).reset_index(drop=True)


def free_agent_bench_tier_frame(
    fa_result: FreeAgencyResult,
    existing_valuations: Sequence[TeamValuation],
) -> pd.DataFrame:
    """Scenario 3: 4 free-agent bench players vs each existing bench's
    top/middle/bottom 4 (see :data:`BENCH_TIERS` for the tier definition).

    ``fa_result.expansion_rosters`` is expected to hold exactly the 4 signed
    free agents (``target=4``) — one row per team, tagged ``tier ==
    "free_agent_4"`` so it reads as its own group rather than being folded
    into any one existing tier. Each existing team contributes three rows, one
    per tier, sliced from :attr:`TeamValuation.bench` (already sorted
    best-to-worst).
    """
    rows = []
    for team in fa_result.expansion_rosters:
        players = team.players
        rows.append(
            {
                "roster_id": team.roster_id,
                "team_name": team.team_name,
                "source": "free_agency",
                "tier": "free_agent_4",
                "n_players": len(players),
                "value": total_value(players),
            }
        )
    for v in existing_valuations:
        bench = v.bench
        for tier, sl in BENCH_TIERS.items():
            players = bench[sl]
            rows.append(
                {
                    "roster_id": v.roster_id,
                    "team_name": v.team_name,
                    "source": "existing",
                    "tier": tier,
                    "n_players": len(players),
                    "value": total_value(players),
                }
            )
    df = pd.DataFrame(rows)
    return df.sort_values(["tier", "value"], ascending=[True, False]).reset_index(
        drop=True
    )


def signings_by_team_frame(
    result: FreeAgencyResult,
    *,
    phase: str = "expansion",
    cell: str = "{name}",
) -> pd.DataFrame:
    """Who each team signed in free agency, one column per team.

    Rows are rounds, because both phases of free agency are round-robin: the
    expansion teams alternate until their rosters are full, then the existing
    teams replace what they lost, one apiece per pass in the order their
    players came off the board. So row 3 is every team's third signing, not the
    third signing overall, and a team that signed fewer than another gets an em
    dash in the rounds it never reached.

    ``phase`` picks which half to show — ``"expansion"`` for the new teams
    filling out rosters, ``"existing"`` for the original teams replacing
    losses. Columns come out in the order the teams first signed. The
    free-agency counterpart of :func:`drafted_lineup_frame`, laid out the same
    way so the two can be read side by side.
    """
    by_team: dict[int, list] = {}
    names: dict[int, str] = {}
    for signing in sorted(result.signings, key=lambda s: s.order):
        if signing.phase != phase:
            continue
        by_team.setdefault(signing.roster_id, []).append(signing)
        names[signing.roster_id] = signing.team_name

    depth = max((len(v) for v in by_team.values()), default=0)
    columns = {
        names[roster_id]: [
            cell.format(
                name=signings[i].asset.name,
                order=signings[i].order,
                position=signings[i].asset.position,
                value=signings[i].asset.value,
            )
            if i < len(signings)
            else "—"
            for i in range(depth)
        ]
        for roster_id, signings in by_team.items()
    }
    index = pd.Index(range(1, depth + 1), name="round")
    return pd.DataFrame(columns, index=index)


def losses_frame(outcome: ScenarioOutcome) -> pd.DataFrame:
    """Players and value each existing team gave up.

    ``n_players_lost`` counts the players taken in the **lineup draft** only.
    The development slot is excluded from it because a team nominating a
    prospect there and a team nominating a pick would otherwise appear to lose
    different numbers of players, when the rule asked exactly the same of both.
    Those assets are counted in ``n_development_lost``, and everything is in
    ``n_lost`` and ``value_lost``.
    """
    losses = outcome.losses()
    development_ids = {
        a.asset_id for assets in outcome.draft.development.values() for a in assets
    }
    before = {v.roster_id: v for v in outcome.before}
    rows = []
    for team in outcome.before:
        assets = losses.get(team.roster_id, [])
        development = [a for a in assets if a.asset_id in development_ids]
        drafted = [a for a in assets if a.asset_id not in development_ids]
        players = [a for a in drafted if a.is_player]
        picks = [a for a in drafted if a.is_pick]
        lost_value = float(sum(a.value for a in assets))
        rows.append(
            {
                "roster_id": team.roster_id,
                "team_name": team.team_name,
                "n_lost": len(assets),
                "n_players_lost": len(players),
                "n_development_lost": len(development),
                "n_picks_lost": len(picks),
                "value_lost": lost_value,
                "pct_of_total": (
                    lost_value / before[team.roster_id].total_value * 100
                    if before[team.roster_id].total_value
                    else 0.0
                ),
                "players_lost": ", ".join(a.name for a in assets) or "—",
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("value_lost", ascending=False)
        .reset_index(drop=True)
    )


def before_after_frame(outcome: ScenarioOutcome) -> pd.DataFrame:
    """Each existing team's values before and after the expansion, plus deltas."""
    before = {v.roster_id: v for v in outcome.before}
    rows = []
    for after in outcome.after_existing:
        b = before.get(after.roster_id)
        if b is None:
            continue
        rows.append(
            {
                "roster_id": after.roster_id,
                "team_name": after.team_name,
                "total_before": b.total_value,
                "total_after": after.total_value,
                "total_delta": after.total_value - b.total_value,
                "starter_before": b.starter_value,
                "starter_after": after.starter_value,
                "starter_delta": after.starter_value - b.starter_value,
                "bench_before": b.bench_value,
                "bench_after": after.bench_value,
                "bench_delta": after.bench_value - b.bench_value,
            }
        )
    for team in outcome.after_expansion:
        rows.append(
            {
                "roster_id": team.roster_id,
                "team_name": team.team_name,
                "total_before": 0.0,
                "total_after": team.total_value,
                "total_delta": team.total_value,
                "starter_before": 0.0,
                "starter_after": team.starter_value,
                "starter_delta": team.starter_value,
                "bench_before": 0.0,
                "bench_after": team.bench_value,
                "bench_delta": team.bench_value,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True, slots=True)
class ExpansionGap:
    """How far the expansion teams sit behind the weakest existing team.

    Benchmarks are the *lowest* post-draft values among the existing teams
    (``outcome.after_existing``) — the floor an original manager was left at,
    not a pre-expansion baseline. Every expansion team is measured against them
    and floored at zero, so a team already at or above a benchmark contributes
    nothing.

    Three benchmarks, because they answer different questions and are not
    interchangeable:

    - :attr:`total_gap` measures ``total_value`` against the weakest existing
      team's ``total_value``. This is the honest "how much worse off are the
      new teams" number, and a bench surplus *does* offset a starter deficit
      inside it.
    - :attr:`total_starter_gap` and :attr:`total_bench_gap` measure each half of
      the roster against the weakest starters and the weakest bench, which can
      belong to two different teams. They are diagnostics: they say *where* a
      team is short.
    - :attr:`component_gap` is their sum — what it would cost to lift both
      halves over their own floors independently. It is always at least
      :attr:`total_gap` and usually more, because it refuses to let a bench
      surplus pay for a starter deficit. It is also measured against a
      composite that may match no real team, so it is the strictest reading
      rather than the natural one.
    """

    benchmark_starter: float
    benchmark_starter_team: str
    benchmark_bench: float
    benchmark_bench_team: str
    benchmark_total: float
    benchmark_total_team: str
    by_team: pd.DataFrame
    total_starter_gap: float
    total_bench_gap: float
    total_gap: float
    n_existing_teams: int

    @property
    def component_gap(self) -> float:
        """Starter and bench shortfalls added up, each floored separately.

        The stricter ask: no half of the roster may sit below its own floor,
        and a surplus on one side cannot pay for a deficit on the other.
        """
        return self.total_starter_gap + self.total_bench_gap

    @property
    def per_existing_team(self) -> float:
        """Extra donation asked of each existing team to close :attr:`total_gap`."""
        return self.total_gap / self.n_existing_teams if self.n_existing_teams else 0.0

    @property
    def per_existing_team_starter(self) -> float:
        """The starter half of :attr:`per_existing_team`.

        Split out so a commissioner can see which half of the roster the
        shortfall is actually in, rather than just the combined ask.
        """
        return (
            self.total_starter_gap / self.n_existing_teams
            if self.n_existing_teams
            else 0.0
        )

    @property
    def per_existing_team_bench(self) -> float:
        """The bench half of :attr:`per_existing_team`."""
        return (
            self.total_bench_gap / self.n_existing_teams
            if self.n_existing_teams
            else 0.0
        )

    def donations_frame(self) -> pd.DataFrame:
        """The defensible sizes of the extra donation, side by side.

        A commissioner has to pick what the league is making the new teams
        whole *on*, and the answers differ:

        - **starters only** — close the starting-lineup shortfall and leave the
          benches alone, on the reasoning that the new teams fill their benches
          out of free agency anyway;
        - **total value** — close the shortfall in whole-roster value against
          the weakest existing team. A bench built better than the weakest real
          bench counts toward this, so it is usually the smaller ask;
        - **starters + bench, floored separately** — the strict reading, where
          neither half of the roster may sit below its own floor and a bench
          surplus buys nothing.

        One row each, with the total and what it costs every existing team.
        """
        rows = [
            {
                "basis": "starters only",
                "total_gap": self.total_starter_gap,
                "per_existing_team": self.per_existing_team_starter,
            },
            {
                "basis": "total value",
                "total_gap": self.total_gap,
                "per_existing_team": self.per_existing_team,
            },
            {
                "basis": "starters + bench, floored separately",
                "total_gap": self.component_gap,
                "per_existing_team": (
                    self.component_gap / self.n_existing_teams
                    if self.n_existing_teams
                    else 0.0
                ),
            },
        ]
        return pd.DataFrame(rows, columns=["basis", "total_gap", "per_existing_team"])

    def describe(self) -> str:
        """Plain-English summary a commissioner could paste into a league chat."""
        team_word = "team" if self.n_existing_teams == 1 else "teams"
        if self.total_gap <= 0 and self.component_gap <= 0:
            return (
                "No gap — expansion teams already match or exceed the weakest "
                f"existing team on every measure (total {self.benchmark_total:,.0f} "
                f"from {self.benchmark_total_team}, starters "
                f"{self.benchmark_starter:,.0f} from {self.benchmark_starter_team}, "
                f"bench {self.benchmark_bench:,.0f} from {self.benchmark_bench_team})."
            )
        if self.total_gap <= 0:
            return (
                "Expansion teams already match the weakest existing team on total "
                f"value ({self.benchmark_total_team}, {self.benchmark_total:,.0f}) — "
                "their benches make up for their starters. Levelling the starting "
                f"lineups alone would still cost {self.total_starter_gap:,.0f}, or "
                f"{self.per_existing_team_starter:,.0f} from each of the "
                f"{self.n_existing_teams} existing {team_word}."
            )
        head = (
            "Expansion teams trail the weakest existing team "
            f"({self.benchmark_total_team}, {self.benchmark_total:,.0f}) by "
            f"{self.total_gap:,.0f} in total value. Measured half by half they are "
            f"{self.total_starter_gap:,.0f} short on starters and "
            f"{self.total_bench_gap:,.0f} short on bench."
        )
        ask = (
            f"Across {self.n_existing_teams} existing {team_word}, closing the total "
            f"gap costs {self.per_existing_team:,.0f} each in picks or development "
            f"players; levelling the starting lineups alone costs "
            f"{self.per_existing_team_starter:,.0f} each."
        )
        return f"{head} {ask}"


def expansion_gap(outcome: ScenarioOutcome) -> ExpansionGap:
    """How much more value the expansion teams need to match the weakest team.

    Benchmarks are the existing teams' own post-draft minima
    (``outcome.after_existing``), so they reflect what the league actually
    looks like after the draft and free agency rather than a pre-expansion
    baseline. Three are taken — lowest total value, lowest starters, lowest
    bench — and they can belong to three different teams.

    ``total_gap`` is measured on ``total_value`` against the weakest existing
    *team*, not by adding the starter and bench shortfalls together: those are
    measured against two possibly-different teams, and summing them charges the
    league for a bench deficit while ignoring a bench surplus. See
    :attr:`ExpansionGap.component_gap` for that stricter reading.

    Every gap is floored at zero: a team that landed at or above a benchmark
    isn't owed anything back on it.
    """
    existing = outcome.after_existing
    n_existing_teams = len(existing)

    if existing:
        weakest_starter = min(existing, key=lambda v: v.starter_value)
        weakest_bench = min(existing, key=lambda v: v.bench_value)
        weakest_total = min(existing, key=lambda v: v.total_value)
        benchmark_starter = weakest_starter.starter_value
        benchmark_starter_team = weakest_starter.team_name
        benchmark_bench = weakest_bench.bench_value
        benchmark_bench_team = weakest_bench.team_name
        benchmark_total = weakest_total.total_value
        benchmark_total_team = weakest_total.team_name
    else:
        benchmark_starter = benchmark_bench = benchmark_total = 0.0
        benchmark_starter_team = benchmark_bench_team = benchmark_total_team = ""

    columns = [
        "team_name",
        "starter_value",
        "bench_value",
        "total_value",
        "starter_gap",
        "bench_gap",
        "total_gap",
        "component_gap",
    ]
    rows = []
    for team in outcome.after_expansion:
        starter_gap = max(0.0, benchmark_starter - team.starter_value)
        bench_gap = max(0.0, benchmark_bench - team.bench_value)
        rows.append(
            {
                "team_name": team.team_name,
                "starter_value": team.starter_value,
                "bench_value": team.bench_value,
                "total_value": team.total_value,
                "starter_gap": starter_gap,
                "bench_gap": bench_gap,
                "total_gap": max(0.0, benchmark_total - team.total_value),
                "component_gap": starter_gap + bench_gap,
            }
        )
    by_team = (
        pd.DataFrame(rows, columns=columns)
        .sort_values("total_gap", ascending=False)
        .reset_index(drop=True)
    )
    # Summed straight from the (already-floored) per-team rows, so each total
    # ties out to its by_team column by construction.
    total_starter_gap = float(by_team["starter_gap"].sum())
    total_bench_gap = float(by_team["bench_gap"].sum())

    return ExpansionGap(
        benchmark_starter=benchmark_starter,
        benchmark_starter_team=benchmark_starter_team,
        benchmark_bench=benchmark_bench,
        benchmark_bench_team=benchmark_bench_team,
        benchmark_total=benchmark_total,
        benchmark_total_team=benchmark_total_team,
        by_team=by_team,
        total_starter_gap=total_starter_gap,
        total_bench_gap=total_bench_gap,
        total_gap=float(by_team["total_gap"].sum()),
        n_existing_teams=n_existing_teams,
    )


def expansion_gap_frame(outcome: ScenarioOutcome) -> pd.DataFrame:
    """``ExpansionGap.by_team``, for symmetry with the other ``*_frame`` helpers."""
    return expansion_gap(outcome).by_team


def scenario_summary(outcome: ScenarioOutcome) -> dict[str, object]:
    """One-line health check for a scenario."""
    expansion = outcome.after_expansion
    existing = outcome.after_existing
    losses = losses_frame(outcome)
    return {
        "scenario": outcome.name,
        "pool_size": len(outcome.plan.pool()),
        "pool_value": outcome.plan.pool_value,
        "donated_value": outcome.plan.donated_value,
        "picks_made": len(outcome.draft.selections),
        "expansion_total_mean": _mean(v.total_value for v in expansion),
        "expansion_starter_mean": _mean(v.starter_value for v in expansion),
        "expansion_bench_mean": _mean(v.bench_value for v in expansion),
        "existing_starter_mean": _mean(v.starter_value for v in existing),
        "existing_bench_mean": _mean(v.bench_value for v in existing),
        "starter_gap_vs_min": (
            _mean(v.starter_value for v in expansion)
            - min((v.starter_value for v in existing), default=0.0)
        ),
        "max_value_lost": float(losses["value_lost"].max())
        if not losses.empty
        else 0.0,
        "max_players_lost": int(losses["n_players_lost"].max())
        if not losses.empty
        else 0,
        "total_value_lost": float(losses["value_lost"].sum())
        if not losses.empty
        else 0.0,
        "loss_spread": float(losses["value_lost"].std()) if not losses.empty else 0.0,
        "expansion_fa_value": outcome.free_agency.value_added_by_phase()["expansion"],
        "expansion_gap": expansion_gap(outcome).total_gap,
    }


def compare_scenarios(outcomes: Mapping[str, ScenarioOutcome]) -> pd.DataFrame:
    """Side-by-side summary of several scenarios."""
    return pd.DataFrame([scenario_summary(o) for o in outcomes.values()])


def grid_frame(
    outcomes: Mapping[tuple[str, str], ScenarioOutcome],
) -> pd.DataFrame:
    """Long-form summary of an exposure-rule x roster-target grid.

    Adds ``exposure`` and ``roster_target`` columns plus a few grid-specific
    fairness measures, so any metric can be pivoted or plotted by either axis.
    """
    rows = []
    for (exposure, target), outcome in outcomes.items():
        summary = scenario_summary(outcome)
        losses = losses_frame(outcome)
        exposures = exposure_frame(outcome.plan)
        summary.update(
            {
                "exposure": exposure,
                "roster_target": target,
                "nominated_min": int(exposures["n_exposed"].min()),
                "nominated_max": int(exposures["n_exposed"].max()),
                "min_value_lost": float(losses["value_lost"].min()),
                "loss_range": float(
                    losses["value_lost"].max() - losses["value_lost"].min()
                ),
                "worst_pct_lost": float(losses["pct_of_total"].max()),
                "any_shortfall": bool((exposures["shortfall"] > 0).any()),
            }
        )
        rows.append(summary)
    df = pd.DataFrame(rows)
    front = ["exposure", "roster_target"]
    return df[front + [c for c in df.columns if c not in front and c != "scenario"]]


def grid_matrix(
    outcomes: Mapping[tuple[str, str], ScenarioOutcome], metric: str
) -> pd.DataFrame:
    """Pivot one metric into an exposure x roster-target matrix."""
    df = grid_frame(outcomes)
    return df.pivot(index="exposure", columns="roster_target", values=metric)


def _mean(values) -> float:
    items = list(values)
    return float(sum(items) / len(items)) if items else 0.0
