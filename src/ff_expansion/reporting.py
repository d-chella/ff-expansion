"""pandas views over valuations, exposure plans and draft results."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean

import pandas as pd

from .baselines import BASELINE_POSITIONS, Baselines
from .config import DraftOrder
from .draft import GAP_DONATION_POOL, DraftResult
from .freeagency import FreeAgencyResult
from .models import Asset, AssetGroup, AssetKind, DraftPickId, total_value
from .pipeline import ScenarioOutcome
from .scenarios import ExposurePlan
from .teams import TeamValuation, value_teams

__all__ = [
    "BENCH_TIERS",
    "ExpansionGap",
    "PickEquivalent",
    "ProtectionDonation",
    "apply_protection_gap_donation",
    "baseline_frame",
    "before_after_frame",
    "compare_scenarios",
    "development_frame",
    "draft_frame",
    "equivalent_pick",
    "expansion_gap",
    "expansion_gap_frame",
    "expansion_lineup_frame",
    "exposed_players_frame",
    "exposure_frame",
    "free_agency_frame",
    "free_agent_bench_frame",
    "free_agent_bench_tier_frame",
    "free_agent_roster_frame",
    "free_agent_value_frame",
    "grid_frame",
    "grid_matrix",
    "lineup_frame",
    "losses_frame",
    "positional_baseline_frame",
    "positional_starter_comparison",
    "positional_starter_frame",
    "protection_gap_donation",
    "roster_frame",
    "scenario_summary",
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

    ``by_team`` also carries ``starter_pct_of_weakest``/``total_pct_of_weakest``
    — each expansion team's starter/total value as a percentage of the same
    benchmark its gap is measured against (the weakest existing team on that
    metric), so 100% means level with the floor and the gap columns are just
    ``(100 - pct)%`` of the benchmark in dollar terms.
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
        "starter_pct_of_weakest",
        "total_pct_of_weakest",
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
                "starter_pct_of_weakest": (
                    team.starter_value / benchmark_starter * 100
                    if benchmark_starter
                    else 0.0
                ),
                "total_pct_of_weakest": (
                    team.total_value / benchmark_total * 100 if benchmark_total else 0.0
                ),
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


@dataclass(frozen=True, slots=True)
class ProtectionDonation:
    """The average pick each existing team would owe to close the starting-
    lineup gap left by a protect-based scenario.

    A protect rule (expose everything but the lineup) has no value floor, so
    nothing in the exposure step guarantees the new teams end up competitive —
    unlike the nomination rules, whose whole point is a floor. This prices what
    it would take to make one up after the fact: every existing team owes the
    same share, ``gap.total_starter_gap / n_existing_teams``, regardless of how
    big a hand any one of them had in causing the shortfall.

    It is necessarily computed post-hoc — the gap it closes is itself a
    post-draft, post-free-agency quantity, so no exposure strategy could price
    it in while deciding what to expose. ``pick_round``/``pick_season`` are not
    the pick actually used (a flat, equal-value asset is simpler to reason
    about and keeps the total exact); they name whichever real round in the
    league's own pick market prices closest to it, purely so the number reads
    as "about a 3rd" instead of a bare figure.
    """

    pick_value: float
    """Value of the average pick, per existing team."""
    pick_round: int | None
    pick_season: int | None
    n_existing_teams: int
    pick_reference_value: float | None = None
    """What the named round actually trades for in the league's own market.

    Kept so the label can say how many of that pick the donation comes to. The
    named round is only the *closest* one; when the gap is bigger than any pick
    a team holds, the closest is still well short, and calling that "about a
    1st" would understate the ask by whatever the gap between them is.
    """
    by_expansion_team: dict[int, list[Asset]] = field(default_factory=dict)
    """Donated-pick assets landing with each expansion roster id."""
    by_existing_team: dict[int, Asset] = field(default_factory=dict)
    """The one donated-pick asset charged to each existing roster id."""

    @property
    def total_value(self) -> float:
        return self.pick_value * self.n_existing_teams

    @property
    def label(self) -> str:
        if self.pick_value <= 0:
            return "no donation needed"
        return _pick_multiple_label(
            self.pick_value,
            self.pick_season,
            self.pick_round,
            self.pick_reference_value or 0.0,
        )

    def describe(self) -> str:
        """Plain-English summary a commissioner could paste into a league chat."""
        if self.pick_value <= 0:
            return (
                "The protected rosters already leave the new teams competitive "
                "at starter — no top-up pick is needed."
            )
        team_word = "team" if self.n_existing_teams == 1 else "teams"
        return (
            f"Closing the starting-lineup gap this way costs each of the "
            f"{self.n_existing_teams} existing {team_word} {self.pick_value:,.0f} "
            f"in value — {self.label} — for {self.total_value:,.0f} in total, "
            "split across the expansion teams."
        )


def _pick_multiple_label(
    target_value: float, season: int | None, pick_round: int | None, reference: float
) -> str:
    """``~2028 1st``, or ``~1.7 x 2028 1st`` when the target outgrows one pick.

    The nearest round can still be nowhere near the target: if the value is
    worth more than any pick in that season, the closest is simply the richest
    one, and naming it alone reads as though that pick is worth the whole
    figure. Stating the multiple keeps the two apart.
    """
    if pick_round is None or season is None:
        return f"{target_value:,.0f} in picks"
    pick_id = DraftPickId(season=season, round=pick_round, original_roster_id=0)
    if not reference:
        return f"~{pick_id.label()}"
    multiple = target_value / reference
    # Within rounding of one pick, naming the pick alone is the clearer reading.
    # Outside that it is not "about a 1st" in any useful sense.
    if 0.9 <= multiple <= 1.1:
        return f"~{pick_id.label()}"
    return f"~{multiple:.1f} x {pick_id.label()}"


@dataclass(frozen=True, slots=True)
class PickEquivalent:
    """What a given value is worth in one season's draft picks."""

    season: int
    target_value: float
    pick_round: int | None
    pick_value: float
    """What that round trades for in the league's own market."""

    @property
    def multiple(self) -> float:
        """How many of that pick the target value comes to."""
        return self.target_value / self.pick_value if self.pick_value else 0.0

    @property
    def label(self) -> str:
        return _pick_multiple_label(
            self.target_value, self.season, self.pick_round, self.pick_value
        )


def equivalent_pick(
    valuations: Sequence[TeamValuation], target_value: float, *, season: int
) -> PickEquivalent:
    """Which round in ``season`` prices closest to ``target_value``.

    Priced off the picks the league's own teams hold, so the answer is in the
    same market as everything else here rather than a generic pick chart. Use
    :attr:`PickEquivalent.label` for the readable form — it says how many of
    that pick the value comes to when it is worth more than one.
    """
    by_round: dict[int, list[float]] = defaultdict(list)
    for team in valuations:
        for pick in team.picks:
            if pick.pick_id is not None and pick.pick_id.season == season:
                by_round[pick.pick_id.round].append(pick.value)

    if not by_round:
        return PickEquivalent(
            season=season, target_value=target_value, pick_round=None, pick_value=0.0
        )

    averages = {rnd: fmean(values) for rnd, values in by_round.items()}
    best = min(averages, key=lambda rnd: abs(averages[rnd] - target_value))
    return PickEquivalent(
        season=season,
        target_value=target_value,
        pick_round=best,
        pick_value=averages[best],
    )


def protection_gap_donation(
    outcome: ScenarioOutcome,
    *,
    draft_order: DraftOrder | None = None,
    min_pick_season: int | None = None,
) -> ProtectionDonation:
    """Price the average pick a protect-scenario's existing teams would owe to
    close the post-draft starting-lineup gap, and work out where it lands.

    Sized off :attr:`ExpansionGap.total_starter_gap` — the bench is left alone,
    since the base case (see the free-agency notebook) already has the new
    teams covering it on their own.

    ``min_pick_season`` restricts which pick seasons the "about a 3rd" label is
    drawn from to that season or later; it defaults to the league's next pick
    season (no restriction beyond that). Nobody actually chooses this pick — it
    is a synthetic, equal-value stand-in charged to every existing team alike,
    unlike the nomination rules' development slot, where a team offers a real
    pick of its own choosing — so it should be labelled from years that are
    still realistically clean across the whole league, not whichever a
    particular team happens to still hold from a season already thick with
    trades. Set it explicitly where that matters; this function has no way to
    know it on its own.

    Distribution mirrors the development slot: an equal-value pick per existing
    team, handed to the expansion teams in draft order (rotated so the same
    team does not open every pool — see :data:`~ff_expansion.draft.GAP_DONATION_POOL`).

    Pure — it only computes where the picks *would* land, it does not add them
    to anyone's roster. Call :func:`apply_protection_gap_donation` for that;
    this one is safe to call as often as you like just to preview the number.
    """
    gap = expansion_gap(outcome)
    n_existing = gap.n_existing_teams
    pick_value = gap.per_existing_team_starter
    existing = outcome.after_existing
    expansion = outcome.after_expansion

    if pick_value <= 0 or n_existing == 0 or not expansion:
        return ProtectionDonation(
            pick_value=0.0,
            pick_round=None,
            pick_season=None,
            n_existing_teams=n_existing,
        )

    floor_season = min_pick_season or (
        outcome.settings.season + 1 if outcome.settings.season else None
    )
    pick_round, pick_season, pick_reference = _nearest_pick_round(
        existing, pick_value, floor_season
    )

    by_existing: dict[int, Asset] = {}
    donated: list[Asset] = []
    for team in existing:
        pick_id = (
            DraftPickId(
                season=pick_season, round=pick_round, original_roster_id=team.roster_id
            )
            if pick_round is not None and pick_season is not None
            else None
        )
        asset = Asset(
            asset_id=f"gap-donation-{team.roster_id}",
            name=(pick_id.label() if pick_id else "average pick") + " (gap donation)",
            kind=AssetKind.PICK,
            group=AssetGroup.PICK,
            position="PICK",
            value=pick_value,
            base_value=pick_value,
            roster_id=team.roster_id,
            pick_id=pick_id,
        )
        by_existing[team.roster_id] = asset
        donated.append(asset)

    order = (draft_order or DraftOrder()).sequence(
        len(expansion), -(-len(donated) // len(expansion)), pool=GAP_DONATION_POOL
    )
    by_expansion: dict[int, list[Asset]] = {t.roster_id: [] for t in expansion}
    for asset, team_index in zip(donated, order, strict=False):
        team = expansion[team_index]
        by_expansion[team.roster_id].append(asset)

    return ProtectionDonation(
        pick_value=pick_value,
        pick_round=pick_round,
        pick_season=pick_season,
        pick_reference_value=pick_reference,
        n_existing_teams=n_existing,
        by_expansion_team=by_expansion,
        by_existing_team=by_existing,
    )


def apply_protection_gap_donation(
    outcome: ScenarioOutcome,
    *,
    draft_order: DraftOrder | None = None,
    min_pick_season: int | None = None,
) -> ProtectionDonation:
    """:func:`protection_gap_donation`, applied to ``outcome`` in place.

    Adds the donated-pick assets onto ``outcome.after_expansion[*].picks`` (so
    every extras chart/frame picks them up through :attr:`TeamValuation.picks`
    without further wiring) and onto ``outcome.draft.gap_donations`` (so
    :meth:`DraftResult.losses_by_team` — and therefore :func:`losses_frame` —
    counts them against the existing teams that owe them). Call once per
    outcome; calling twice would donate the gap twice, both in the extras
    expansion teams show and in what existing teams are charged for.
    """
    donation = protection_gap_donation(
        outcome, draft_order=draft_order, min_pick_season=min_pick_season
    )
    for team in outcome.after_expansion:
        team.picks.extend(donation.by_expansion_team.get(team.roster_id, []))
    outcome.draft.gap_donations = {
        team.roster_id: [donation.by_existing_team[team.roster_id]]
        for team in outcome.after_existing
        if team.roster_id in donation.by_existing_team
    }
    return donation


def _nearest_pick_round(
    existing: Sequence[TeamValuation], target_value: float, min_season: int | None
) -> tuple[int | None, int | None, float | None]:
    """Which (season, round) in the league's own pick market prices closest to
    ``target_value``, for a readable label — not used for the actual value.

    Restricted to ``min_season`` or later when any such picks exist, so "about
    a 3rd" names a season that is not already thick with trades; falls back to
    every season held if that restriction leaves nothing (a team with no
    future picks that far out, say).
    """
    by_round: dict[tuple[int, int], list[float]] = defaultdict(list)
    for team in existing:
        for pick in team.picks:
            if pick.pick_id is not None:
                by_round[pick.pick_id.season, pick.pick_id.round].append(pick.value)

    if not by_round:
        return None, None, None

    eligible = {
        k: v for k, v in by_round.items() if min_season is None or k[0] >= min_season
    }
    pool = eligible or by_round
    round_avgs = {key: fmean(values) for key, values in pool.items()}
    best = min(round_avgs, key=lambda key: abs(round_avgs[key] - target_value))
    best_season, best_round = best
    return best_round, best_season, round_avgs[best]


def _slot_labels(slots: Sequence[str]) -> list[str]:
    """Slot names, numbered only where the lineup has more than one.

    ``QB`` stays ``QB``; two running back slots become ``RB 1`` and ``RB 2``,
    so the rows are unique without numbering slots that never repeat.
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


def lineup_frame(teams: Sequence[TeamValuation]) -> pd.DataFrame:
    """Who each team starts, slots down the rows and teams across the columns.

    Names only. Every other frame here carries the values; repeating them
    inside the lineup would bury the one thing this view is for.
    """
    if not teams:
        return pd.DataFrame()

    frame = pd.DataFrame(
        {
            team.team_name: [
                asset.name if asset is not None else "—"
                for _, asset in team.lineup.slots
            ]
            for team in teams
        },
        index=_slot_labels([slot for slot, _ in teams[0].lineup.slots]),
    )
    frame.index.name = "slot"
    return frame


def expansion_lineup_frame(
    outcome: ScenarioOutcome, *, drafted_only: bool = True
) -> pd.DataFrame:
    """Who each expansion team starts, one column per team.

    Rows are the league's starting slots in lineup order, so the new teams read
    side by side position by position — the answer to "what does this rule
    actually leave them with", which a value total never quite gives.

    ``drafted_only`` (the default) builds the lineup from the draft alone,
    before free agency. That is what isolates the *rule*: free agency is open
    to everyone and identical whichever exposure rule the league picks, so a
    waiver-wire receiver sliding into a starting slot flatters the draft for
    something the draft did not do. Set it False to see the lineup the team
    would actually field on opening day, free agents included.
    """
    teams = (
        value_teams(outcome.draft.expansion_rosters, outcome.settings)
        if drafted_only
        else outcome.after_expansion
    )
    return lineup_frame(teams)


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
