"""pandas views over valuations, exposure plans and draft results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from .baselines import Baselines
from .draft import DraftResult
from .freeagency import FreeAgencyResult
from .pipeline import ScenarioOutcome
from .scenarios import ExposurePlan
from .teams import TeamValuation

__all__ = [
    "baseline_frame",
    "before_after_frame",
    "compare_scenarios",
    "draft_frame",
    "exposed_players_frame",
    "exposure_frame",
    "free_agency_frame",
    "grid_frame",
    "grid_matrix",
    "losses_frame",
    "roster_frame",
    "scenario_summary",
    "team_value_frame",
]


def team_value_frame(valuations: Sequence[TeamValuation]) -> pd.DataFrame:
    """One row per team: total, roster, starter, bench, taxi and pick value."""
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


def losses_frame(outcome: ScenarioOutcome) -> pd.DataFrame:
    """Players and value each existing team gave up."""
    losses = outcome.losses()
    before = {v.roster_id: v for v in outcome.before}
    rows = []
    for team in outcome.before:
        assets = losses.get(team.roster_id, [])
        players = [a for a in assets if a.is_player]
        picks = [a for a in assets if a.is_pick]
        lost_value = float(sum(a.value for a in assets))
        rows.append(
            {
                "roster_id": team.roster_id,
                "team_name": team.team_name,
                "n_lost": len(assets),
                "n_players_lost": len(players),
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
