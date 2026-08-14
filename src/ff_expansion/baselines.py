"""Baseline starter / bench values that expansion donations must clear."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean

from .config import DiscountFactor
from .teams import TeamValuation

__all__ = ["BASELINE_POSITIONS", "Baselines", "compute_baselines"]

#: Positions the per-position baseline is built from.
BASELINE_POSITIONS: tuple[str, ...] = ("QB", "RB", "WR", "TE")


@dataclass(frozen=True, slots=True)
class Baselines:
    """The value floor each existing team is asked to expose.

    ``starter_baseline`` is the weakest current team's starting lineup value
    less the starter discount; ``bench_baseline`` is the same for benches. The
    discount is what makes the ask survivable — and ``starter_discount_amount``
    /``bench_discount_amount`` are what a team owes back in picks or taxi
    players under the make-up-the-discount scenario.
    """

    min_starter_value: float
    min_bench_value: float
    starter_baseline: float
    bench_baseline: float
    starter_discount_amount: float
    bench_discount_amount: float
    min_starter_team: str
    min_bench_team: str
    starter_discount: DiscountFactor
    bench_discount: DiscountFactor
    positional_starter_averages: Mapping[str, float] = field(default_factory=dict)
    """The *weakest* team's average starter at each position, discounted.

    Each team averages its own starters at a position; the lowest of those
    averages is what lands here. Same reference point as
    :attr:`starter_baseline` and :attr:`bench_baseline` — the weakest team, not
    the league — so all three baselines describe a floor rather than a norm. A
    position nobody starts is absent.

    Players count under their own position regardless of the slot they fill, so
    a quarterback in SUPER_FLEX averages into QB and a running back in FLEX into
    RB.
    """
    positional_starter_teams: Mapping[str, str] = field(default_factory=dict)
    """Which team set the floor at each position."""

    @property
    def total_baseline(self) -> float:
        return self.starter_baseline + self.bench_baseline

    @property
    def positional_baseline(self) -> float:
        """One weakest-team starter at every position, added up.

        The natural floor for a rule that asks for one player per position:
        rather than a share of some team's whole lineup, it is priced as what a
        starting QB, RB, WR and TE are worth on the league's thinnest roster at
        each. The positions can come from different teams — no single team need
        be that weak everywhere.
        """
        return sum(self.positional_starter_averages.values())

    @property
    def total_discount_amount(self) -> float:
        return self.starter_discount_amount + self.bench_discount_amount

    def for_roster_size(
        self, size: int, *, starter_count: int, bench_slots: int
    ) -> float:
        """Baseline value for a roster of exactly ``size`` players.

        A roster that only fills the starting lineup is held to the starter
        baseline; anything beyond that adds a pro-rated slice of the bench
        baseline. This is what lets the three roster targets (starters only,
        part-filled, full) each get a fair value floor.
        """
        starters = min(size, starter_count)
        bench = max(0, size - starter_count)
        starter_part = (
            self.starter_baseline * starters / starter_count if starter_count else 0.0
        )
        bench_part = self.bench_baseline * bench / bench_slots if bench_slots else 0.0
        return starter_part + bench_part

    def describe(self) -> str:  # pragma: no cover - display only
        return (
            f"Starter baseline {self.starter_baseline:,.0f} "
            f"(min {self.min_starter_value:,.0f} from {self.min_starter_team}, "
            f"-{self.starter_discount_amount:,.0f})\n"
            f"Bench baseline   {self.bench_baseline:,.0f} "
            f"(min {self.min_bench_value:,.0f} from {self.min_bench_team}, "
            f"-{self.bench_discount_amount:,.0f})\n"
            f"Positional       {self.positional_baseline:,.0f} "
            + ", ".join(
                f"{position} {value:,.0f} "
                f"({self.positional_starter_teams.get(position, '?')})"
                for position, value in self.positional_starter_averages.items()
            )
        )


def compute_baselines(
    valuations: Sequence[TeamValuation],
    *,
    starter_discount: DiscountFactor | None = None,
    bench_discount: DiscountFactor | None = None,
    starter_quantile: float | None = None,
    bench_quantile: float | None = None,
    positions: Sequence[str] = BASELINE_POSITIONS,
) -> Baselines:
    """Derive starter, bench and per-position baselines across the current teams.

    Every reference point is the league *minimum* by default: the weakest
    starting lineup, the weakest bench, and the weakest average starter at each
    position. Passing a quantile in ``[0, 1]`` uses that quantile of the
    distribution instead for the starter and bench baselines, which is steadier
    when one team is a extreme outlier (``0.0`` reproduces the minimum).
    """
    if not valuations:
        raise ValueError("compute_baselines needs at least one team")

    starter_discount = starter_discount or DiscountFactor()
    bench_discount = bench_discount or DiscountFactor()

    by_starter = sorted(valuations, key=lambda v: v.starter_value)
    by_bench = sorted(valuations, key=lambda v: v.bench_value)
    weakest_positional = _weakest_positional_averages(valuations, positions)

    min_starter, starter_team = _reference(
        [(v.starter_value, v.team_name) for v in by_starter], starter_quantile
    )
    min_bench, bench_team = _reference(
        [(v.bench_value, v.team_name) for v in by_bench], bench_quantile
    )

    return Baselines(
        min_starter_value=min_starter,
        min_bench_value=min_bench,
        starter_baseline=starter_discount.apply(min_starter),
        bench_baseline=bench_discount.apply(min_bench),
        starter_discount_amount=starter_discount.amount(min_starter),
        bench_discount_amount=bench_discount.amount(min_bench),
        min_starter_team=starter_team,
        min_bench_team=bench_team,
        starter_discount=starter_discount,
        bench_discount=bench_discount,
        positional_starter_averages={
            position: starter_discount.apply(value)
            for position, (value, _) in weakest_positional.items()
        },
        positional_starter_teams={
            position: team for position, (_, team) in weakest_positional.items()
        },
    )


def _weakest_positional_averages(
    valuations: Sequence[TeamValuation], positions: Sequence[str]
) -> dict[str, tuple[float, str]]:
    """The lowest per-team starter average at each position, and whose it is.

    Each team contributes one number per position — the mean of its own
    starters there — and the weakest of those is the floor. Players are grouped
    by their own position, not by the slot they occupy, so a quarterback
    starting in SUPER_FLEX counts toward QB and a running back in FLEX counts
    toward RB. Teams that start nobody at a position are skipped rather than
    counted as zero, which would drop the floor to nothing.
    """
    weakest: dict[str, tuple[float, str]] = {}
    for position in positions:
        per_team = [
            (fmean(values), team.team_name)
            for team in valuations
            if (values := [a.value for a in team.starters if a.position == position])
        ]
        if per_team:
            weakest[position] = min(per_team)
    return weakest


def _reference(
    sorted_pairs: list[tuple[float, str]], quantile: float | None
) -> tuple[float, str]:
    if quantile is None:
        return sorted_pairs[0]
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    index = min(len(sorted_pairs) - 1, round(quantile * (len(sorted_pairs) - 1)))
    return sorted_pairs[index]
