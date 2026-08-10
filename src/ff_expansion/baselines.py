"""Baseline starter / bench values that expansion donations must clear."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .config import DiscountFactor
from .teams import TeamValuation

__all__ = ["Baselines", "compute_baselines"]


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

    @property
    def total_baseline(self) -> float:
        return self.starter_baseline + self.bench_baseline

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
            f"-{self.bench_discount_amount:,.0f})"
        )


def compute_baselines(
    valuations: Sequence[TeamValuation],
    *,
    starter_discount: DiscountFactor | None = None,
    bench_discount: DiscountFactor | None = None,
    starter_quantile: float | None = None,
    bench_quantile: float | None = None,
) -> Baselines:
    """Derive starter and bench baselines across the current teams.

    By default the reference point is the league *minimum*. Passing a quantile
    in ``[0, 1]`` uses that quantile of the distribution instead, which is
    steadier when one team is a extreme outlier (``0.0`` reproduces the minimum).
    """
    if not valuations:
        raise ValueError("compute_baselines needs at least one team")

    starter_discount = starter_discount or DiscountFactor()
    bench_discount = bench_discount or DiscountFactor()

    by_starter = sorted(valuations, key=lambda v: v.starter_value)
    by_bench = sorted(valuations, key=lambda v: v.bench_value)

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
    )


def _reference(
    sorted_pairs: list[tuple[float, str]], quantile: float | None
) -> tuple[float, str]:
    if quantile is None:
        return sorted_pairs[0]
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    index = min(len(sorted_pairs) - 1, round(quantile * (len(sorted_pairs) - 1)))
    return sorted_pairs[index]
