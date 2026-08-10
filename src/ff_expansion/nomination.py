"""Choosing which assets a team nominates to hit a required donation value.

The core problem is a subset-sum: given a team's assets and a value target,
find the subset that clears the target while giving up as little as possible.
A rational manager exposes the *cheapest* qualifying set, so the default
objective is to minimize overshoot.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .models import Asset, total_value

__all__ = [
    "Selection",
    "select_count",
    "select_exact_count",
    "select_to_target",
    "select_two_pools",
]


@dataclass(frozen=True, slots=True)
class Selection:
    """The outcome of one nomination problem."""

    assets: tuple[Asset, ...] = ()
    target: float = 0.0
    feasible: bool = True
    """False when even the whole eligible pool cannot reach ``target``."""

    @property
    def value(self) -> float:
        return total_value(self.assets)

    @property
    def overshoot(self) -> float:
        return self.value - self.target

    @property
    def shortfall(self) -> float:
        return max(0.0, self.target - self.value)

    def __len__(self) -> int:
        return len(self.assets)

    def __iter__(self):
        return iter(self.assets)


def select_to_target(
    pool: Sequence[Asset],
    target: float,
    *,
    max_count: int | None = None,
    min_count: int = 0,
    resolution: float = 25.0,
    prefer_fewer: bool = True,
    key: Callable[[Asset], float] | None = None,
) -> Selection:
    """Smallest-value subset of ``pool`` whose value reaches ``target``.

    Solved exactly with a bounded 0/1 knapsack over values discretized to
    ``resolution`` (a coarser resolution is faster and, for trade values in the
    thousands, indistinguishable). Ties on value are broken toward fewer
    players when ``prefer_fewer`` is set.

    Discretization rounds asset values *down* and the target *up*, so a
    selection the solver calls feasible always clears the target in real value
    — a donation that lands a rounding error short of the bar would not be a
    donation.

    If the whole pool cannot reach ``target``, the entire pool is returned with
    ``feasible=False`` — the caller decides whether to top up with picks.
    """
    value_of = key or (lambda a: a.value)
    eligible = [a for a in pool if value_of(a) >= 0]
    if target <= 0:
        return Selection(assets=(), target=target, feasible=True)

    scale = max(resolution, 1e-9)
    target_s = math.ceil(target / scale)
    weighted = [(a, int(value_of(a) / scale)) for a in eligible]
    # Assets that round down to nothing cannot help reach the target.
    items = [a for a, w in weighted if w > 0]
    scaled = [w for _, w in weighted if w > 0]

    if sum(scaled) < target_s:
        return Selection(assets=tuple(eligible), target=target, feasible=False)

    cap = target_s + (max(scaled) if scaled else 0)

    limit = max_count if max_count is not None else len(items)
    # best[s] = (count, prev_state_sum, item_index) for the cheapest way to hit
    # exactly s; None when s is unreachable.
    best: list[tuple[int, int, int] | None] = [None] * (cap + 1)
    best[0] = (0, -1, -1)

    for idx, weight in enumerate(scaled):
        for s in range(cap, weight - 1, -1):
            prev = best[s - weight]
            if prev is None:
                continue
            count = prev[0] + 1
            if count > limit:
                continue
            current = best[s]
            if current is None or count < current[0]:
                best[s] = (count, s - weight, idx)

    reachable = [
        (s, entry)
        for s, entry in enumerate(best)
        if entry is not None and s >= target_s and entry[0] >= min_count
    ]
    if not reachable:
        # Count limits made the target unreachable; fall back to the most
        # valuable allowed set.
        ordered = sorted(items, key=lambda a: -value_of(a))[: limit or len(items)]
        return Selection(assets=tuple(ordered), target=target, feasible=False)

    if prefer_fewer:
        chosen_sum, _ = min(reachable, key=lambda pair: (pair[0], pair[1][0]))
    else:
        chosen_sum, _ = min(reachable, key=lambda pair: (pair[0], -pair[1][0]))

    picked: list[Asset] = []
    s = chosen_sum
    while s > 0:
        entry = best[s]
        assert entry is not None
        _, prev_sum, idx = entry
        picked.append(items[idx])
        s = prev_sum
    picked.sort(key=lambda a: (-value_of(a), a.name))
    return Selection(assets=tuple(picked), target=target, feasible=True)


def select_exact_count(
    pool: Sequence[Asset],
    count: int,
    *,
    target: float = 0.0,
    resolution: float = 25.0,
    key: Callable[[Asset], float] | None = None,
) -> Selection:
    """The cheapest subset of exactly ``count`` players that reaches ``target``.

    This is the "everyone nominates the same number of players" rule: the count
    is fixed by how many bodies the expansion rosters need, and the value target
    is the floor those players have to clear. Among all sets of exactly ``count``
    players clearing the floor, the one giving up the least value wins.

    Unlike :func:`select_to_target`, cardinality is a dimension of the search
    rather than a filter, so an exact count is always honoured when the pool is
    big enough. If no ``count``-sized set can reach ``target``, the most
    valuable ``count`` players are returned with ``feasible=False``.

    Candidates are enumerated over discretized sums but every one is scored on
    its *real* value before being accepted, so the result never lands short of
    ``target`` through rounding and ``feasible`` is exact.
    """
    value_of = key or (lambda a: a.value)
    items = [a for a in pool if value_of(a) >= 0]
    if count <= 0:
        return Selection(assets=(), target=target, feasible=True)

    def finish(assets: Sequence[Asset], *, feasible: bool) -> Selection:
        ordered = sorted(assets, key=lambda a: (-value_of(a), a.name))
        return Selection(assets=tuple(ordered), target=target, feasible=feasible)

    richest = sorted(items, key=lambda a: (-value_of(a), a.name))[:count]
    if len(items) <= count:
        reached = sum(map(value_of, items)) >= target
        return finish(items, feasible=len(items) == count and reached)

    scale = max(resolution, 1e-9)
    weights = [int(value_of(a) / scale) for a in items]
    target_s = math.ceil(target / scale) if target > 0 else 0
    heaviest = max(weights)
    # The optimum is bounded two ways: it is never lighter than the `count`
    # cheapest players (cardinality is forced), and swapping one player into a
    # set that is still short overshoots by at most one player, so it never
    # exceeds the target by more than the heaviest player. Sizing the search to
    # the larger of the two keeps every relevant sum reachable — a cap set only
    # from the target would clamp, and silently return a far worse set.
    cap = max(target_s + heaviest, sum(sorted(weights)[:count]))

    # reach[k][s] -> (previous_sum, item_index) for one k-sized subset whose
    # floored weights sum to s.
    reach: list[dict[int, tuple[int, int]]] = [{} for _ in range(count + 1)]
    reach[0][0] = (-1, -1)
    for idx, weight in enumerate(weights):
        for k in range(min(count, idx + 1), 0, -1):
            for prev_sum in list(reach[k - 1]):
                total = prev_sum + weight
                if total <= cap:
                    reach[k].setdefault(total, (prev_sum, idx))

    def rebuild(total: int) -> list[Asset]:
        picked: list[Asset] = []
        s, k = total, count
        while k > 0:
            prev_sum, idx = reach[k][s]
            picked.append(items[idx])
            s, k = prev_sum, k - 1
        return picked

    # Flooring loses under `count * scale` in total, so anything below this
    # bound cannot reach the target however it is reconstructed.
    floor_bound = max(0, target_s - count)
    for total in sorted(s for s in reach[count] if s >= floor_bound):
        candidate = rebuild(total)
        if sum(map(value_of, candidate)) >= target:
            return finish(candidate, feasible=True)

    # Nothing in the enumeration cleared it; the richest set is the last word.
    return finish(richest, feasible=sum(map(value_of, richest)) >= target)


def select_count(
    pool: Sequence[Asset], count: int, *, cheapest: bool = True
) -> Selection:
    """Nominate a fixed number of players — the cheapest ``count`` by default."""
    ordered = sorted(pool, key=lambda a: (a.value if cheapest else -a.value, a.name))
    picked = ordered[:count]
    picked.sort(key=lambda a: (-a.value, a.name))
    return Selection(
        assets=tuple(picked),
        target=0.0,
        feasible=len(picked) == min(count, len(pool)),
    )


@dataclass(frozen=True, slots=True)
class TwoPoolSelection:
    """Two disjoint nominated sets, one per baseline."""

    starters: Selection
    bench: Selection
    extra: tuple[Asset, ...] = field(default=())

    @property
    def assets(self) -> tuple[Asset, ...]:
        return (*self.starters.assets, *self.bench.assets, *self.extra)

    @property
    def value(self) -> float:
        return total_value(self.assets)

    @property
    def feasible(self) -> bool:
        return self.starters.feasible and self.bench.feasible

    @property
    def shortfall(self) -> float:
        return self.starters.shortfall + self.bench.shortfall


def select_two_pools(
    starter_pool: Sequence[Asset],
    bench_pool: Sequence[Asset],
    *,
    starter_target: float,
    bench_target: float,
    resolution: float = 25.0,
    max_starters: int | None = None,
    max_bench: int | None = None,
) -> TwoPoolSelection:
    """Nominate one set against the starter baseline and one against the bench.

    The sets are kept disjoint: the starter set is solved first from
    ``starter_pool``, then anything it consumed is removed from ``bench_pool``
    before the bench set is solved.
    """
    starters = select_to_target(
        starter_pool, starter_target, resolution=resolution, max_count=max_starters
    )
    used = {a.asset_id for a in starters.assets}
    remaining = [a for a in bench_pool if a.asset_id not in used]
    bench = select_to_target(
        remaining, bench_target, resolution=resolution, max_count=max_bench
    )
    return TwoPoolSelection(starters=starters, bench=bench)
