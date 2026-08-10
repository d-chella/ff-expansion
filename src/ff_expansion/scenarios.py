"""Expansion scenarios: which players each existing team makes available.

Every scenario produces an :class:`ExposurePlan` — the pool the expansion draft
then runs against. Strategies are interchangeable, so the same draft simulator
and reporting work across all of them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .baselines import Baselines
from .config import ExpansionConfig, RosterTarget
from .models import Asset, AssetGroup, LeagueSettings, total_value
from .nomination import (
    select_count,
    select_exact_count,
    select_to_target,
    select_two_pools,
)
from .teams import TeamValuation

__all__ = [
    "STANDARD_EXPOSURES",
    "STANDARD_SCENARIOS",
    "ExposurePlan",
    "ExposureScenario",
    "ExposureStrategy",
    "NominateCountStrategy",
    "NominateValueStrategy",
    "PickDonationTopUp",
    "ProtectStrategy",
    "ScenarioContext",
    "TeamExposure",
    "TwoPoolNominateStrategy",
    "build_exposure_plan",
]


@dataclass(frozen=True, slots=True)
class ScenarioContext:
    """Everything a strategy needs beyond the team it is working on."""

    settings: LeagueSettings
    baselines: Baselines
    config: ExpansionConfig
    n_existing_teams: int

    @property
    def new_teams(self) -> int:
        return self.config.new_teams

    def scaled(self, baseline: float, mode: str) -> float:
        """Resolve a baseline into a per-team nomination target.

        - ``"full"`` asks every team for a set worth the whole baseline.
        - ``"per_team"`` splits one baseline evenly across the current teams, so
          the league collectively puts up one weak roster's worth.
        - ``"share"`` spreads ``new_teams`` baselines across the current teams,
          so each expansion team can reach the baseline.
        """
        if mode == "full":
            return baseline
        if self.n_existing_teams == 0:
            return baseline
        if mode == "per_team":
            return baseline / self.n_existing_teams
        if mode == "share":
            return baseline * self.new_teams / self.n_existing_teams
        raise ValueError("target_mode must be 'full', 'per_team' or 'share'")

    def per_team(self, baseline: float) -> float:
        """One baseline split evenly across the current teams."""
        return self.scaled(baseline, "per_team")

    def expansion_roster_size(self, roster_target: RosterTarget) -> int:
        """How many players each expansion team needs to draft."""
        return roster_target.resolve(
            starter_count=self.settings.starter_count,
            active_roster_size=self.settings.normalized_roster_size,
        )

    def bench_slots_to_fill(self, roster_target: RosterTarget) -> int:
        """Bench slots each expansion team fills from the draft."""
        return max(
            0, self.expansion_roster_size(roster_target) - self.settings.starter_count
        )

    def _per_team(self, needed: int) -> int:
        if self.n_existing_teams == 0:
            return 0
        return math.ceil(needed / self.n_existing_teams)

    def nominations_per_team(self, roster_target: RosterTarget) -> int:
        """Players each existing team nominates so the pool fills the new rosters.

        With 6 existing teams, 2 expansion teams and a 9-slot starting lineup,
        the pool needs ``2 x 9 = 18`` players, so every team nominates 3. Rounded
        up, so the pool is never short.
        """
        return self._per_team(
            self.new_teams * self.expansion_roster_size(roster_target)
        )

    def starter_nominations_per_team(self) -> int:
        """Players each team nominates toward the expansion starting lineups."""
        return self._per_team(self.new_teams * self.settings.starter_count)

    def bench_nominations_per_team(self, roster_target: RosterTarget) -> int:
        """Players each team nominates toward the expansion benches.

        Zero when the new teams only draft a starting lineup.
        """
        return self._per_team(self.new_teams * self.bench_slots_to_fill(roster_target))

    def bench_fill_fraction(self, roster_target: RosterTarget) -> float:
        """Share of a full bench the expansion teams draft, in ``[0, 1]``.

        A starters-only draft fills none of the bench, so the bench floor goes
        to zero; a full-roster draft fills all of it.
        """
        if not self.settings.bench_slots:
            return 0.0
        return self.bench_slots_to_fill(roster_target) / self.settings.bench_slots

    def expansion_budget(self, roster_target: RosterTarget) -> float:
        """Total value the pool needs to carry across all the expansion teams.

        One baseline roster each, scaled to the slots actually being drafted:
        the whole starter baseline, plus the share of the bench baseline that
        the roster target fills.
        """
        per_new_team = self.baselines.starter_baseline + (
            self.baselines.bench_baseline * self.bench_fill_fraction(roster_target)
        )
        return per_new_team * self.new_teams

    def starter_floor(self) -> float:
        """Each current team's share of the expansion starting lineups.

        Scaled by ``new_teams / existing_teams``, not just divided by the
        current teams: one baseline split six ways cannot equip two new
        rosters, and a floor smaller than the cheapest players it is meant to
        constrain does nothing at all.
        """
        return self.scaled(self.baselines.starter_baseline, "share")

    def bench_floor(self, roster_target: RosterTarget) -> float:
        """Each team's share of the expansion benches, scaled to the slots filled.

        Zero when the new teams draft only a starting lineup, rising to the full
        bench baseline's share when they draft a complete roster.
        """
        return self.scaled(
            self.baselines.bench_baseline * self.bench_fill_fraction(roster_target),
            "share",
        )

    def combined_floor(self, roster_target: RosterTarget) -> float:
        """Per-team floor for a single nominated set: starters plus scaled bench.

        Equals :meth:`expansion_budget` divided across the current teams, so the
        floor grows with the nomination count and keeps binding.
        """
        return self.starter_floor() + self.bench_floor(roster_target)

    def baseline_for(self, roster_target: RosterTarget) -> float:
        """Alias of :meth:`combined_floor`, kept for readability at call sites."""
        return self.combined_floor(roster_target)


@dataclass(slots=True)
class TeamExposure:
    """What one existing team puts on the table."""

    roster_id: int
    team_name: str
    protected: list[Asset] = field(default_factory=list)
    exposed: list[Asset] = field(default_factory=list)
    donated: list[Asset] = field(default_factory=list)
    """Picks/taxi handed over outright rather than drafted from."""
    shortfall: float = 0.0
    """How far the exposed set fell short of its target, if at all."""
    note: str = ""

    @property
    def exposed_value(self) -> float:
        return total_value(self.exposed)

    @property
    def donated_value(self) -> float:
        return total_value(self.donated)

    @property
    def protected_value(self) -> float:
        return total_value(self.protected)

    def as_row(self) -> dict[str, object]:
        return {
            "roster_id": self.roster_id,
            "team_name": self.team_name,
            "n_protected": len(self.protected),
            "n_exposed": len(self.exposed),
            "n_donated": len(self.donated),
            "protected_value": self.protected_value,
            "exposed_value": self.exposed_value,
            "donated_value": self.donated_value,
            "shortfall": self.shortfall,
            "note": self.note,
        }


@dataclass(slots=True)
class ExposurePlan:
    """The full league-wide picture for one scenario."""

    name: str
    by_team: dict[int, TeamExposure] = field(default_factory=dict)
    description: str = ""

    def pool(self) -> list[Asset]:
        """All exposed assets, best first."""
        assets = [a for e in self.by_team.values() for a in e.exposed]
        assets.sort(key=lambda a: (-a.value, a.name))
        return assets

    def donations(self) -> list[Asset]:
        return [a for e in self.by_team.values() for a in e.donated]

    @property
    def pool_value(self) -> float:
        return total_value(self.pool())

    @property
    def donated_value(self) -> float:
        return total_value(self.donations())


class ExposureStrategy(Protocol):
    """Decides what a single team exposes."""

    name: str

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure: ...


def _exposure(team: TeamValuation, **kwargs: object) -> TeamExposure:
    return TeamExposure(roster_id=team.roster_id, team_name=team.team_name, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Strategy 1: protect a starting lineup (or X players), expose the rest.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ProtectStrategy:
    """Each team protects its starters, or its top ``protect_count`` players.

    Everything else on the normalized roster is exposed. Taxi players are
    exposed only if ``expose_taxi`` is set.
    """

    protect_count: int | None = None
    protect_starters: bool = True
    expose_taxi: bool = False
    name: str = "protect"

    def __post_init__(self) -> None:
        if self.protect_count is not None:
            self.name = f"protect-{self.protect_count}"
        elif self.protect_starters:
            self.name = "protect-starters"

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure:
        roster = sorted(team.normalized_players, key=lambda a: (-a.value, a.name))
        if self.protect_count is not None:
            protected = roster[: self.protect_count]
        elif self.protect_starters:
            starter_ids = {a.asset_id for a in team.starters}
            protected = [a for a in roster if a.asset_id in starter_ids]
        else:
            protected = []

        protected_ids = {a.asset_id for a in protected}
        exposed = [a for a in roster if a.asset_id not in protected_ids]
        if self.expose_taxi:
            exposed.extend(team.taxi)
        exposed = [a for a in exposed if not a.is_replacement]
        exposed.sort(key=lambda a: (-a.value, a.name))

        note = (
            f"protected top {self.protect_count}"
            if self.protect_count is not None
            else "protected starting lineup"
        )
        return _exposure(team, protected=protected, exposed=exposed, note=note)


# ---------------------------------------------------------------------------
# Strategy 2: each team nominates a fixed number of players.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class NominateCountStrategy:
    """Each team nominates a set number of players, with no value floor.

    Managers act in self-interest by default (``policy="cheapest"``), which
    shows what the pool looks like when nobody volunteers anything good. Use
    ``policy="random"`` or supply ``explicit`` nominations to model other
    behaviour.

    Set ``count_for`` to a :class:`RosterTarget` to size the ask so the pool
    exactly fills the expansion rosters instead of fixing ``count`` by hand.
    """

    count: int = 3
    count_for: RosterTarget | None = None
    policy: str = "cheapest"
    include_taxi: bool = False
    explicit: dict[int, Sequence[str]] | None = None
    """Optional ``{roster_id: [asset_id, ...]}`` override."""
    seed: int = 0
    name: str = "nominate-count"

    def __post_init__(self) -> None:
        self.name = (
            "nominate-equal" if self.count_for is not None else f"nominate-{self.count}"
        )

    def _count(self, ctx: ScenarioContext) -> int:
        if self.count_for is not None:
            return ctx.nominations_per_team(self.count_for)
        return self.count

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure:
        pool = list(team.normalized_players)
        if self.include_taxi:
            pool.extend(team.taxi)
        pool = [a for a in pool if not a.is_replacement]

        count = self._count(ctx)
        if self.explicit and team.roster_id in self.explicit:
            wanted = set(self.explicit[team.roster_id])
            exposed = [a for a in pool if a.asset_id in wanted]
        elif self.policy == "random":
            import random

            rng = random.Random(self.seed + team.roster_id)
            exposed = rng.sample(pool, min(count, len(pool)))
        elif self.policy == "best":
            exposed = list(select_count(pool, count, cheapest=False))
        else:
            exposed = list(select_count(pool, count, cheapest=True))

        exposed.sort(key=lambda a: (-a.value, a.name))
        exposed_ids = {a.asset_id for a in exposed}
        protected = [a for a in pool if a.asset_id not in exposed_ids]
        return _exposure(
            team,
            protected=protected,
            exposed=exposed,
            note=f"nominated {len(exposed)} ({self.policy})",
        )


# ---------------------------------------------------------------------------
# Strategy 3: nominate a set that clears a value baseline.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class NominateValueStrategy:
    """Each team nominates the cheapest set of players clearing a value target.

    Two shapes of the same idea:

    - **Open-ended** (the default): nominate however many players it takes to
      clear the value target. The target defaults to the combined starter +
      bench baseline, scaled by ``target_mode`` (see
      :meth:`ScenarioContext.scaled`).
    - **Equal count**: set ``count_for`` to a :class:`RosterTarget` and every
      team nominates the *same* number of players, sized so the pool exactly
      fills the expansion rosters — 6 teams x 3 players for two teams needing a
      9-slot lineup. The value target then becomes a floor those players must
      clear, pro-rated to the roster size being filled. ``count`` sets the
      number explicitly instead of deriving it.
    """

    target: float | None = None
    target_mode: str = "share"
    include_taxi: bool = True
    include_picks: bool = False
    max_count: int | None = None
    count: int | None = None
    """Nominate exactly this many players."""
    count_for: RosterTarget | None = None
    """Derive the count from what the expansion rosters need."""
    resolution: float = 25.0
    name: str = "nominate-value"

    def __post_init__(self) -> None:
        if self.count is not None:
            self.name = f"nominate-{self.count}-to-baseline"
        elif self.count_for is not None:
            self.name = "nominate-equal-to-baseline"

    def _count(self, ctx: ScenarioContext) -> int | None:
        if self.count is not None:
            return self.count
        if self.count_for is not None:
            return ctx.nominations_per_team(self.count_for)
        return None

    def _target(self, ctx: ScenarioContext) -> float:
        if self.target is not None:
            return self.target
        if self.count_for is not None and self.target_mode in ("share", "per_team"):
            # Scale to what is actually being filled: the whole starting lineup
            # plus however much of the bench the expansion teams draft. Without
            # this the floor stops binding as the count grows, and the rule
            # collapses onto "nominate anything".
            return ctx.combined_floor(self.count_for)
        return ctx.scaled(ctx.baselines.total_baseline, self.target_mode)

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure:
        pool = [a for a in team.normalized_players if not a.is_replacement]
        if self.include_taxi:
            pool.extend(team.taxi)
        if self.include_picks:
            pool.extend(team.picks)

        target = self._target(ctx)
        count = self._count(ctx)
        if count is not None:
            selection = select_exact_count(
                pool, count, target=target, resolution=self.resolution
            )
            note = (
                f"{count} players, floor {target:,.0f}, exposed {selection.value:,.0f}"
            )
        else:
            selection = select_to_target(
                pool, target, resolution=self.resolution, max_count=self.max_count
            )
            note = f"target {target:,.0f}, exposed {selection.value:,.0f}"

        exposed = list(selection.assets)
        exposed_ids = {a.asset_id for a in exposed}
        protected = [a for a in pool if a.asset_id not in exposed_ids]
        return _exposure(
            team,
            protected=protected,
            exposed=exposed,
            shortfall=selection.shortfall,
            note=note,
        )


# ---------------------------------------------------------------------------
# Strategy 4: two nominated sets, one per baseline.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TwoPoolNominateStrategy:
    """Each team nominates a starter-caliber set and a bench set.

    The starter set is drawn from the team's own starting lineup and must clear
    the starter baseline; the bench set is drawn from the remaining players and
    must clear the bench baseline.

    With ``count_for`` set, both sets get a fixed size derived from what the
    expansion rosters need: the starter set is sized by the new starting lineups
    (``new_teams x starters / existing teams``) and the bench set by the bench
    slots being filled. A starters-only target therefore asks for no bench set
    at all.
    """

    target_mode: str = "share"
    starter_target: float | None = None
    bench_target: float | None = None
    count_for: RosterTarget | None = None
    include_taxi_in_bench: bool = True
    resolution: float = 25.0
    name: str = "nominate-two-pool"

    def __post_init__(self) -> None:
        if self.count_for is not None:
            self.name = "nominate-two-pool-equal"

    def _targets(self, ctx: ScenarioContext) -> tuple[float, float]:
        scaled = self.count_for is not None and self.target_mode in (
            "share",
            "per_team",
        )
        starter_target = self.starter_target
        if starter_target is None:
            starter_target = (
                ctx.starter_floor()
                if scaled
                else ctx.scaled(ctx.baselines.starter_baseline, self.target_mode)
            )
        bench_target = self.bench_target
        if bench_target is None:
            # The bench floor tracks the bench slots being filled, so a
            # starters-only draft asks for no bench value at all.
            bench_target = (
                ctx.bench_floor(self.count_for)  # type: ignore[arg-type]
                if scaled
                else ctx.scaled(ctx.baselines.bench_baseline, self.target_mode)
            )
        return starter_target, bench_target

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure:
        starter_target, bench_target = self._targets(ctx)

        starter_pool = [a for a in team.starters if not a.is_replacement]
        bench_pool = [a for a in team.bench if not a.is_replacement]
        if self.include_taxi_in_bench:
            bench_pool = [*bench_pool, *team.taxi]

        if self.count_for is not None:
            n_starters = ctx.starter_nominations_per_team()
            n_bench = ctx.bench_nominations_per_team(self.count_for)
            starters = select_exact_count(
                starter_pool,
                n_starters,
                target=starter_target,
                resolution=self.resolution,
            )
            taken = {a.asset_id for a in starters.assets}
            bench = select_exact_count(
                [a for a in bench_pool if a.asset_id not in taken],
                n_bench,
                target=bench_target if n_bench else 0.0,
                resolution=self.resolution,
            )
            bench_floor = bench_target if n_bench else 0.0
            note = (
                f"{n_starters} starters {starters.value:,.0f}/{starter_target:,.0f}, "
                f"{n_bench} bench {bench.value:,.0f}/{bench_floor:,.0f}"
            )
            exposed = [*starters.assets, *bench.assets]
            shortfall = starters.shortfall + bench.shortfall
        else:
            result = select_two_pools(
                starter_pool,
                bench_pool,
                starter_target=starter_target,
                bench_target=bench_target,
                resolution=self.resolution,
            )
            exposed = list(result.assets)
            shortfall = result.shortfall
            note = (
                f"starters {result.starters.value:,.0f}/{starter_target:,.0f}, "
                f"bench {result.bench.value:,.0f}/{bench_target:,.0f}"
            )

        exposed_ids = {a.asset_id for a in exposed}
        everything = [*starter_pool, *bench_pool]
        protected = [a for a in everything if a.asset_id not in exposed_ids]
        return _exposure(
            team,
            protected=protected,
            exposed=exposed,
            shortfall=shortfall,
            note=note,
        )


# ---------------------------------------------------------------------------
# Strategy 5 (decorator): make up the discount with picks / taxi players.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PickDonationTopUp:
    """Wraps another strategy and charges the discount back in picks or taxi.

    The baselines are set *below* the league minimum by a discount factor; this
    makes each team hand over picks (and optionally taxi players) worth that
    discount, so the expansion teams are made whole. Donated assets go straight
    to the expansion teams rather than into the draft pool.
    """

    inner: ExposureStrategy
    donate_picks: bool = True
    donate_taxi: bool = True
    target_mode: str = "share"
    amount: float | None = None
    """Override the amount owed; defaults to the baselines' discount amount."""
    resolution: float = 25.0
    name: str = "pick-donation"

    def __post_init__(self) -> None:
        self.name = f"{self.inner.name}+donation"

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure:
        exposure = self.inner.build(team, ctx)

        owed = (
            self.amount
            if self.amount is not None
            else ctx.scaled(ctx.baselines.total_discount_amount, self.target_mode)
        )
        # A team that already over-delivered on its exposure owes less.
        owed = max(0.0, owed - max(0.0, -exposure.shortfall))
        if owed <= 0:
            return exposure

        exposed_ids = {a.asset_id for a in exposure.exposed}
        donation_pool: list[Asset] = []
        if self.donate_picks:
            donation_pool.extend(a for a in team.picks if a.asset_id not in exposed_ids)
        if self.donate_taxi:
            donation_pool.extend(
                a.with_group(AssetGroup.TAXI)
                for a in team.taxi
                if a.asset_id not in exposed_ids
            )

        selection = select_to_target(donation_pool, owed, resolution=self.resolution)
        exposure.donated = list(selection.assets)
        exposure.shortfall += selection.shortfall
        exposure.note = (
            f"{exposure.note}; donated {selection.value:,.0f} of {owed:,.0f} owed"
        )
        return exposure


# ---------------------------------------------------------------------------


def build_exposure_plan(
    strategy: ExposureStrategy,
    valuations: Sequence[TeamValuation],
    ctx: ScenarioContext,
    *,
    description: str = "",
) -> ExposurePlan:
    """Run ``strategy`` over every existing team."""
    plan = ExposurePlan(name=strategy.name, description=description)
    for team in valuations:
        plan.by_team[team.roster_id] = strategy.build(team, ctx)
    return plan


@dataclass(frozen=True, slots=True)
class ExposureScenario:
    """One way of exposing players, ready to run at any roster target.

    Exposure rules and roster targets are independent choices — how players are
    put on the table, and how many the new teams take — so they are modelled as
    a grid. ``strategy`` is a factory because several rules size themselves from
    the roster target being filled.
    """

    name: str
    strategy: Callable[[RosterTarget], ExposureStrategy]
    max_losses_per_team: int | str | None = None
    """An int, ``None`` for no cap, or ``"equal-share"`` to cap each team at
    its even share of the pool."""
    description: str = ""

    def build(self, roster_target: RosterTarget) -> ExposureStrategy:
        return self.strategy(roster_target)

    def cap(self, roster_target: RosterTarget, ctx: ScenarioContext) -> int | None:
        if self.max_losses_per_team == "equal-share":
            return ctx.nominations_per_team(roster_target)
        if isinstance(self.max_losses_per_team, int):
            return self.max_losses_per_team
        return None


def STANDARD_EXPOSURES(*, protect_count: int | None = None) -> list[ExposureScenario]:
    """The five exposure rules, ready to run against any roster target.

    1. Protect a starting lineup (or ``protect_count`` players), no value floor,
       no cap on what one team can lose.
    2. The same, capped at each team's even share of the pool.
    3. Every team nominates an equal number of players, no value floor.
    4. Every team nominates an equal number of players reaching the combined
       starter + bench baseline divided by the number of current teams.
    5. Every team nominates two sets — a starter set reaching the starter
       baseline over the current teams, and a bench set sized by the expansion
       bench slots reaching the bench baseline over the current teams.

    Every rule draws from the same pool — the normalized roster, starters plus
    bench, with taxi players excluded — so the grid compares like with like.
    Taxi players are cheap, so letting only some rules reach them would make
    those rules look artificially painless.
    """

    def protect(_: RosterTarget) -> ExposureStrategy:
        return ProtectStrategy(
            protect_count=protect_count,
            protect_starters=protect_count is None,
            expose_taxi=False,
        )

    label = f"top {protect_count}" if protect_count else "starting lineup"
    return [
        ExposureScenario(
            name="1. protect, no cap",
            strategy=protect,
            max_losses_per_team=None,
            description=f"Protect a {label}; anything else can be taken.",
        ),
        ExposureScenario(
            name="2. protect, capped",
            strategy=protect,
            max_losses_per_team="equal-share",
            description=f"Protect a {label}, capped at an even share of losses.",
        ),
        ExposureScenario(
            name="3. nominate, no floor",
            strategy=lambda t: NominateCountStrategy(count_for=t, include_taxi=False),
            description="Equal number of players, manager's choice, no value floor.",
        ),
        ExposureScenario(
            name="4. nominate to combined baseline",
            strategy=lambda t: NominateValueStrategy(
                count_for=t, target_mode="per_team", target=None, include_taxi=False
            ),
            description="Equal count reaching (starter + bench baseline) / teams.",
        ),
        ExposureScenario(
            name="5. nominate two pools",
            strategy=lambda t: TwoPoolNominateStrategy(
                count_for=t, target_mode="per_team", include_taxi_in_bench=False
            ),
            description="Separate starter and bench sets, each to a baseline / teams.",
        ),
    ]


def STANDARD_SCENARIOS(settings: LeagueSettings) -> dict[str, ExposureStrategy]:
    """The scenario set described in the project brief, ready to compare."""
    protect_starters = ProtectStrategy(protect_starters=True)
    nominate_value = NominateValueStrategy()
    return {
        "protect-starters": protect_starters,
        "protect-top-10": ProtectStrategy(protect_count=10),
        "nominate-3": NominateCountStrategy(count=3),
        "nominate-to-baseline": nominate_value,
        "nominate-two-pool": TwoPoolNominateStrategy(),
        "nominate-to-baseline+donation": PickDonationTopUp(inner=nominate_value),
        "protect-starters+donation": PickDonationTopUp(inner=protect_starters),
    }
