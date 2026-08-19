"""Expansion scenarios: which players each existing team makes available.

Every scenario produces an :class:`ExposurePlan` — the pool the expansion draft
then runs against. Strategies are interchangeable, so the same draft simulator
and reporting work across all of them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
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
    "DEFAULT_NOMINATION_CEILING",
    "DEFAULT_POSITION_PROTECTIONS",
    "STANDARD_EXPOSURES",
    "STANDARD_SCENARIOS",
    "ExposurePlan",
    "ExposureScenario",
    "ExposureStrategy",
    "NominateCountStrategy",
    "NominatePerPositionStrategy",
    "NominateValueStrategy",
    "PickDonationTopUp",
    "PositionalProtectStrategy",
    "ProtectStrategy",
    "ScenarioContext",
    "TeamExposure",
    "TwoPoolNominateStrategy",
    "build_exposure_plan",
]


#: Players worth more than this are off the table in every nomination rule.
#: Nobody is exposing a franchise cornerstone to an expansion draft, and a rule
#: that assumes they might produces pools no manager would ever agree to. The
#: ceiling makes that explicit rather than relying on the value floors to be
#: small enough that it never comes up.
DEFAULT_NOMINATION_CEILING: float = 5000.0

#: Quota of the most valuable players at each position a team protects
#: up front, both for :class:`PositionalProtectStrategy` on its own and as the
#: initial-protection rule inside the phased protect-and-draft mechanic (see
#: :func:`~ff_expansion.phased.simulate_phased_draft`). Positions absent from
#: the mapping are not protected at all. A ``MappingProxyType`` rather than a
#: plain ``dict`` so it can be shared as a mutable-looking default — on the
#: function *and* the dataclass field below — without either one risking a
#: shared mutation.
DEFAULT_POSITION_PROTECTIONS: Mapping[str, int] = MappingProxyType(
    {"QB": 2, "RB": 2, "WR": 2, "TE": 1}
)


def _under_ceiling(
    pool: Sequence[Asset], ceiling: float | None, *, min_count: int = 0
) -> list[Asset]:
    """``pool`` without the untouchables, keeping at least ``min_count`` assets.

    A team whose cheap players run out still has to nominate its quota, so when
    the ceiling would leave fewer than ``min_count`` candidates the cheapest of
    the excluded players are added back. That keeps the count contract intact;
    it does mean the ceiling is a strong preference rather than an absolute for
    a roster with no depth.
    """
    if ceiling is None:
        return list(pool)
    eligible = [a for a in pool if a.value <= ceiling]
    if len(eligible) >= min_count:
        return eligible
    excluded = sorted(
        (a for a in pool if a.value > ceiling), key=lambda a: (a.value, a.name)
    )
    return [*eligible, *excluded[: min_count - len(eligible)]]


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

    def positional_floor(self) -> float:
        """One weakest-team starter at every position, added up.

        Unscaled: this is already a per-team ask, priced as what a starting QB,
        RB, WR and TE are worth on the league's thinnest roster at each, rather
        than as a share of somebody's whole lineup.
        """
        return self.baselines.positional_baseline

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
    development: list[Asset] = field(default_factory=list)
    """The subset of ``exposed`` nominated to the development slot.

    Still part of ``exposed`` — it counts toward the value floor like any other
    nomination — but drafted separately, after the expansion teams have filled
    their starting lineups, and valued outside starter/bench.
    """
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
    def development_value(self) -> float:
        return total_value(self.development)

    @property
    def lineup_exposed(self) -> list[Asset]:
        """Exposed assets the lineup draft may take — everything but the extras."""
        extras = {a.asset_id for a in self.development}
        return [a for a in self.exposed if a.asset_id not in extras]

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
            "n_development": len(self.development),
            "protected_value": self.protected_value,
            "exposed_value": self.exposed_value,
            "donated_value": self.donated_value,
            "development_value": self.development_value,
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
        """Assets the lineup draft picks from, best first.

        Development nominations are excluded — they are drafted in their own
        round afterwards, so letting the lineup draft take them would spend a
        starting slot on a future pick.
        """
        assets = [a for e in self.by_team.values() for a in e.lineup_exposed]
        assets.sort(key=lambda a: (-a.value, a.name))
        return assets

    def development_pool(self) -> list[Asset]:
        """The development nominations, best first."""
        assets = [a for e in self.by_team.values() for a in e.development]
        assets.sort(key=lambda a: (-a.value, a.name))
        return assets

    def all_exposed(self) -> list[Asset]:
        """Everything nominated, lineup pool and development slot alike."""
        assets = [a for e in self.by_team.values() for a in e.exposed]
        assets.sort(key=lambda a: (-a.value, a.name))
        return assets

    def donations(self) -> list[Asset]:
        return [a for e in self.by_team.values() for a in e.donated]

    @property
    def pool_value(self) -> float:
        return total_value(self.pool())

    @property
    def development_value(self) -> float:
        return total_value(self.development_pool())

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
# Strategy 1b: protect the top N players at each position.
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PositionalProtectStrategy:
    """Each team protects its most valuable players at each position.

    Where :class:`ProtectStrategy` protects a flat number of players (a
    lineup's worth, or a fixed count) with no regard for position,
    ``position_protections`` protects a quota per position instead — the shape
    a manager actually reasons in ("my two best backs", "my starting tight
    end"), and the shape the phased protect-and-draft mechanic needs so a
    single deep position cannot crowd every protected slot. Positions absent
    from the mapping are not protected at all; a team with fewer than the
    quota at a position just protects what it has — it cannot protect what it
    does not own.

    Everything else on the normalized roster is exposed. Taxi players are
    exposed only if ``expose_taxi`` is set, matching :class:`ProtectStrategy`.

    Used both as a standalone :class:`ExposureStrategy` — the notebook's
    up-front exposure view — and internally by
    :func:`~ff_expansion.phased.simulate_phased_draft`, which calls
    :meth:`build` directly so the two never define "initial protection"
    two different ways.
    """

    position_protections: Mapping[str, int] = DEFAULT_POSITION_PROTECTIONS
    expose_taxi: bool = False
    name: str = "protect-positional"

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure:
        roster = sorted(team.normalized_players, key=lambda a: (-a.value, a.name))
        protected: list[Asset] = []
        for position, quota in self.position_protections.items():
            at_position = [a for a in roster if a.position == position]
            protected.extend(at_position[:quota])

        protected_ids = {a.asset_id for a in protected}
        exposed = [a for a in roster if a.asset_id not in protected_ids]
        if self.expose_taxi:
            exposed.extend(team.taxi)
        exposed = [a for a in exposed if not a.is_replacement]
        exposed.sort(key=lambda a: (-a.value, a.name))

        quotas = ", ".join(f"{n} {p}" for p, n in self.position_protections.items())
        return _exposure(
            team, protected=protected, exposed=exposed, note=f"protected {quotas}"
        )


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
    require_positions: Sequence[str] = ("QB",)
    """Positions a team must expose at least one of, if it has any.

    Superflex leagues start two quarterbacks, so a pool that happens to come
    up short of QBs can leave an expansion team unable to fill its lineup at
    all. Applies to the ``cheapest``/``best`` policies, which go through the
    solver; ``explicit`` and ``random`` nominations are manager-driven or
    illustrative and are left alone.
    """
    value_ceiling: float | None = DEFAULT_NOMINATION_CEILING
    """Players worth more than this are not nominated. ``None`` lifts the cap."""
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
        # Explicit nominations are the manager's own call, so the ceiling does
        # not second-guess them; every other policy picks from below it.
        candidates = _under_ceiling(pool, self.value_ceiling, min_count=count)
        if self.explicit and team.roster_id in self.explicit:
            wanted = set(self.explicit[team.roster_id])
            exposed = [a for a in pool if a.asset_id in wanted]
        elif self.policy == "random":
            import random

            rng = random.Random(self.seed + team.roster_id)
            exposed = rng.sample(candidates, min(count, len(candidates)))
        elif self.policy == "best":
            exposed = list(
                select_count(
                    candidates,
                    count,
                    cheapest=False,
                    require_positions=self.require_positions,
                )
            )
        else:
            exposed = list(
                select_count(
                    candidates,
                    count,
                    cheapest=True,
                    require_positions=self.require_positions,
                )
            )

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
    require_positions: Sequence[str] = ("QB",)
    """Positions a team must expose at least one of, if it has any.

    Superflex leagues start two quarterbacks, so a pool that happens to come
    up short of QBs can leave an expansion team unable to fill its lineup at
    all. Solved by enumerating candidates at the required position rather than
    always forcing the cheapest one, since a pricier QB can sometimes let the
    rest of the set clear the value floor for less overall.
    """
    value_ceiling: float | None = DEFAULT_NOMINATION_CEILING
    """Players worth more than this are not nominated. ``None`` lifts the cap.

    The ceiling is applied before the floor is solved, so a team short on
    mid-priced depth reaches the floor with more bodies rather than one star.
    If that makes the floor unreachable the shortfall is reported as usual —
    the ceiling wins, because a rule that hands over untouchables is not one
    the league would adopt.
    """
    development_slot: bool = False
    """Ask for one extra asset on top of ``count``, not tied to a position.

    It must be a taxi-eligible player or a pick from
    ``development_pick_seasons``, and it counts toward the same floor — so the
    players nominated alongside it can be cheaper for the same total.
    """
    development_pick_seasons: Sequence[int] | None = None
    """Pick seasons the development slot accepts. ``None`` means the season
    after the league's current one — next year's rookie draft."""
    development_min_value: float | None = None
    """Hard floor on the development asset. A team with nothing worth this much
    offers no development asset rather than a token one — the slot is there to
    move a real asset, and a cheap one satisfies the count while handing over
    nothing."""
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
        candidates = _under_ceiling(pool, self.value_ceiling, min_count=count or 0)

        development = (
            _development_candidates(
                team,
                ctx,
                self.development_pick_seasons,
                self.value_ceiling,
                self.development_min_value,
            )
            if self.development_slot
            else []
        )
        # The extra asset is fixed first and the rest solved against what is
        # left of the floor, once per candidate — it has no position, so it
        # cannot be folded into the solver's own constraints.
        best: tuple[tuple[int, float], list[Asset], Asset | None] | None = None
        for extra in development or [None]:
            extra_id = extra.asset_id if extra else None
            remaining = [a for a in candidates if a.asset_id != extra_id]
            reduced = max(0.0, target - (extra.value if extra else 0.0))
            if count is not None:
                selection = select_exact_count(
                    remaining,
                    count,
                    target=reduced,
                    resolution=self.resolution,
                    require_positions=self.require_positions,
                )
            else:
                selection = select_to_target(
                    remaining,
                    reduced,
                    resolution=self.resolution,
                    max_count=self.max_count,
                    require_positions=self.require_positions,
                )
            chosen = [*selection.assets, *([extra] if extra else [])]
            value = total_value(chosen)
            key = (0 if value >= target else 1, value)
            if best is None or key < best[0]:
                best = (key, chosen, extra)

        assert best is not None
        _, exposed, extra = best
        exposed.sort(key=lambda a: (-a.value, a.name))
        value = total_value(exposed)
        if count is not None:
            note = f"{len(exposed)} assets, floor {target:,.0f}, exposed {value:,.0f}"
        else:
            note = f"target {target:,.0f}, exposed {value:,.0f}"
        if extra:
            note += f" (+ {extra.name})"

        exposed_ids = {a.asset_id for a in exposed}
        protected = [a for a in pool if a.asset_id not in exposed_ids]
        return _exposure(
            team,
            protected=protected,
            exposed=exposed,
            development=[extra] if extra else [],
            shortfall=max(0.0, target - value),
            note=note,
        )


# ---------------------------------------------------------------------------
# Strategy 4: one nominated player at each position, clearing a value floor.
# ---------------------------------------------------------------------------


def _covering_candidates(
    pool: Sequence[Asset],
    positions: Sequence[str],
    ceiling: float | None,
) -> tuple[list[Asset], list[str]]:
    """Everything under ``ceiling``, plus the cheapest player at any position
    the ceiling would otherwise wipe out.

    Returns the candidates and the positions the team simply has nobody at.
    Without the add-back a team whose only tight end is expensive would quietly
    nominate no tight end, and the pool would be missing a position — the exact
    failure this rule exists to prevent. The quota therefore outranks the
    ceiling, but only by the one player it takes to satisfy it.
    """
    candidates = {a.asset_id: a for a in _under_ceiling(pool, ceiling)}
    missing: list[str] = []
    for position in positions:
        at_position = [a for a in pool if a.position == position]
        if not at_position:
            missing.append(position)
            continue
        for asset in _under_ceiling(at_position, ceiling, min_count=1):
            candidates.setdefault(asset.asset_id, asset)
    return list(candidates.values()), missing


def _development_candidates(
    team: TeamValuation,
    ctx: ScenarioContext,
    pick_seasons: Sequence[int] | None,
    ceiling: float | None,
    floor: float | None = None,
) -> list[Asset]:
    """Taxi-eligible players and qualifying picks, one kept per distinct value.

    Assets worth the same are interchangeable to the solver, so keeping one of
    each value stops a roster holding six identical future picks from
    multiplying the search for nothing. ``pick_seasons`` defaults to the season
    after the league's current one — next year's rookie draft.

    ``floor`` is a hard minimum on what the development slot may be filled
    with. Unlike ``ceiling`` — a preference that bends so a thin roster can
    still meet its nomination count — nothing is added back below the floor:
    the slot exists to hand over a real asset, and a team with nothing that
    good offers no development asset at all rather than a token one.
    """
    seasons = pick_seasons
    if seasons is None:
        seasons = (ctx.settings.season + 1,) if ctx.settings.season else ()
    wanted = set(seasons)

    candidates = [
        a
        for a in (*team.normalized_players, *team.taxi)
        if not a.is_replacement and ctx.settings.is_taxi_eligible(a)
    ]
    candidates += [a for a in team.picks if a.pick_id and a.pick_id.season in wanted]
    if floor is not None:
        candidates = [a for a in candidates if a.value >= floor]
    candidates = _under_ceiling(candidates, ceiling, min_count=1)

    by_value: dict[float, Asset] = {}
    for asset in sorted(candidates, key=lambda a: (a.value, a.name)):
        by_value.setdefault(asset.value, asset)
    return list(by_value.values())


@dataclass(slots=True)
class NominatePerPositionStrategy:
    """Each team nominates one player at every position, clearing a value floor.

    Two constraints at once, where the other nomination rules apply one:

    - **positional** — one QB, one RB, one WR and one TE, so the pool can always
      field a lineup and no manager can hide behind a roster that happens to be
      thin somewhere;
    - **value** — the four together must clear ``target`` (by default each
      team's share of the starter baseline, the same floor
      :class:`NominateValueStrategy` uses), so nobody satisfies the quota with
      four bench-warmers.

    Among the sets that satisfy both, the cheapest wins: managers still act in
    self-interest, they just have less room to do it in. A team with nobody at a
    position nominates one fewer player — it cannot give up what it does not
    have — and its floor is unchanged, so the remaining nominees carry it.

    With ``development_slot`` set the quota gains a fifth, position-free
    nomination: a taxi-eligible player or a future pick. It counts toward the
    same floor, which is the point of it — a fifth asset carrying part of the
    load means the four starters need to carry less, so the average nomination
    gets cheaper without the league collecting any less.

    The quota produces more players per team than the draft needs, which is
    also the point: pair it with a loss cap so each manager gives up only some
    of what they nominated, and nobody knows in advance which.
    """

    positions: Sequence[str] = ("QB", "RB", "WR", "TE")
    target: float | None = None
    """Explicit value floor for the whole set; overrides ``target_mode``."""
    target_mode: str = "positional"
    """Which floor the nominated set has to clear.

    - ``"positional"`` — :meth:`ScenarioContext.positional_floor`, the weakest
      team's average starter at each position added up. Priced to the shape of
      the ask: four players, one per position.
    - ``"starter-share"`` — :meth:`ScenarioContext.starter_floor`, the same
      floor :class:`NominateValueStrategy` uses: a share of the weakest team's
      whole starting lineup. Directly comparable with rule 4.
    """
    include_taxi: bool = True
    development_slot: bool = True
    """Ask for one extra asset that is not tied to a position.

    It must be a taxi-eligible player or a pick from
    :attr:`development_pick_seasons`, and its value counts toward the floor.
    """
    development_pick_seasons: Sequence[int] | None = None
    """Pick seasons the development slot accepts. ``None`` means the season
    after the league's current one — next year's rookie draft."""
    development_min_value: float | None = None
    """Hard floor on the development asset. A team with nothing worth this much
    offers no development asset rather than a token one — the slot is there to
    move a real asset, and a cheap one satisfies the count while handing over
    nothing."""
    resolution: float = 25.0
    value_ceiling: float | None = DEFAULT_NOMINATION_CEILING
    """Players worth more than this are not nominated. ``None`` lifts the cap.

    Overridden only where a position would otherwise go unrepresented — see
    :func:`_covering_candidates`.
    """
    name: str = "nominate-per-position"

    def _target(self, ctx: ScenarioContext) -> float:
        if self.target is not None:
            return self.target
        if self.target_mode == "positional":
            return ctx.positional_floor()
        if self.target_mode == "starter-share":
            return ctx.starter_floor()
        raise ValueError("target_mode must be 'positional' or 'starter-share'")

    def build(self, team: TeamValuation, ctx: ScenarioContext) -> TeamExposure:
        pool = [a for a in team.normalized_players if not a.is_replacement]
        if self.include_taxi:
            pool.extend(team.taxi)

        target = self._target(ctx)
        candidates, missing = _covering_candidates(
            pool, self.positions, self.value_ceiling
        )
        required = tuple(p for p in self.positions if p not in missing)

        development = (
            _development_candidates(
                team,
                ctx,
                self.development_pick_seasons,
                self.value_ceiling,
                self.development_min_value,
            )
            if self.development_slot
            else []
        )
        # The development asset is position-free, so it cannot be expressed as
        # another `require_positions` entry — a taxi-eligible running back would
        # satisfy the RB slot instead. Fix it first and solve the positional
        # four against what is left of the floor, once per candidate.
        # The slot is compulsory where the team has anything to fill it with;
        # only a team holding neither a taxi-eligible player nor a qualifying
        # pick nominates the four alone.
        options = development or [None]
        best: tuple[tuple[int, float], list[Asset], Asset | None] | None = None
        for extra in options:
            extra_id = extra.asset_id if extra else None
            selection = select_exact_count(
                [a for a in candidates if a.asset_id != extra_id],
                len(required),
                target=max(0.0, target - (extra.value if extra else 0.0)),
                resolution=self.resolution,
                require_positions=required,
            )
            chosen = [*selection.assets, *([extra] if extra else [])]
            value = total_value(chosen)
            # Clearing the floor comes first; among those that do, the cheapest.
            key = (0 if value >= target else 1, value)
            if best is None or key < best[0]:
                best = (key, chosen, extra)

        assert best is not None
        _, exposed, extra = best
        exposed.sort(key=lambda a: (-a.value, a.name))
        exposed_ids = {a.asset_id for a in exposed}
        protected = [a for a in pool if a.asset_id not in exposed_ids]

        value = total_value(exposed)
        note = (
            f"{len(exposed)} assets, one per {'/'.join(required)}"
            + (f" + {extra.name}" if extra else "")
            + f", floor {target:,.0f}, exposed {value:,.0f}"
        )
        if missing:
            note += f" (no {', '.join(missing)} on the roster)"
        return _exposure(
            team,
            protected=protected,
            exposed=exposed,
            development=[extra] if extra else [],
            shortfall=max(0.0, target - value),
            note=note,
        )


# ---------------------------------------------------------------------------
# Strategy 5: two nominated sets, one per baseline.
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
    require_positions: Sequence[str] = ("QB",)
    """Positions a team must expose at least one of, if it has any.

    Superflex leagues start two quarterbacks, so a pool that happens to come
    up short of QBs can leave an expansion team unable to fill its lineup at
    all. Asked of the starter set first, since a required position like QB is
    almost always a starter; falls back to the bench set only if the starter
    pool has none, and is never asked of both.
    """
    value_ceiling: float | None = DEFAULT_NOMINATION_CEILING
    """Players worth more than this are not nominated. ``None`` lifts the cap.

    Applied to both pools. It bites hardest here: the starter set is drawn from
    a team's own starting lineup, which is where the expensive players are.
    """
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

        all_starters = [a for a in team.starters if not a.is_replacement]
        all_bench = [a for a in team.bench if not a.is_replacement]
        if self.include_taxi_in_bench:
            all_bench = [*all_bench, *team.taxi]

        if self.count_for is not None:
            n_starters = ctx.starter_nominations_per_team()
            n_bench = ctx.bench_nominations_per_team(self.count_for)
            starter_pool = _under_ceiling(
                all_starters, self.value_ceiling, min_count=n_starters
            )
            bench_pool = _under_ceiling(
                all_bench, self.value_ceiling, min_count=n_bench
            )
            # Ask each required position of the starter set first, falling
            # back to the bench set only when the starters don't have it, so
            # nothing is asked of both.
            starter_positions = tuple(
                p
                for p in self.require_positions
                if any(a.position == p for a in starter_pool)
            )
            bench_positions = tuple(
                p for p in self.require_positions if p not in starter_positions
            )
            starters = select_exact_count(
                starter_pool,
                n_starters,
                target=starter_target,
                resolution=self.resolution,
                require_positions=starter_positions,
            )
            taken = {a.asset_id for a in starters.assets}
            bench = select_exact_count(
                [a for a in bench_pool if a.asset_id not in taken],
                n_bench,
                target=bench_target if n_bench else 0.0,
                resolution=self.resolution,
                require_positions=bench_positions,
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
                _under_ceiling(all_starters, self.value_ceiling),
                _under_ceiling(all_bench, self.value_ceiling),
                starter_target=starter_target,
                bench_target=bench_target,
                resolution=self.resolution,
                require_positions=self.require_positions,
            )
            exposed = list(result.assets)
            shortfall = result.shortfall
            note = (
                f"starters {result.starters.value:,.0f}/{starter_target:,.0f}, "
                f"bench {result.bench.value:,.0f}/{bench_target:,.0f}"
            )

        exposed_ids = {a.asset_id for a in exposed}
        # Protected is measured against the whole roster, not just what was
        # eligible: a player kept back by the ceiling is still kept back.
        everything = [*all_starters, *all_bench]
        protected = [a for a in everything if a.asset_id not in exposed_ids]
        return _exposure(
            team,
            protected=protected,
            exposed=exposed,
            shortfall=shortfall,
            note=note,
        )


# ---------------------------------------------------------------------------
# Strategy 6 (decorator): make up the discount with picks / taxi players.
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


def STANDARD_EXPOSURES(
    *,
    protect_count: int | None = None,
    value_ceiling: float | None = DEFAULT_NOMINATION_CEILING,
    development_min_value: float | None = None,
) -> list[ExposureScenario]:
    """The five exposure rules, run against a starters-only roster target.

    1. Protect a starting lineup (or ``protect_count`` players), no value floor,
       no cap on what one team can lose.
    2. The same, capped at each team's even share of the pool.
    3. Every team nominates an equal number of players, no value floor.
    4. Every team nominates an equal number of players, plus one taxi-eligible
       player or future pick, together reaching the starter baseline divided by
       the number of current teams.
    5. Every team nominates one player at each position, plus one taxi-eligible
       player or future pick, together clearing the positional baseline and
       capped at an even share of losses. The quota is five but the cap is
       three, so every manager keeps some of their own nominees and none of
       them knows which.

    The expansion draft fills starting lineups only; the new teams build their
    benches out of the free-agent pool afterwards, which they can do about as
    well as the weakest existing bench. So every rule here is a question about
    starters, and the value floor in rule 4 is the *starter* baseline — at a
    starters-only target the bench share of
    :meth:`ScenarioContext.combined_floor` is zero, which is why one rule now
    covers what were previously separate combined-baseline and two-pool rules.

    The nomination rules draw from the normalized roster *and* the taxi squad:
    a manager keeping a cheap prospect stashed there can nominate them, which
    is how the rule would work in practice. The protect rules do not — they
    expose whatever falls outside the protected list, and taxi players sit
    outside the active roster entirely. That asymmetry is worth remembering
    when comparing them: taxi players are cheap, so the nomination rules have
    somewhere cheaper to go than the protect rules do.

    Rules 3, 4 and 5 all nominate through the solvers in
    :mod:`ff_expansion.nomination` and cap nominations at ``value_ceiling``.

    ``development_min_value`` is a hard floor on the development asset, which
    only rules 4 and 5 ask for — rule 3 is a bare count with no development
    slot, so the floor does not reach it. A team holding nothing that good
    offers no development asset rather than a token one.
    Rules 3 and 4 carry two extra constraints:

    - each team must expose at least one QB if it has one. This is a
      Superflex-league fix: with two starting QB slots, a pool that happens to
      come up short of quarterbacks can leave an expansion team unable to fill
      its lineup at all;
    - no player worth more than ``value_ceiling`` is nominated at all
      (:data:`DEFAULT_NOMINATION_CEILING`), because nobody exposes a franchise
      cornerstone and a rule that assumes otherwise models a league nobody
      would join. Pass ``value_ceiling=None`` to lift it.

    The two can collide: a team whose only quarterbacks are above the ceiling
    exposes none, and the QB requirement is dropped for that team rather than
    forcing a star out. The ceiling wins.

    Rule 5 resolves that collision the other way, and deliberately: its
    positional quota outranks the ceiling, so a team whose only tight end is an
    expensive one nominates that tight end anyway. A pool missing a position
    outright is exactly the failure the rule exists to prevent.

    The protect rules are not affected by any of it — they expose whatever is
    outside the protected list, expensive or not, which is the point of them.
    """

    def protect(_: RosterTarget) -> ExposureStrategy:
        return ProtectStrategy(
            protect_count=protect_count,
            protect_starters=protect_count is None,
            expose_taxi=False,
        )

    label = f"top {protect_count}" if protect_count else "starting lineup"
    ceiling_label = "any value" if value_ceiling is None else f"{value_ceiling:,.0f}"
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
            strategy=lambda t: NominateCountStrategy(
                count_for=t, include_taxi=True, value_ceiling=value_ceiling
            ),
            description=(
                "Equal number of players, manager's choice, no value floor; "
                f"a QB if the team has one, nothing over {ceiling_label}."
            ),
        ),
        ExposureScenario(
            name="4. nominate to starter baseline",
            strategy=lambda t: NominateValueStrategy(
                count_for=t,
                target_mode="per_team",
                target=None,
                include_taxi=True,
                development_slot=True,
                value_ceiling=value_ceiling,
                development_min_value=development_min_value,
            ),
            description=(
                "Equal count plus a taxi-eligible player or future pick, "
                "reaching the starter baseline / teams; a QB if the team has "
                f"one, nothing over {ceiling_label}."
            ),
        ),
        ExposureScenario(
            name="5. nominate one per position",
            strategy=lambda _: NominatePerPositionStrategy(
                include_taxi=True,
                value_ceiling=value_ceiling,
                development_min_value=development_min_value,
            ),
            max_losses_per_team="equal-share",
            description=(
                "One QB, RB, WR and TE plus a taxi-eligible player or future "
                "pick, together reaching the positional baseline, capped at an "
                f"even share of losses; nothing over {ceiling_label} unless it "
                "is a team's only one."
            ),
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
