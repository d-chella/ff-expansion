"""Configuration objects.

Nothing league-specific is hardcoded here; a league id and an expansion size are
always supplied by the caller (notebook parameters cell, env vars, or a config
file).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .fantasycalc import snap_team_count

__all__ = [
    "DEFAULT_DISCOUNT_PCT",
    "DiscountFactor",
    "DraftOrder",
    "ExpansionConfig",
    "RosterTarget",
    "ValuationConfig",
]

#: How far below the weakest current team the baselines sit by default.
#: A bare ``DiscountFactor()`` remains the no-discount identity; this is what an
#: :class:`ExpansionConfig` applies when no discount is given.
DEFAULT_DISCOUNT_PCT = 0.2


def default_discount() -> DiscountFactor:
    """The default baseline discount, :data:`DEFAULT_DISCOUNT_PCT`."""
    return DiscountFactor(pct=DEFAULT_DISCOUNT_PCT)


@dataclass(frozen=True, slots=True)
class DiscountFactor:
    """How far below the league minimum a baseline sits.

    Either a fraction of the minimum (``pct=0.10`` → 10% below) or a flat
    ``absolute`` amount, or both (the fraction is applied first).
    """

    pct: float = 0.0
    absolute: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.pct < 1.0:
            raise ValueError("DiscountFactor.pct must be in [0, 1)")
        if self.absolute < 0:
            raise ValueError("DiscountFactor.absolute must be >= 0")

    def apply(self, value: float) -> float:
        """The discounted baseline derived from ``value``."""
        return max(0.0, value * (1.0 - self.pct) - self.absolute)

    def amount(self, value: float) -> float:
        """How much value the discount removes from ``value``.

        This is what a team owes back under the "make up the discount with
        picks / taxi players" scenario.
        """
        return max(0.0, value - self.apply(value))

    @property
    def is_zero(self) -> bool:
        return self.pct == 0.0 and self.absolute == 0.0


@dataclass(frozen=True, slots=True)
class ValuationConfig:
    """Controls how assets are valued.

    ``num_teams`` should be the *expanded* league size: fantasycalc values shift
    with league size, and requesting the target size also enumerates the right
    number of picks per round.
    """

    num_teams: int
    num_qbs: int = 1
    ppr: float = 1.0
    is_dynasty: bool = True
    te_premium_multiplier: float = 1.0
    """Multiplier applied to TE values; 1.0 disables the adjustment."""
    pick_seasons_ahead: int = 3
    """How many future rookie drafts to reconstruct and value."""
    replacement_value: float = 0.0
    """Value assigned to rostered players fantasycalc does not rank."""
    pick_discount_per_season: float = 0.0
    """Optional extra per-season decay applied on top of fantasycalc's own."""

    def __post_init__(self) -> None:
        if self.num_qbs not in (1, 2):
            raise ValueError("num_qbs must be 1 (1QB) or 2 (Superflex)")
        if self.pick_seasons_ahead < 0:
            raise ValueError("pick_seasons_ahead must be >= 0")

    @property
    def fantasycalc_num_teams(self) -> int:
        return snap_team_count(self.num_teams)


@dataclass(frozen=True, slots=True)
class RosterTarget:
    """How full the new expansion teams' rosters should end up.

    Exactly one of the modes applies:

    - ``mode="starters"`` — draft enough to fill the starting lineup.
    - ``mode="full"`` — draft a complete active roster (starters + bench).
    - ``mode="count"`` — draft exactly ``count`` players.
    - ``mode="fraction"`` — draft ``fraction`` of a full active roster,
      i.e. "something in between".
    """

    mode: str = "full"
    count: int | None = None
    fraction: float | None = None

    def __post_init__(self) -> None:
        valid = {"starters", "full", "count", "fraction"}
        if self.mode not in valid:
            raise ValueError(f"RosterTarget.mode must be one of {sorted(valid)}")
        if self.mode == "count" and not self.count:
            raise ValueError("RosterTarget(mode='count') requires count")
        if self.mode == "fraction" and self.fraction is None:
            raise ValueError("RosterTarget(mode='fraction') requires fraction")

    def resolve(self, *, starter_count: int, active_roster_size: int) -> int:
        """Number of players each expansion team should end the draft with."""
        match self.mode:
            case "starters":
                return starter_count
            case "full":
                return active_roster_size
            case "count":
                assert self.count is not None
                return self.count
            case _:
                assert self.fraction is not None
                span = active_roster_size - starter_count
                # int(x + 0.5) rather than round(): halves go up, not to even.
                return starter_count + int(self.fraction * span + 0.5)

    @classmethod
    def starters(cls) -> RosterTarget:
        return cls(mode="starters")

    @classmethod
    def full(cls) -> RosterTarget:
        return cls(mode="full")

    @classmethod
    def of(cls, count: int) -> RosterTarget:
        return cls(mode="count", count=count)

    @classmethod
    def between(cls, fraction: float) -> RosterTarget:
        return cls(mode="fraction", fraction=fraction)


@dataclass(frozen=True, slots=True)
class DraftOrder:
    """Expansion draft order.

    Three styles:

    - ``"snake"`` — serpentine, reversing every round.
    - ``"linear"`` — the same order every round.
    - ``"partial-snake"`` — one snake turn, then straight alternation. With two
      teams that reads: team 1 picks first, team 2 picks second and third, and
      from there they alternate. The single turn hands back most of the first
      pick's advantage; going straight afterwards keeps the rest of the draft
      predictable instead of flipping every round.

    ``partial-snake`` is the default: it is the fairest of the three over an odd
    number of picks, and the single-pass scenarios all use it. The staged draft
    uses ``snake`` instead, where the turn at the end of every round is what
    hands the opening pick back and forth — with two expansion teams that puts
    the other one first every ``2 x rounds`` picks.

    ``seed`` only matters when ``randomize_first_round`` is set.
    """

    style: str = "partial-snake"
    randomize_first_round: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.style not in {"snake", "linear", "partial-snake"}:
            raise ValueError(
                "DraftOrder.style must be 'snake', 'linear' or 'partial-snake'"
            )

    def sequence(
        self, num_expansion_teams: int, rounds: int, *, pool: int = 0
    ) -> list[int]:
        """Flat list of expansion-team indices, one per overall pick.

        ``pool`` rotates who opens: pool 0 starts with the first team, pool 1
        with the second, and so on. Every pool the new teams pick from — the
        lineup draft, the development round, free agency — is a separate pool,
        so no team opens all of them.
        """
        base = list(range(num_expansion_teams))
        if self.randomize_first_round:
            import random

            random.Random(self.seed).shuffle(base)
        if num_expansion_teams:
            offset = pool % num_expansion_teams
            base = base[offset:] + base[:offset]
        reverse = list(reversed(base))
        order: list[int] = []
        for rnd in range(rounds):
            if self.style == "snake":
                order.extend(reverse if rnd % 2 else base)
            elif self.style == "partial-snake":
                # Round 1 forward, then every later round reversed: the turn at
                # the end of round 1 gives the last team back-to-back picks,
                # after which the order simply repeats.
                order.extend(base if rnd == 0 else reverse)
            else:
                order.extend(base)
        return order


@dataclass(frozen=True, slots=True)
class ExpansionConfig:
    """Top-level knobs for an expansion analysis run."""

    league_id: str
    new_teams: int
    """How many teams are being added."""

    roster_target: RosterTarget = field(default_factory=RosterTarget.full)
    draft_order: DraftOrder = field(default_factory=DraftOrder)
    starter_discount: DiscountFactor = field(default_factory=default_discount)
    bench_discount: DiscountFactor = field(default_factory=default_discount)
    max_losses_per_team: int | None = None
    """Cap on players any one existing team can lose; ``None`` means no cap."""
    cache_dir: Path | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.new_teams < 1:
            raise ValueError("new_teams must be >= 1")

    @classmethod
    def from_env(cls, **overrides: object) -> ExpansionConfig:
        """Build from ``FF_LEAGUE_ID`` / ``FF_NEW_TEAMS`` environment variables."""
        league_id = overrides.pop("league_id", None) or os.environ.get("FF_LEAGUE_ID")
        if not league_id:
            raise ValueError(
                "No league id: pass league_id= or set the FF_LEAGUE_ID env var"
            )
        new_teams = overrides.pop("new_teams", None) or os.environ.get("FF_NEW_TEAMS")
        if not new_teams:
            raise ValueError(
                "No expansion size: pass new_teams= or set the FF_NEW_TEAMS env var"
            )
        cache = os.environ.get("FF_CACHE_DIR")
        if cache and "cache_dir" not in overrides:
            overrides["cache_dir"] = Path(cache)
        return cls(league_id=str(league_id), new_teams=int(new_teams), **overrides)  # type: ignore[arg-type]
