"""High-level orchestration: load a league, value it, run scenarios."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .baselines import Baselines, compute_baselines
from .config import DraftOrder, ExpansionConfig, RosterTarget, ValuationConfig
from .draft import DraftResult, simulate_expansion_draft
from .fantasycalc import FantasyCalcClient
from .freeagency import FreeAgencyResult, run_free_agency
from .league import (
    parse_league_settings,
    parse_rosters,
    reconstruct_pick_ownership,
    te_premium_multiplier,
)
from .models import Asset, LeagueSettings, TeamRoster
from .scenarios import (
    ExposurePlan,
    ExposureScenario,
    ExposureStrategy,
    ScenarioContext,
    build_exposure_plan,
)
from .sleeper import SleeperClient
from .staged import StagedDraftResult, StagedFormat, simulate_staged_draft
from .teams import TeamValuation, value_team, value_teams
from .valuation import (
    PlayerInfo,
    ValueBook,
    attach_picks,
    build_pick_assets,
    build_value_book,
    free_agent_pool,
    value_rosters,
)

__all__ = [
    "ExpansionAnalysis",
    "LeagueSnapshot",
    "ScenarioOutcome",
    "load_league",
    "run_equal_count_scenarios",
    "run_scenario_grid",
    "run_staged_formats",
    "sweep_roster_targets",
]


@dataclass(slots=True)
class LeagueSnapshot:
    """A league loaded, valued and ready to analyze."""

    settings: LeagueSettings
    rosters: list[TeamRoster]
    valuations: list[TeamValuation]
    book: ValueBook
    free_agents: list[Asset]
    valuation_config: ValuationConfig

    @property
    def n_teams(self) -> int:
        return len(self.rosters)

    def team(self, roster_id: int) -> TeamValuation:
        for v in self.valuations:
            if v.roster_id == roster_id:
                return v
        raise KeyError(roster_id)


def load_league(
    config: ExpansionConfig,
    *,
    te_premium_per_half_point: float = 0.08,
    pick_seasons_ahead: int = 3,
    replacement_value: float = 0.0,
    fetch_player_names: bool = False,
    pick_tiers: Mapping[int, str] | None = None,
    rookies_in_free_agency: bool = False,
    sleeper: SleeperClient | None = None,
    fantasycalc: FantasyCalcClient | None = None,
) -> LeagueSnapshot:
    """Pull the league from Sleeper, value it with fantasycalc, and normalize.

    Values are requested at the *expanded* league size
    (``current teams + config.new_teams``) so both player values and the pick
    ladder reflect the league the expansion will create.

    ``fetch_player_names`` downloads Sleeper's ~5 MB player dictionary purely to
    name rostered players fantasycalc doesn't rank; those players sit at
    replacement value either way, so it is off by default.

    ``rookies_in_free_agency`` is off by default: before the rookie draft, the
    incoming class is unrostered but is allocated by rookie picks, not by
    waivers. Counting them as free agents makes replacing a lost player look far
    easier than it is — especially in a shallow league, where the class can be
    most of the top of the pool.
    """
    cache_dir = Path(config.cache_dir) if config.cache_dir else None
    sleeper = sleeper or SleeperClient(cache_dir=cache_dir)
    fantasycalc = fantasycalc or FantasyCalcClient(cache_dir=cache_dir)

    league_raw = sleeper.league(config.league_id)
    settings = parse_league_settings(league_raw)
    rosters = parse_rosters(
        sleeper.rosters(config.league_id), sleeper.users(config.league_id)
    )

    valuation_config = ValuationConfig(
        num_teams=len(rosters) + config.new_teams,
        num_qbs=settings.qb_slots,
        ppr=1.0,  # always full PPR, per project convention
        is_dynasty=True,
        te_premium_multiplier=te_premium_multiplier(
            settings.te_premium, per_half_point=te_premium_per_half_point
        ),
        pick_seasons_ahead=pick_seasons_ahead,
        replacement_value=replacement_value,
    )

    entries = fantasycalc.values(
        num_qbs=valuation_config.num_qbs,
        num_teams=valuation_config.fantasycalc_num_teams,
        ppr=valuation_config.ppr,
        is_dynasty=valuation_config.is_dynasty,
    )

    player_info: dict[str, PlayerInfo] = {}
    if fetch_player_names:
        rostered = {a.asset_id for r in rosters for a in r.assets}
        for pid, row in sleeper.players().items():
            if pid in rostered:
                player_info[pid] = PlayerInfo(
                    name=row.get("full_name") or row.get("last_name") or pid,
                    position=row.get("position"),
                    nfl_team=row.get("team"),
                    age=row.get("age"),
                )

    book = build_value_book(entries, valuation_config, player_info=player_info)
    rosters = value_rosters(rosters, book)

    # Future rookie picks aren't on Sleeper roster objects; rebuild them.
    first_season = min(book.pick_seasons, default=settings.season)
    seasons = [first_season + i for i in range(pick_seasons_ahead)]
    ownership = reconstruct_pick_ownership(
        roster_ids=[r.roster_id for r in rosters],
        seasons=seasons,
        rounds=settings.draft_rounds,
        traded_picks=sleeper.traded_picks(config.league_id),
    )
    picks = build_pick_assets(ownership, book, pick_tiers=pick_tiers)
    rosters = attach_picks(rosters, picks)

    valuations = value_teams(rosters, settings, replacement_value=replacement_value)
    free_agents = free_agent_pool(
        book,
        rosters,
        exclude_rookie_class=None if rookies_in_free_agency else settings.season,
    )

    return LeagueSnapshot(
        settings=settings,
        rosters=rosters,
        valuations=valuations,
        book=book,
        free_agents=free_agents,
        valuation_config=valuation_config,
    )


@dataclass(slots=True)
class ScenarioOutcome:
    """One scenario, simulated end to end."""

    name: str
    plan: ExposurePlan
    draft: DraftResult
    free_agency: FreeAgencyResult
    before: list[TeamValuation]
    after_existing: list[TeamValuation]
    after_expansion: list[TeamValuation]
    settings: LeagueSettings
    staged: StagedDraftResult | None = None
    """Set when the draft ran in stages; ``None`` for a single-pass draft."""

    @property
    def after(self) -> list[TeamValuation]:
        return [*self.after_existing, *self.after_expansion]

    def losses(self) -> dict[int, list[Asset]]:
        return self.draft.losses_by_team()

    def value_lost(self) -> dict[int, float]:
        """Raw value each existing team gave up (before free-agent replacement)."""
        return {
            rid: float(sum(a.value for a in assets))
            for rid, assets in self.losses().items()
        }


@dataclass(slots=True)
class ExpansionAnalysis:
    """Front door: hold a snapshot and run scenarios against it."""

    snapshot: LeagueSnapshot
    config: ExpansionConfig
    baselines: Baselines = field(init=False)

    def __post_init__(self) -> None:
        self.baselines = compute_baselines(
            self.snapshot.valuations,
            starter_discount=self.config.starter_discount,
            bench_discount=self.config.bench_discount,
        )

    @classmethod
    def load(cls, config: ExpansionConfig, **kwargs: object) -> ExpansionAnalysis:
        return cls(snapshot=load_league(config, **kwargs), config=config)  # type: ignore[arg-type]

    @property
    def settings(self) -> LeagueSettings:
        return self.snapshot.settings

    @property
    def context(self) -> ScenarioContext:
        return ScenarioContext(
            settings=self.settings,
            baselines=self.baselines,
            config=self.config,
            n_existing_teams=self.snapshot.n_teams,
        )

    def recompute_baselines(self, **kwargs: object) -> Baselines:
        """Recompute baselines with different discounts/quantiles."""
        self.baselines = compute_baselines(self.snapshot.valuations, **kwargs)  # type: ignore[arg-type]
        return self.baselines

    def run(
        self,
        strategy: ExposureStrategy,
        *,
        roster_target: RosterTarget | None = None,
        draft_order: DraftOrder | None = None,
        max_losses_per_team: int | None = ...,  # type: ignore[assignment]
        run_free_agents: bool = True,
        name: str | None = None,
    ) -> ScenarioOutcome:
        """Build the exposure plan, run the draft, then free agency."""
        if max_losses_per_team is ...:
            max_losses_per_team = self.config.max_losses_per_team

        plan = build_exposure_plan(strategy, self.snapshot.valuations, self.context)
        draft = simulate_expansion_draft(
            plan,
            self.snapshot.rosters,
            self.settings,
            new_teams=self.config.new_teams,
            roster_target=roster_target or self.config.roster_target,
            draft_order=draft_order or self.config.draft_order,
            max_losses_per_team=max_losses_per_team,
        )

        return self._finish(
            name=name or strategy.name,
            plan=plan,
            draft=draft,
            draft_order=draft_order,
            run_free_agents=run_free_agents,
        )

    def run_staged(
        self,
        strategy: ExposureStrategy,
        draft_format: StagedFormat,
        *,
        draft_order: DraftOrder | None = None,
        run_free_agents: bool = True,
        name: str | None = None,
    ) -> ScenarioOutcome:
        """Build the exposure plan, run a staged draft against it, then free agency.

        ``strategy`` decides the opening protection — what is on the table before
        anyone picks — and ``draft_format`` decides what happens after: how many
        players go in each draft round, how many any one team can lose in it, and
        how much more each team protects in between. The roster target comes from
        the format (:attr:`~ff_expansion.staged.StagedFormat.picks_per_team`)
        rather than from the config, since in a staged draft the rounds *are* the
        target.
        """
        plan = build_exposure_plan(strategy, self.snapshot.valuations, self.context)
        staged = simulate_staged_draft(
            plan,
            self.snapshot.rosters,
            self.settings,
            new_teams=self.config.new_teams,
            draft_format=draft_format,
            draft_order=draft_order or self.config.draft_order,
        )
        return self._finish(
            name=name or draft_format.name,
            plan=plan,
            draft=staged.draft,
            draft_order=draft_order,
            run_free_agents=run_free_agents,
            staged=staged,
        )

    def _finish(
        self,
        *,
        name: str,
        plan: ExposurePlan,
        draft: DraftResult,
        draft_order: DraftOrder | None,
        run_free_agents: bool,
        staged: StagedDraftResult | None = None,
    ) -> ScenarioOutcome:
        """Run free agency over a finished draft and value everybody afterwards."""
        if run_free_agents:
            fa = run_free_agency(
                draft,
                self.snapshot.free_agents,
                self.settings,
                draft_order=draft_order or self.config.draft_order,
            )
            existing_rosters = fa.existing_rosters
            expansion_rosters = fa.expansion_rosters
        else:
            fa = FreeAgencyResult(
                expansion_rosters=draft.expansion_rosters,
                existing_rosters=draft.remaining_rosters,
                remaining_pool=list(self.snapshot.free_agents),
            )
            existing_rosters = draft.remaining_rosters
            expansion_rosters = draft.expansion_rosters

        return ScenarioOutcome(
            name=name,
            plan=plan,
            draft=draft,
            free_agency=fa,
            before=self.snapshot.valuations,
            after_existing=value_teams(existing_rosters, self.settings),
            after_expansion=value_teams(expansion_rosters, self.settings),
            settings=self.settings,
            staged=staged,
        )

    def run_all(
        self, strategies: Mapping[str, ExposureStrategy], **kwargs: object
    ) -> dict[str, ScenarioOutcome]:
        return {
            name: self.run(strategy, name=name, **kwargs)  # type: ignore[arg-type]
            for name, strategy in strategies.items()
        }

    def value_team(self, roster: TeamRoster) -> TeamValuation:
        return value_team(roster, self.settings)


def run_scenario_grid(
    analysis: ExpansionAnalysis,
    exposures: Sequence[ExposureScenario],
    targets: Mapping[str, RosterTarget],
    **kwargs: object,
) -> dict[tuple[str, str], ScenarioOutcome]:
    """Run every exposure rule against every roster target.

    The two are independent choices — how players are put on the table, and how
    many the new teams take — so the useful output is the grid, not a list.
    Keys are ``(exposure name, roster target name)``.
    """
    out: dict[tuple[str, str], ScenarioOutcome] = {}
    for exposure in exposures:
        for target_name, target in targets.items():
            out[exposure.name, target_name] = analysis.run(
                exposure.build(target),
                roster_target=target,
                max_losses_per_team=exposure.cap(target, analysis.context),
                name=f"{exposure.name} / {target_name}",
                **kwargs,  # type: ignore[arg-type]
            )
    return out


def run_staged_formats(
    analysis: ExpansionAnalysis,
    strategy: ExposureStrategy,
    formats: Sequence[StagedFormat] | Mapping[str, StagedFormat],
    **kwargs: object,
) -> dict[str, ScenarioOutcome]:
    """Run one opening protection rule against several staged formats.

    The opening protection is held fixed on purpose: the question these formats
    ask is what the *later* rounds do — how many players go at a time, and how
    much protecting in between is worth — which only reads cleanly if everyone
    starts from the same board.
    """
    items = (
        formats.items()
        if isinstance(formats, Mapping)
        else [(f.name, f) for f in formats]
    )
    return {
        label: analysis.run_staged(strategy, draft_format, name=label, **kwargs)  # type: ignore[arg-type]
        for label, draft_format in items
    }


def run_equal_count_scenarios(
    analysis: ExpansionAnalysis,
    targets: Mapping[str, RosterTarget],
    **kwargs: object,
) -> dict[str, ScenarioOutcome]:
    """Run the equal-nomination rule at several expansion roster targets.

    For each target, every existing team nominates the *same* number of
    players, sized so the pool exactly fills the new rosters — with 6 teams,
    2 expansion teams and a 9-slot lineup, that is 3 players each. The value
    floor those players must clear is the baseline pro-rated to the same
    roster size.
    """
    from .scenarios import NominateValueStrategy

    out: dict[str, ScenarioOutcome] = {}
    for label, target in targets.items():
        out[label] = analysis.run(
            NominateValueStrategy(count_for=target),
            roster_target=target,
            name=label,
            **kwargs,  # type: ignore[arg-type]
        )
    return out


def sweep_roster_targets(
    analysis: ExpansionAnalysis,
    strategy: ExposureStrategy,
    targets: Sequence[RosterTarget],
    **kwargs: object,
) -> dict[str, ScenarioOutcome]:
    """Run one strategy at several expansion roster targets."""
    out: dict[str, ScenarioOutcome] = {}
    for target in targets:
        size = target.resolve(
            starter_count=analysis.settings.starter_count,
            active_roster_size=analysis.settings.normalized_roster_size,
        )
        label = f"{strategy.name} @ {size}"
        out[label] = analysis.run(strategy, roster_target=target, name=label, **kwargs)  # type: ignore[arg-type]
    return out
