"""Dynasty fantasy football league-expansion analysis.

Typical use::

    from ff_expansion import ExpansionAnalysis, ExpansionConfig, RosterTarget
    from ff_expansion.scenarios import STANDARD_SCENARIOS

    config = ExpansionConfig.from_env(new_teams=2)   # FF_LEAGUE_ID
    analysis = ExpansionAnalysis.load(config)
    outcomes = analysis.run_all(STANDARD_SCENARIOS(analysis.settings))

See ``notebooks/expansion_analysis.ipynb`` for a worked example.
"""

from .baselines import Baselines, compute_baselines
from .config import (
    DEFAULT_DISCOUNT_PCT,
    DiscountFactor,
    DraftOrder,
    ExpansionConfig,
    RosterTarget,
    ValuationConfig,
)
from .draft import DraftResult, DraftSelection, simulate_expansion_draft
from .fantasycalc import FantasyCalcClient, ValueEntry
from .freeagency import FreeAgencyResult, build_free_agent_rosters, run_free_agency
from .league import parse_league_settings, parse_rosters, reconstruct_pick_ownership
from .models import (
    Asset,
    AssetGroup,
    AssetKind,
    DraftPickId,
    LeagueSettings,
    TeamRoster,
)
from .nomination import (
    Selection,
    select_exact_count,
    select_to_target,
    select_two_pools,
)
from .pipeline import (
    ExpansionAnalysis,
    LeagueSnapshot,
    ScenarioOutcome,
    load_league,
    run_equal_count_scenarios,
    run_scenario_grid,
    run_staged_formats,
    sweep_roster_targets,
)
from .scenarios import (
    DEFAULT_POSITION_PROTECTION,
    STANDARD_EXPOSURES,
    STANDARD_SCENARIOS,
    ExposurePlan,
    ExposureScenario,
    ExposureStrategy,
    NominateCountStrategy,
    NominatePerPositionStrategy,
    NominateValueStrategy,
    PickDonationTopUp,
    ProtectPositionsStrategy,
    ProtectStrategy,
    ScenarioContext,
    TeamExposure,
    TwoPoolNominateStrategy,
    build_exposure_plan,
)
from .sleeper import SleeperClient
from .staged import (
    DraftRound,
    ProtectionEvent,
    ProtectRound,
    StagedDraftResult,
    StagedFormat,
    simulate_staged_draft,
)
from .store import LeagueStore, StoreError
from .teams import Lineup, TeamValuation, optimal_lineup, value_team, value_teams
from .valuation import ValueBook, build_value_book, free_agent_pool, normalize_roster

__all__ = [
    "DEFAULT_DISCOUNT_PCT",
    "DEFAULT_POSITION_PROTECTION",
    "STANDARD_EXPOSURES",
    "STANDARD_SCENARIOS",
    "Asset",
    "AssetGroup",
    "AssetKind",
    "Baselines",
    "DiscountFactor",
    "DraftOrder",
    "DraftPickId",
    "DraftResult",
    "DraftRound",
    "DraftSelection",
    "ExpansionAnalysis",
    "ExpansionConfig",
    "ExposurePlan",
    "ExposureScenario",
    "ExposureStrategy",
    "FantasyCalcClient",
    "FreeAgencyResult",
    "LeagueSettings",
    "LeagueSnapshot",
    "LeagueStore",
    "Lineup",
    "NominateCountStrategy",
    "NominatePerPositionStrategy",
    "NominateValueStrategy",
    "PickDonationTopUp",
    "ProtectPositionsStrategy",
    "ProtectRound",
    "ProtectStrategy",
    "ProtectionEvent",
    "RosterTarget",
    "ScenarioContext",
    "ScenarioOutcome",
    "Selection",
    "SleeperClient",
    "StagedDraftResult",
    "StagedFormat",
    "StoreError",
    "TeamExposure",
    "TeamRoster",
    "TeamValuation",
    "TwoPoolNominateStrategy",
    "ValuationConfig",
    "ValueBook",
    "ValueEntry",
    "build_exposure_plan",
    "build_free_agent_rosters",
    "build_value_book",
    "compute_baselines",
    "free_agent_pool",
    "load_league",
    "normalize_roster",
    "optimal_lineup",
    "parse_league_settings",
    "parse_rosters",
    "reconstruct_pick_ownership",
    "run_equal_count_scenarios",
    "run_free_agency",
    "run_scenario_grid",
    "run_staged_formats",
    "select_exact_count",
    "select_to_target",
    "select_two_pools",
    "simulate_expansion_draft",
    "simulate_staged_draft",
    "sweep_roster_targets",
    "value_team",
    "value_teams",
]

__version__ = "0.1.0"
