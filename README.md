# ff-expansion

Works out how to expand a Sleeper dynasty fantasy football league: what each
existing team would have to give up, what the new teams end up with, and which
set of expansion rules gets there with the least damage.

Rosters and league settings come from the [Sleeper API](https://docs.sleeper.com/);
player and draft-pick values come from [fantasycalc.com](https://fantasycalc.com),
requested at the **expanded** league size and always at full PPR.

## Quick start

```bash
uv sync
export FF_LEAGUE_ID=<your sleeper league id>
uv run jupyter lab
```

Run `notebooks/00_load_league.ipynb` first — it fetches the league, saves the raw
payloads under `data/league/`, and plots the current rosters. The five scenario
notebooks each analyze one exposure rule across every roster target, reading
that saved snapshot and never touching the network:

| Notebook | Exposure rule |
|---|---|
| `00_load_league.ipynb` | fetch, save, and plot the league as it stands |
| `01_protect_no_cap.ipynb` | protect a starting lineup, no cap on losses |
| `02_protect_capped.ipynb` | the same, capped at an even share of losses |
| `03_nominate_no_floor.ipynb` | nominate an equal number, no value floor |
| `04_nominate_combined_baseline.ipynb` | equal number clearing a combined floor |
| `05_nominate_two_pools.ipynb` | separate starter and bench sets, each to its floor |

```python
from ff_expansion import (
    DiscountFactor,
    ExpansionAnalysis,
    ExpansionConfig,
    RosterTarget,
)
from ff_expansion.scenarios import STANDARD_SCENARIOS
from ff_expansion.reporting import compare_scenarios

config = ExpansionConfig(
    league_id="1234567890",
    new_teams=2,
    roster_target=RosterTarget.full(),
    starter_discount=DiscountFactor(pct=0.10),
    bench_discount=DiscountFactor(pct=0.15),
    max_losses_per_team=2,  # None for no cap
    cache_dir=".cache",
)

analysis = ExpansionAnalysis.load(config)
print(analysis.settings.describe())
print(analysis.baselines.describe())

outcomes = analysis.run_all(STANDARD_SCENARIOS(analysis.settings))
print(compare_scenarios(outcomes))
```

The league id and expansion size are always parameters — nothing league-specific
is baked into `src/`. `ExpansionConfig.from_env()` reads `FF_LEAGUE_ID`,
`FF_NEW_TEAMS` and `FF_CACHE_DIR`. Baselines sit `DEFAULT_DISCOUNT_PCT` (15%)
below the weakest current team unless you pass your own `DiscountFactor`.

### Sharing one fetch across notebooks

```python
from ff_expansion import LeagueStore

store = LeagueStore("data/league")
store.save(config)  # online: writes the raw JSON payloads
analysis = store.analysis(config)  # offline: rebuilds from those files
```

Raw payloads rather than a pickled snapshot, so the files stay inspectable and
survive changes to this package. The metadata records the league shape the
fantasycalc values were fetched for, and reloading with a different league id or
`new_teams` raises rather than silently returning wrong numbers.

## What it does

**League ingestion.** `load_league` reads the league, rosters, users and traded
picks. It detects Superflex (a `SUPER_FLEX` slot or 2+ `QB` slots) and TE
premium (`bonus_rec_te`) from the league config, and counts starting, bench,
taxi and IR slots.

**Valuation.** fantasycalc is queried with `numQbs` from the Superflex check,
`numTeams` at the post-expansion size, and `ppr=1`. Requesting the target size
matters twice over: it shifts player values, and it makes fantasycalc enumerate
the right number of picks per round. fantasycalc has no TE-premium parameter,
so that adjustment is applied locally (`+8%` per half point by default —
`te_premium_per_half_point` overrides it).

Sleeper roster objects don't carry future picks, so ownership is rebuilt from
league settings plus `/traded_picks`. Each pick is valued from the most
specific quote available: exact slot (`2026 Pick 1.05`) → Early/Mid/Late tier →
plain round (`2027 1st`), extrapolating past the deepest round fantasycalc
quotes.

**Normalization.** Every team is trimmed or padded to the same number of
players — `starters + bench` — so a team stashing bodies on IR isn't compared
against one that isn't. Taxi players and picks sit outside the normalized
roster and are tracked separately. All downstream math uses the normalized
roster.

**Lineups.** `optimal_lineup` fills the league's slots most-restrictive first,
which is optimal because Sleeper's eligibility sets are nested
(`QB` ⊂ `SUPER_FLEX`, `RB` ⊂ `FLEX` ⊂ `SUPER_FLEX`). That split gives each team
a starter value and a bench value.

**Baselines.** The starter baseline is the weakest current team's starting
lineup value less a discount; the bench baseline is the same for benches. The
discount is what makes the ask survivable — and it's exactly what gets charged
back as picks/taxi in the donation scenarios. `compute_baselines(...,
starter_quantile=0.25)` uses a quantile instead of the raw minimum when one
team is an outlier.

## The scenario grid

Two decisions are independent, so the analysis is a grid: **how players are
exposed** x **how many players the new teams draft**.

```python
from ff_expansion import STANDARD_EXPOSURES, RosterTarget, run_scenario_grid
from ff_expansion.reporting import grid_frame, grid_matrix

grid = run_scenario_grid(
    analysis,
    STANDARD_EXPOSURES(),
    {
        "starters": RosterTarget.starters(),
        "15 slots": RosterTarget.of(15),
        "full": RosterTarget.full(),
    },
)

grid_frame(grid)  # long form, one row per cell
grid_matrix(grid, "max_value_lost")  # pivoted to exposure x target
```

### Exposure rules

`STANDARD_EXPOSURES()` returns the five as `ExposureScenario` objects — a name,
a strategy factory, and a loss cap:

| | Rule | Value floor | Cap |
|---|---|---|---|
| 1 | Protect a starting lineup (or top N); the rest is takeable | none | none |
| 2 | The same, capped at an even share of losses | none | equal share |
| 3 | Each team nominates an equal number of players | none | none |
| 4 | Equal number reaching a combined floor | `(starter + bench baseline) / teams` | none |
| 5 | Two sets — starters and bench — each to its own floor | `starter baseline / teams`, `bench baseline / teams` | none |

Rules 3–5 size the ask so the pool exactly fills the new rosters:
`new_teams x roster_size / existing_teams`, rounded up. Rule 5 splits that into a
starter set (sized by the new starting lineups) and a bench set (sized by the
bench slots being filled), so a starters-only draft asks for no bench set at all.

All five draw from the same pool — the normalized roster, taxi excluded — so the
grid compares like with like. Taxi players are cheap, and letting only some rules
reach them would make those rules look artificially painless.

`ExposureScenario` is not a closed set; build your own from any strategy:

```python
from ff_expansion import ExposureScenario
from ff_expansion.scenarios import ProtectStrategy

ExposureScenario(
    name="protect 12, max 2 losses",
    strategy=lambda target: ProtectStrategy(protect_count=12),
    max_losses_per_team=2,  # or "equal-share", or None
)
```

## Exposure strategies

The building blocks behind those rules:

| Strategy | Rule |
|---|---|
| `ProtectStrategy(protect_starters=True)` | Protect the starting lineup, expose the rest |
| `ProtectStrategy(protect_count=10)` | Protect the top N players |
| `NominateCountStrategy(count_for=target)` | Equal number of players, no value floor |
| `NominateValueStrategy()` | Cheapest set clearing a value floor, any size |
| `NominateValueStrategy(count_for=target)` | Equal number of players clearing a value floor |
| `TwoPoolNominateStrategy(count_for=target)` | Separate starter and bench sets, each to its own floor |
| `PickDonationTopUp(inner=...)` | Wraps any of the above and charges the discount back in picks/taxi |

### Value floors

The floors scale with what the expansion teams actually draft. The starting
lineup is always filled whole, so the starter floor is constant; the bench floor
tracks the share of the bench being filled, and is zero for a starters-only
draft:

```
starter_floor  = starter_baseline                        x new_teams / existing_teams
bench_floor(t) = bench_baseline x bench_fill_fraction(t)  x new_teams / existing_teams
combined_floor = starter_floor + bench_floor
```

The `new_teams` factor matters: one baseline divided across the league cannot
equip several new rosters, so a floor built that way ends up *smaller* than the
cheapest set it is meant to constrain, and the rule quietly degrades into
"nominate anything". `ScenarioContext.expansion_budget(target)` is the same
number before it is split across the current teams.

`target_mode` decides how hard an open-ended ask is:

| mode | per-team floor |
|---|---|
| `"full"` | the whole baseline |
| `"per_team"` | `baseline / existing_teams` |
| `"share"` | `baseline x new_teams / existing_teams` — the default |

Two solvers sit underneath. `select_to_target` is an open-ended subset-sum that
floors asset values and ceilings the target, so a set it calls feasible always
clears the bar. `select_exact_count` fixes the cardinality instead, scoring every
candidate on its real value — it is cross-checked against exhaustive enumeration
in the tests.

`ScenarioContext` exposes the derived numbers directly:
`nominations_per_team(target)`, `starter_nominations_per_team()`,
`bench_nominations_per_team(target)`, `baseline_for(target)`, `per_team(value)`.

## Draft and free agency

`simulate_expansion_draft` runs snake or linear order, takes the best available
asset nudged toward unfilled starting slots, and refuses picks that would strand
a lineup slot it still had the players for. `max_losses_per_team` caps how many
players any one team loses — once a team hits the cap its remaining exposed
players come off the board. Donated picks/taxi bypass the draft and go straight
to the new teams, spread by value.

`RosterTarget` controls how full the new rosters get: `.starters()`, `.full()`,
`.of(n)`, or `.between(0.5)` for something in between.

Afterwards, `run_free_agency` lets the expansion teams pick from the free-agent
pool first, then the existing teams replace what they lost — in the order their
players came off the board.

The free-agent pool is every valued player nobody rosters, **minus the incoming
rookie class**. Before a rookie draft those players are unrostered but are
allocated by rookie picks, not waivers; counting them makes expansion look
painless, especially in a shallow league where the class can be most of the top
of the pool. Pass `rookies_in_free_agency=True` to `load_league` to include them.

## Output

`ff_expansion.reporting` returns pandas frames: `team_value_frame`,
`roster_frame`, `baseline_frame`, `exposure_frame`, `exposed_players_frame`,
`draft_frame`, `free_agency_frame`, `losses_frame`, `before_after_frame`,
`compare_scenarios`, and `grid_frame` / `grid_matrix` for the scenario grid.

`grid_frame` adds fairness measures on top of the per-scenario summary:
`loss_range` (the gap between the hardest- and least-hit team) and
`min_value_lost` — a zero there means some team gave up nothing at all.

`ff_expansion.plotting` renders the matching charts — `plot_team_values`,
`plot_starter_bench_baselines`, `plot_value_lost`, `plot_before_after`,
`plot_expansion_vs_existing`, `plot_losses` (players and value side by side),
`plot_scenario_comparison`, `plot_scenario_grid`, and `expansion_dashboard` for
the whole set. Pass `theme=DARK` for dark-surface
colors.

## Layout

```
src/ff_expansion/
  sleeper.py      Sleeper API client (cached)
  fantasycalc.py  fantasycalc values client (cached)
  league.py       settings parsing, Superflex/TE-premium detection, pick ownership
  models.py       Asset / TeamRoster / LeagueSettings, slot eligibility
  valuation.py    value book, TE premium, pick valuation, roster normalization
  teams.py        lineup optimizer, per-team value breakdown
  baselines.py    starter & bench baselines with discounts
  nomination.py   subset-sum solver behind value-based nominations
  scenarios.py    exposure strategies
  draft.py        expansion draft simulation
  freeagency.py   post-draft free agency
  pipeline.py     load_league, ExpansionAnalysis, ScenarioOutcome, the grid runner
  store.py        save a league locally so several notebooks share one fetch
  reporting.py    pandas views
  plotting.py     matplotlib charts
notebooks/        00 loads and saves; 01-05 one exposure rule each
data/league/      saved payloads (gitignored; regenerate with notebook 00)
tests/            offline; no network calls
```

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Caveats

- fantasycalc snaps `numTeams` to one of 8/10/12/14/16, so a 13-team target is
  priced as 12.
- fantasycalc has no TE-premium parameter, so the premium is applied locally as
  a multiplier. The default (+8% per half point) is a convention, not a fitted
  number — pass `te_premium_per_half_point=0.0` to turn it off entirely.
- fantasycalc ranks ~475 assets. Rostered players outside that list are valued
  at replacement level (0 by default); they get trimmed by normalization anyway.
  `fetch_player_names=True` downloads Sleeper's player dictionary (~5 MB, cached)
  so those players at least show real names.
- Future picks default to the plain round value. Pass `pick_tiers` (from
  `tiers_from_standings`) or `pick_slots` for sharper numbers once the draft
  order is known.
