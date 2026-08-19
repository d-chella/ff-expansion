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
payloads under `data/league/`, and plots the current rosters. Every other
notebook reads that saved snapshot and never touches the network:

| Notebook | Exposure rule |
|---|---|
| `00_load_league.ipynb` | fetch, save, and plot the league as it stands |
| `01_protect_no_cap.ipynb` | protect a starting lineup, no cap on losses |
| `02_protect_capped.ipynb` | the same, capped at an even share of losses |
| `03_nominate_no_floor.ipynb` | nominate an equal number, no value floor |
| `04_nominate_starter_baseline.ipynb` | equal number clearing the starter baseline |
| `05_nominate_per_position.ipynb` | one per position clearing the starter baseline, capped |
| `06_free_agency.ipynb` | the base case: what free agency alone can build |
| `07_staged_protection.ipynb` | protect by position, then draft and protect in alternating rounds |

**The base case.** The expansion draft fills a **starting lineup only**; the new
teams build their benches out of the free-agent pool. Notebook 06 is the
evidence — free agency cannot come close to a real starting lineup, but it
produces a bench within a few percent of the weakest existing one. So the five
exposure rules all run at a starters-only roster target and ask the league only
for the part free agency cannot supply.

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
`FF_NEW_TEAMS` and `FF_CACHE_DIR`. Baselines sit `DEFAULT_DISCOUNT_PCT` (20%)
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

Two decisions are independent, so the machinery is a grid: **how players are
exposed** x **how many players the new teams draft**. The notebooks fix the
second axis at a starting lineup (see the base case above), but the grid runner
still crosses both, so any other roster target is one dict entry away.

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
| 4 | Equal number reaching the starter baseline | `starter baseline / teams` | none |
| 5 | One at each of QB/RB/WR/TE, plus a taxi-eligible player or future pick | positional baseline | equal share |

Rule 5 applies a positional quota *and* a value floor at once: one player at
each of QB/RB/WR/TE plus a **development asset** — a taxi-eligible player or a
pick in next year's rookie draft — the five together clearing the **positional
baseline**. The quota guarantees the pool can field a lineup — no manager can hide behind a
roster that happens to be thin somewhere — and the floor stops anyone satisfying
it with four bench-warmers. Among the sets meeting both, the cheapest wins. It
nominates four per team against a cap of three, so every manager keeps one of
their own nominees and none of them knows which.

The quota outranks the value ceiling — a team whose only tight end is expensive
nominates that tight end anyway — because a pool missing a position outright is
the failure the rule exists to prevent. Where the ceiling instead makes the
floor unreachable, the ceiling wins and the shortfall is reported.

The development asset counts toward the same floor, which is its purpose: a
fifth asset carrying part of the load means the four starters carry less, so the
average nomination gets cheaper while the league collects exactly as much. Set
`development_slot=False` to drop it, or `development_pick_seasons` to accept
picks from other years. Taxi eligibility comes from the league's own
`taxi_years` / `taxi_allow_vets` settings.

`target_mode="starter-share"` swaps the floor for rule 4's, which is what
notebook 05 runs the two of them side by side against.

**The positional baseline** (`Baselines.positional_baseline`) is the weakest
team's average starter at each position, added up. Each team averages its own
starters at a position and the lowest of those is that position's floor, so the
four can come from four different teams — no single team need be that thin
everywhere. Players count under their own position regardless of the slot they
fill: a QB starting in SUPER_FLEX averages into QB, a RB or WR in a FLEX into RB
or WR. Same reference point as the other two baselines — the league floor, not
its average — so all three describe the least the league can be asked for.

Rules 3 and 4 size the ask so the pool exactly fills the new rosters:
`new_teams x roster_size / existing_teams`, rounded up. Two further constraints
apply to them (rule 5 takes only the second, and the protect rules neither):

- each team must expose at least one QB if it has one — a Superflex fix,
  without which a pool can run dry at the position and leave an expansion team
  unable to fill its lineup;
- no player worth more than `DEFAULT_NOMINATION_CEILING` (5,000) is nominated,
  because nobody exposes a franchise cornerstone. Pass
  `STANDARD_EXPOSURES(value_ceiling=None)` to lift it. Where the two collide —
  a team whose only quarterbacks are above the ceiling — the ceiling wins and
  the QB requirement is dropped for that team.

At the starters-only target the bench share of the floor is zero, which is why
rule 4 covers what were previously separate combined-baseline and two-pool
rules. `TwoPoolNominateStrategy` is still there for anyone running a
bench-filling target by hand.

The nomination rules draw from the normalized roster **and the taxi squad** — a
manager stashing a cheap prospect there can nominate them. The protect rules do
not, since taxi players sit outside the active roster entirely. Worth
remembering when comparing the two families: taxi players are cheap, so the
nomination rules have somewhere cheaper to go.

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
| `ProtectPositionsStrategy()` | Protect 2 QB / 2 RB / 2 WR / 1 TE, expose the rest |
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

`simulate_expansion_draft` takes the best available asset nudged toward unfilled
starting slots, and refuses picks that would strand a lineup slot it still had
the players for. `DraftOrder(style=...)` picks the rotation:

| style | two-team order |
|---|---|
| `"snake"` | 1, 2, 2, 1, 1, 2, 2, 1, … |
| `"linear"` | 1, 2, 1, 2, 1, 2, … |
| `"partial-snake"` | 1, 2, 2, 1, 2, 1, 2, … |

`"partial-snake"` (the default in notebooks 01-06) turns once and then
alternates: team 1 picks first, team 2 picks second and third, and it stays
regular from there. `"snake"` turns at the end of every round, so with two teams
the other one opens every second round — notebook 07 uses it to hand the first
pick of each six-pick block to the opposite team.

The new teams pick from more than one pool, and `sequence(..., pool=n)` rotates
who opens each: the lineup draft (`LINEUP_POOL`), the development round
(`DEVELOPMENT_POOL`) and free agency (`FREE_AGENCY_POOL`). With two teams that
alternates 1, 2, 1 — so whoever opens the draft does not also open the extras. `max_losses_per_team` caps how many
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

### Staged drafts

`simulate_staged_draft` runs the other shape of expansion draft: the original
teams protect an opening set, the new teams draft a few players, the original
teams protect *again*, and so on. A `StagedFormat` is the whole rule, and reads
the way it is discussed:

```python
from ff_expansion import ProtectPositionsStrategy, StagedFormat

outcome = analysis.run_staged(
    ProtectPositionsStrategy(),  # 2 QB / 2 RB / 2 WR / 1 TE
    StagedFormat.parse("draft 3, protect 1, draft 6"),
)
```

Each `draft N` round gives every expansion team `N` picks. Losses are kept level
throughout: the moment a player is taken from an original team, that team is off
the board until every other team has lost as many, so losses are dealt in cycles
of one per roster. With six original teams that is a cycle every six picks — a
three-pick round is one cycle, a six-pick round is two — and the count runs
across the whole draft rather than resetting each round, so a protection round
in between does not hand anybody a fresh turn. `DraftRound(N, max_losses_per_team=k)`
can tighten it further, but at a round sized to whole cycles parity already
produces the even share.

Each `protect N` round lets every original team pull `N` more of its survivors
off the table, which is worth more than protecting the same players up front:
by then a manager knows who is actually being taken.

The draft is sized by the format — nine picks against a nine-slot lineup means
every pick has to be startable — so a pick is only allowed if it leaves *every*
new team able to fill *every* slot from what will still be reachable, after the
protection rounds still to come and after parity. Checking all the teams at once
matters: two teams both waiting on the last tight end will otherwise both find
it behind a roster that is out of turn.

The result is an ordinary `DraftResult` wrapped in a `StagedDraftResult`, so
every report and chart works unchanged and the protection log rides alongside
on `outcome.staged`. `run_staged_formats(analysis, strategy, formats)` runs
several formats against the same opening protection.

## Output

`ff_expansion.reporting` returns pandas frames: `team_value_frame`,
`roster_frame`, `baseline_frame`, `exposure_frame`, `exposed_players_frame`,
`draft_frame`, `free_agency_frame`, `losses_frame`, `before_after_frame`,
`compare_scenarios`, and `grid_frame` / `grid_matrix` for the scenario grid.

Staged drafts add three more: `drafted_lineup_frame` (the starting lineup each
new team built out of its own picks, slot by slot, with the pick each player
went at), `protection_frame` (who was pulled off the table in each protection
round) and `staged_comparison` (several formats side by side, including the
per-team starter and total gaps). `signings_by_team_frame` is the free-agency
counterpart of the first: one column per team, one row per round, for either
the expansion teams filling out rosters or the existing teams replacing losses.

`grid_frame` adds fairness measures on top of the per-scenario summary:
`loss_range` (the gap between the hardest- and least-hit team) and
`min_value_lost` — a zero there means some team gave up nothing at all.

`ff_expansion.plotting` renders the matching charts — `plot_team_values`,
`plot_starter_bench_baselines`, `plot_starter_bench_values`,
`plot_positional_starter_values`, `plot_value_with_extras`, `plot_value_lost`,
`plot_expansion_vs_existing`, `plot_losses` (players and value side by side),
`plot_scenario_comparison`, `plot_scenario_grid`, and `expansion_dashboard` for
the whole set. Pass `theme=DARK` for dark-surface colors, and
`anonymize=True` to relabel teams `Current N` / `Expansion N`.

All of them are vertical bar charts, ordered highest-first from the left —
except `plot_scenario_comparison`, whose facets share one categorical axis and
so keep the order the outcomes were given in, and `plot_losses`, whose two
panels share one order taken from value lost. `plot_losses(show_pct=False)`
labels the value bars with the value alone, which is worth doing when several
of the charts are read side by side.

`plot_positional_starter_values` groups by position with one bar per team
inside each group, and takes `phase="before"` / `phase="after"` to draw one
side of a comparison frame at a time.

`plot_value_with_extras` stacks assets held outside the active roster —
taxi players and picks — on top of the roster bar, **for the expansion teams
only**. An established taxi squad and years of draft capital would otherwise
swamp the handful of development assets the new teams pick up.

`save_figure(axes, path)` writes whatever a plotting function returned,
creating parent directories; the notebooks use it to file every chart under
`report/<notebook>/`.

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
  staged.py       staged draft: protection rounds interleaved with draft rounds
  freeagency.py   post-draft free agency
  pipeline.py     load_league, ExpansionAnalysis, ScenarioOutcome, the grid runner
  store.py        save a league locally so several notebooks share one fetch
  reporting.py    pandas views
  plotting.py     matplotlib charts
notebooks/        00 loads and saves; 01-05 one exposure rule each; 06 the base
                  case; 07 the staged protect-and-draft format
report/           figures for the write-up, one subfolder per notebook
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
