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

`"partial-snake"` (the notebooks' default) turns once and then alternates: team
1 picks first, team 2 picks second and third, and it stays regular from there.

The new teams pick from more than one pool, and `sequence(..., pool=n)` rotates
who opens each: the lineup draft (`LINEUP_POOL`), the development round
(`DEVELOPMENT_POOL`) and free agency (`FREE_AGENCY_POOL`). With two teams that
alternates 1, 2, 1 — so whoever opens the draft does not also open the extras. `max_losses_per_team` caps how many
players any one team loses — once a team hits the cap its remaining exposed
players come off the board. Donated picks/taxi bypass the draft and go straight
to the new teams, spread by value.

`simulate_phased_draft` (in `phased.py`) is the one rule where protection is
not settled before the draft starts. Each existing team protects its best
2 QB / 2 RB / 2 WR / 1 TE up front (`PositionalProtectStrategy`,
`DEFAULT_POSITION_PROTECTIONS`), then the draft alternates `DraftRound` and
`ProtectionRound` phases: a draft round takes `picks_per_team` players per new
team with at most `max_per_existing_team` from any one existing roster, and the
expansion team that picks first alternates round to round; a protection round
lets every existing team pull its most valuable remaining players off the
board. Draft-round picks must total `starter_count` — the rule is defined by
the new teams finishing startable, so a sequence that would not do that raises
rather than quietly producing a short roster. `ExpansionAnalysis.run_phased`
returns a normal `ScenarioOutcome` plus the `PhasedDraftResult` phase history,
so every existing frame and chart works on it unchanged. Notebook 07 compares
three sequences.

`development_min_value` is a hard floor on the development asset the
nomination rules ask for, threaded through `STANDARD_EXPOSURES`. Unlike
`value_ceiling` — a preference that bends so a thin roster can still meet its
nomination count — nothing below the floor is added back: a team holding
nothing that good offers no development asset at all rather than a token one
that satisfies the count while handing over nothing. Only rules 4 and 5 have a
development slot to floor; rule 3 is a bare count and the protect rules have
none.

`position_limits` (`draft_position_limits` on `ExpansionAnalysis.run` and
`run_scenario_grid`) caps how many players at a position one expansion team
drafts. Best-available otherwise stacks a flex-eligible position: this league
starts a TE plus two flexes, and a flex is TE-eligible, so the board will
happily hand a new team three starting tight ends — which no manager actually
does. `{"TE": 1}` leaves the flexes to backs and receivers. The cap is a
preference, not a rule of the draft: if honouring it would leave nothing to
pick it yields, so a cap can never stall the draft or short a roster. Notebook
05 sets it; the others leave it empty. Free agency keeps its own separate caps
(`DEFAULT_POSITION_LIMITS`), which apply to the finished roster rather than to
one pick.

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

`expansion_gap(outcome)` measures every expansion team against the weakest
post-draft existing team on three benchmarks (starters, bench, total — see
`ExpansionGap` for why they aren't just added together) and floors each gap at
zero. `expansion_gap_frame` exposes the same `by_team` table on its own,
including `starter_pct_of_weakest` / `total_pct_of_weakest` — each expansion
team's starter/total value as a share of that same benchmark, so 100% reads as
level with the floor.

For protect-style rules — no value floor, so nothing guarantees the new teams
land anywhere near competitive — `protection_gap_donation(outcome)` prices a
concrete fix: the average pick every existing team would owe to close the
starter gap, split evenly and labelled against whichever real pick in the
league's own market prices closest to it. `apply_protection_gap_donation`
applies it: the picks land in the expansion teams' `picks` (so every extras
chart already picks them up) and are charged to the donating team as a loss.
`equivalent_pick(valuations, value, season=...)` answers the same question for
any figure and any season — which round in that year's market prices closest,
and how many of it the value comes to. Notebook 07 uses it to put the
starter-gap and total-gap donations into both 2027 and 2028 picks, so the
league can settle the same debt from whichever year it prefers.

Pass `min_pick_season` to keep the label off years that are already thick with
trades — unlike the nomination rules' development slot, nobody actually chooses
this pick, so it should name a season the whole league could still offer one
from.

`ff_expansion.plotting` renders the matching charts — `plot_league_landscape`,
`plot_team_values`, `plot_starter_bench_baselines`, `plot_starter_bench_values`,
`plot_positional_starter_values`, `plot_value_with_extras`, `plot_value_lost`,
`plot_expansion_vs_existing`, `plot_losses` (players and value side by side),
`plot_scenario_comparison`, `plot_scenario_grid`, and `expansion_dashboard` for
the whole set. Pass `theme=DARK` for dark-surface colors, and
`anonymize=True` to relabel every team `Rank N`.

Anonymized labels are one ranking over the whole chart, not one per group, so
the number itself never says which side of the expansion a bar sits on — colour
alone carries that. Ranks are per-panel, by whatever that panel measures, so a
team's number changes between panels and between charts; that is what keeps the
labelling anonymous rather than a stable alias.

No chart draws values over its bars — not totals, not percentages, named or
anonymized. Magnitude is carried by the axis and by bar length; a direct label
duplicates the axis on a named chart and re-identifies a real team on an
anonymized one. The exception is `plot_expansion_vs_existing`, whose dot labels
are the only quantitative readout a strip chart has.

Figures are sized for a slide. Every one fits inside a column of a standard
16:9 deck — at most `MAX_WIDTH` (80% of slide width) by `MAX_HEIGHT` (75% of
slide height) — so a chart can be pasted in without PowerPoint rescaling it and
throwing the text sizes off. Multi-panel charts stack their panels vertically,
one column of rows, so each panel keeps the full width and comes out wide and
short; `plot_expansion_vs_existing` is the one exception, since its panels each
occupy a single x position and stacking them would waste the width. Height is a
ceiling split between panels, not a per-panel allowance, so a three-panel chart
is no taller than a two-panel one. `save_figure` writes with a tight bounding
box, which grows the file past `figsize`, so the drawing box is held a little
under the cap and the written PNG lands inside it.

Category labels are set horizontally when the longest one fits in a bar slot
and rotated only when it does not — rotation costs about half an inch of height,
which is most of the bars on a stacked panel. The fit is measured against the
real rendered text, not estimated from the character count.

All of them are vertical bar charts, ordered highest-first from the left.
`plot_positional_starter_values` groups by position with one bar per team
inside each group, and takes `phase="before"` / `phase="after"` to draw one
side of a comparison frame at a time.

`plot_league_landscape` is the whole-league overview: total, starter and bench
value as three panels stacked top to bottom so each keeps the full plot width,
which is what makes the spread between best and worst legible. Each panel ranks
on its own metric, so a team moves between them — that movement is the point.
Pass `expansion_roster_ids` to place new teams against the current league (they
take the accent hue, everyone else drops to gray); leave it out for the
pre-expansion picture, where nothing is singled out. It draws no baseline — it
is meant to be read as shape, and the baseline belongs on the chart that
defines it.

A baseline is drawn only where it is the thing being measured against. That is
`plot_starter_bench_baselines`, the chart whose subject it is, in the notebooks
where a floor governs the rule (00 and the nomination rules 03-05) — plus the
before-draft positional chart in rule 5, where a nomination of one player per
position has to clear each position's floor, so the rule is the reference line.

No post-expansion chart carries one. `plot_starter_bench_values` and
`plot_positional_starter_values` still accept `baselines` as an option, but the
notebooks pass it only in the rule-5 case above: a reference line repeated
across every later chart stops reading as the constraint it is and becomes
background furniture, and on the protect rules (01-02) there is no floor to
draw in the first place.

`plot_value_with_extras` stacks assets held outside the active roster —
taxi players and picks — on top of the roster bar, **for the expansion teams
only**. An established taxi squad and years of draft capital would otherwise
swamp the handful of development assets the new teams pick up.

`expansion_lineup_frame` is the roster view rather than the value view: each
expansion team's best starting lineup, slots down the rows and teams across the
columns, names only. Repeated slots are numbered (`RB 1`, `RB 2`) and ones that
appear once are not. Every other frame carries the values, so this one answers
the question they cannot — who a rule actually leaves the new teams starting.

It shows the **draft alone** by default (`drafted_only=True`). Free agency is
open to everyone and plays out the same way whichever exposure rule the league
picks, so a waiver-wire signing sliding into a starting slot would credit the
draft for something the draft did not do. Pass `drafted_only=False` for the
lineup a team would actually field on opening day. `lineup_frame(valuations)`
is the same table for any set of teams — notebook 06 uses it for rosters that
were never drafted at all.

`save_figure(axes, path)` writes whatever a plotting function returned,
creating parent directories, taking the format from the suffix; the notebooks
use it to file every chart under `report/<notebook>/`. Setting the notebooks'
`ANONYMIZE_PLOTS = True` and pointing `REPORT_DIR` at `../report/anonymous`
produces the same set of figures with every team anonymized, which is what
`report/anonymous/<notebook>/` holds — the version safe to share with the
league before the rules are settled.

The anonymized set is written as **SVG as well as PNG** (`FIGURE_FORMATS` in
the notebook parameters), because it is the set that ends up in a deck and SVG
is what survives being restyled. Two things make those files worth editing
rather than redrawing:

- **Text stays text.** Matplotlib converts strings to glyph outlines by
  default, which renders anywhere but leaves a design tool a pile of anonymous
  paths. `save_figure` sets `svg.fonttype: "none"`, so every label is a real
  `<text>` element that can be retyped, recoloured or reflowed. The tradeoff is
  that the font has to be available when the file is opened; a substituted one
  shifts metrics slightly rather than breaking the file.
- **Output is stable.** A fixed `svg.hashsalt` and a suppressed date stamp mean
  re-running a notebook rewrites byte-identical files, so `report/` only shows
  a diff when a chart actually changed.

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
  phased.py       draft rounds interleaved with protection rounds
  pipeline.py     load_league, ExpansionAnalysis, ScenarioOutcome, the grid runner
  store.py        save a league locally so several notebooks share one fetch
  reporting.py    pandas views
  plotting.py     matplotlib charts
notebooks/        00 loads and saves; 01-05 one exposure rule each; 06 the base
                  case; 07 positional protection with mid-draft protection rounds
report/           figures for the write-up, one subfolder per notebook
report/anonymous/ the same figures anonymized, PNG + editable SVG, safe to circulate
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
