# Expansion analysis — report assets

Figures for the written-up analysis. Each notebook writes into its own
subfolder, so a figure's provenance is its path: regenerate anything here by
re-running the notebook of the same name.

```
report/
  00_load_league/            the league as it stands
  01_protect_no_cap/         exposure rule 1
  02_protect_capped/         exposure rule 2
  03_nominate_no_floor/      exposure rule 3
  04_nominate_starter_baseline/  exposure rule 4
  05_nominate_per_position/  exposure rule 5
  06_free_agency/            the base case
  07_staged_protection/      the staged protect-and-draft format
```

## What each figure is

Common to every scenario notebook (01–05):

| File | Shows |
|---|---|
| `baselines.png` | starter and bench value per team against the value floors |
| `positional_before.png` | average starter value by position, grouped, with each position's floor |
| `positional_after.png` | the same after the draft, expansion teams included |
| `expansion_vs_existing.png` | where the new teams land in the league's spread |
| `starter_bench_after.png` | starter and bench value per team after the draft |
| `team_values_after.png` | roster value per team, starters and bench stacked |
| `value_with_extras.png` | roster value plus what the new teams hold outside it |
| `losses.png` | players and value each existing team gives up |

`00_load_league/` carries `team_values.png`, `baselines.png` and
`positional.png` for the pre-expansion league. `06_free_agency/` carries
`team_values.png`, `fa_bench.png` and `bench_tiers.png`.

`07_staged_protection/` compares five staged formats rather than one rule, so
it carries `baselines` and `expansion_vs_existing` for the headline format,
`scenario_comparison` across all five, and `losses_1..5` and
`starter_bench_1..5` — one pair per format, numbered as in the notebook. Every
one is written twice, `.png` and `.svg`: the PNG for anything that wants a
plain image, the SVG for anything that will be scaled or printed. Both come
from the same figure, so they never disagree.

## Regenerating

```bash
cd notebooks
uv run jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

Notebook 00 needs a network connection; the rest read its saved snapshot.
Set `ANONYMIZE_PLOTS = True` in a notebook's parameters cell to relabel the
teams `Current N` / `Expansion N` before sharing anything outside the league.
