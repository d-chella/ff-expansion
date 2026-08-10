# ff-expansion

## Purpose

This project analyzes the rosters of a dynasty fantasy football league to determine the best way to
conduct a league expansion (adding new teams/managers). It pulls current roster and available-player
data, values every player, and uses those values to reason about expansion mechanics (e.g. expansion
drafts, dispersal drafts, protected-player rules).

## Data sources

- **Sleeper API** — source of league rosters, users, and available (free agent) players.
  Public, unauthenticated REST API: https://docs.sleeper.com/
- **fantasycalc.com API** — source of dynasty player/pick trade values, used to value rosters and
  available players consistently. https://fantasycalc.com

Since Sleeper league ID and expansion target size (number of teams being added) vary by run, treat them
as parameters rather than hardcoded constants — e.g. read them from a config file, environment
variables, or the top parameters cell of a notebook. Don't hardcode a specific league ID or team count
into `src/` code.

## Project structure

- `src/ff_expansion/` — all reusable logic: API clients for Sleeper and fantasycalc, data
  transformation/merging, valuation math, expansion-scenario modeling. Anything more than one-off
  exploration belongs here as importable functions/modules, not inline in a notebook.
- `notebooks/` — interactive analysis. Notebooks should import from `ff_expansion` rather than
  redefining logic inline. Use notebooks for exploration, visualization, and presenting results —
  not for logic that should be reused or tested.
- `pyproject.toml` / `uv.lock` — dependency management via `uv`.

## Environment

- Package manager: `uv` (run Python via `uv run ...`, add deps via `uv add ...`).
- Requires Python >= 3.14.
- Core dependencies: `pandas`, `matplotlib`, `jupyterlab`.
- Dev dependencies: `ruff` (lint/format), `pytest` (tests).

## Agents and Sub-agents
Use sub-agents based on a cheaper model to implement code whenever possible. Prefer Sonnet 5. Use Haiku when usage limits are approaching.

## Conventions

- Lint/format with `ruff` (`uv run ruff check .`, `uv run ruff format .`) before considering code
  changes in `src/` done.
- Add tests under a `tests/` directory alongside `src/` for non-trivial logic (valuation math, data
  merging), run with `uv run pytest`.
- Launch notebooks with `uv run jupyter lab`.
