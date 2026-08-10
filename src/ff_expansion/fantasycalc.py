"""Client for fantasycalc.com dynasty trade values.

The public values endpoint is::

    https://api.fantasycalc.com/values/current?isDynasty=&numQbs=&numTeams=&ppr=

``numTeams`` matters for two reasons: it shifts player values slightly, and it
determines how many picks per round the response enumerates (a 14-team request
returns ``Pick 1.01``..``Pick 1.14``). We therefore request values at the
*target expanded* league size — see :class:`ValuationConfig`.

fantasycalc does not expose a TE-premium parameter, so that adjustment is
applied locally in :mod:`ff_expansion.valuation`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import httpx

__all__ = [
    "PICK_TIERS",
    "SUPPORTED_TEAM_COUNTS",
    "FantasyCalcClient",
    "ValueEntry",
    "parse_pick_name",
]

BASE_URL = "https://api.fantasycalc.com"

#: fantasycalc snaps ``numTeams`` to one of these; anything else silently
#: falls back to the nearest supported size.
SUPPORTED_TEAM_COUNTS: tuple[int, ...] = (8, 10, 12, 14, 16)

PICK_TIERS: tuple[str, ...] = ("Early", "Mid", "Late")

_ORDINALS = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th"}

_EXACT_PICK_RE = re.compile(r"^(?P<season>\d{4}) Pick (?P<round>\d+)\.(?P<slot>\d+)$")
_ROUND_PICK_RE = re.compile(
    r"^(?P<season>\d{4}) (?P<round>\d+)(?:st|nd|rd|th)"
    r"(?: \((?P<tier>Early|Mid|Late)\))?$"
)


def parse_pick_name(name: str) -> tuple[int, int, int | None, str | None] | None:
    """Parse a fantasycalc pick name.

    Returns ``(season, round, slot, tier)`` or ``None`` if ``name`` is not a
    pick. ``slot`` is the 1-indexed pick within the round when fantasycalc
    quotes an exact selection (``"2026 Pick 1.05"``); ``tier`` is one of
    ``Early``/``Mid``/``Late`` for tiered future picks.
    """
    if match := _EXACT_PICK_RE.match(name):
        return (
            int(match["season"]),
            int(match["round"]),
            int(match["slot"]),
            None,
        )
    if match := _ROUND_PICK_RE.match(name):
        return int(match["season"]), int(match["round"]), None, match["tier"]
    return None


@dataclass(frozen=True, slots=True)
class ValueEntry:
    """One row of the fantasycalc values response."""

    fantasycalc_id: int
    name: str
    position: str
    value: float
    overall_rank: int
    position_rank: int
    sleeper_id: str | None = None
    nfl_team: str | None = None
    age: float | None = None
    trend_30_day: float | None = None
    redraft_value: float | None = None
    years_experience: int | None = None
    draft_year: int | None = None
    """NFL draft class. Equal to the current season for incoming rookies."""

    @property
    def is_pick(self) -> bool:
        return self.position == "PICK"

    def is_rookie_class(self, season: int) -> bool:
        """True for players entering the league in ``season``.

        Those players are allocated by the rookie draft, not free agency, so
        they are not a replacement option for a team that lost someone.
        """
        if self.draft_year is not None:
            return self.draft_year >= season
        return self.years_experience == 0

    @classmethod
    def from_api(cls, row: dict[str, Any]) -> ValueEntry:
        player = row.get("player") or {}
        sleeper_id = player.get("sleeperId")
        position = player.get("position") or "UNK"
        # Picks reuse the sleeperId field for an MFL-style token; drop it so we
        # never collide with a real player id.
        if position == "PICK":
            sleeper_id = None
        return cls(
            fantasycalc_id=int(player.get("id", 0)),
            name=player.get("name", "Unknown"),
            position=position,
            value=float(row.get("value", 0) or 0),
            overall_rank=int(row.get("overallRank", 0) or 0),
            position_rank=int(row.get("positionRank", 0) or 0),
            sleeper_id=str(sleeper_id) if sleeper_id else None,
            nfl_team=player.get("maybeTeam"),
            age=player.get("maybeAge"),
            trend_30_day=row.get("trend30Day"),
            redraft_value=row.get("redraftValue"),
            years_experience=player.get("maybeYoe"),
            draft_year=(player.get("maybeDraftInfo") or {}).get("year"),
        )


@dataclass
class FantasyCalcClient:
    """Fetches current dynasty values, with an optional on-disk cache."""

    base_url: str = BASE_URL
    timeout: float = 30.0
    cache_dir: Path | None = None
    cache_ttl: float = 60 * 60 * 6
    _client: httpx.Client | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=True)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def values(
        self,
        *,
        num_qbs: int = 1,
        num_teams: int = 12,
        ppr: float = 1.0,
        is_dynasty: bool = True,
    ) -> list[ValueEntry]:
        """Current values for the given league shape.

        ``num_teams`` is snapped to the nearest size fantasycalc supports.
        """
        num_teams = snap_team_count(num_teams)
        params = {
            "isDynasty": str(bool(is_dynasty)).lower(),
            "numQbs": num_qbs,
            "numTeams": num_teams,
            "ppr": ppr,
        }
        cache_path = self._cache_path(params)
        if self._cache_is_fresh(cache_path):
            assert cache_path is not None
            payload = json.loads(cache_path.read_text())
            return [ValueEntry.from_api(row) for row in payload]

        response = self.client.get(f"{self.base_url}/values/current", params=params)
        response.raise_for_status()
        payload = response.json()
        if not payload:
            raise RuntimeError(f"fantasycalc returned no values for {params}")
        if cache_path is not None:
            cache_path.write_text(json.dumps(payload))
        return [ValueEntry.from_api(row) for row in payload]

    def _cache_path(self, params: dict[str, Any]) -> Path | None:
        if self.cache_dir is None:
            return None
        key = "_".join(f"{k}{v}" for k, v in sorted(params.items()))
        return self.cache_dir / f"fantasycalc_{key}.json"

    def _cache_is_fresh(self, path: Path | None) -> bool:
        return (
            path is not None
            and path.exists()
            and time.time() - path.stat().st_mtime < self.cache_ttl
        )


def snap_team_count(num_teams: int) -> int:
    """Snap an arbitrary team count to the nearest size fantasycalc supports."""
    return min(SUPPORTED_TEAM_COUNTS, key=lambda n: (abs(n - num_teams), n))


def ordinal(n: int) -> str:
    """``1 -> '1st'`` in the form fantasycalc uses for pick names."""
    return _ORDINALS.get(n, f"{n}th")
