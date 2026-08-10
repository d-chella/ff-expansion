"""Thin client for the public Sleeper API.

Only the read-only, unauthenticated endpoints are used:
https://docs.sleeper.com/
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import httpx

__all__ = ["SleeperClient", "SleeperError"]

BASE_URL = "https://api.sleeper.app/v1"


class SleeperError(RuntimeError):
    """Raised when Sleeper returns an unusable response."""


@dataclass
class SleeperClient:
    """Fetches league data from Sleeper, with an optional on-disk cache.

    The player dictionary (``/players/nfl``) is ~5 MB, so a ``cache_dir`` is
    strongly recommended if you plan to call :meth:`players` more than once.
    """

    base_url: str = BASE_URL
    timeout: float = 30.0
    cache_dir: Path | None = None
    cache_ttl: float = 60 * 60 * 12
    """Seconds before a cached response is considered stale."""
    _client: httpx.Client | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ HTTP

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

    def _cache_path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        safe = key.strip("/").replace("/", "_")
        return self.cache_dir / f"sleeper_{safe}.json"

    def _cache_is_fresh(self, path: Path | None) -> bool:
        return (
            path is not None
            and path.exists()
            and time.time() - path.stat().st_mtime < self.cache_ttl
        )

    def _get(self, path: str, *, cache_key: str | None = None) -> Any:
        cache_path = self._cache_path(cache_key) if cache_key else None
        if self._cache_is_fresh(cache_path):
            assert cache_path is not None
            return json.loads(cache_path.read_text())

        response = self.client.get(f"{self.base_url}{path}")
        if response.status_code == 404:
            raise SleeperError(f"Sleeper returned 404 for {path}")
        response.raise_for_status()
        payload = response.json()
        if payload is None:
            raise SleeperError(f"Sleeper returned an empty body for {path}")

        if cache_path is not None:
            cache_path.write_text(json.dumps(payload))
        return payload

    # ------------------------------------------------------------- endpoints

    def state(self, sport: str = "nfl") -> dict[str, Any]:
        """Current season/week state, used to anchor draft-pick seasons."""
        return self._get(f"/state/{sport}")

    def league(self, league_id: str) -> dict[str, Any]:
        return self._get(f"/league/{league_id}", cache_key=f"league_{league_id}")

    def rosters(self, league_id: str) -> list[dict[str, Any]]:
        return self._get(
            f"/league/{league_id}/rosters", cache_key=f"rosters_{league_id}"
        )

    def users(self, league_id: str) -> list[dict[str, Any]]:
        return self._get(f"/league/{league_id}/users", cache_key=f"users_{league_id}")

    def traded_picks(self, league_id: str) -> list[dict[str, Any]]:
        return self._get(
            f"/league/{league_id}/traded_picks", cache_key=f"traded_picks_{league_id}"
        )

    def drafts(self, league_id: str) -> list[dict[str, Any]]:
        return self._get(f"/league/{league_id}/drafts", cache_key=f"drafts_{league_id}")

    def players(self, sport: str = "nfl") -> dict[str, dict[str, Any]]:
        """The full NFL player dictionary keyed by Sleeper player id.

        Large (~5 MB). Used only to put names/positions on rostered players that
        fantasycalc does not rank; those players are valued at replacement level
        anyway, so this call is optional.
        """
        return self._get(f"/players/{sport}", cache_key=f"players_{sport}")
