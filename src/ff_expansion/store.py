"""Save a league's raw API payloads locally so several notebooks share one fetch.

One notebook pulls from Sleeper and fantasycalc and writes the raw JSON; the
scenario notebooks rebuild the same :class:`~ff_expansion.pipeline.LeagueSnapshot`
from disk. Raw payloads rather than a pickled snapshot, so the files stay
inspectable and survive changes to this package.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import ExpansionConfig
from .fantasycalc import FantasyCalcClient, ValueEntry
from .league import parse_league_settings
from .sleeper import SleeperClient

__all__ = [
    "LeagueStore",
    "OfflineFantasyCalcClient",
    "OfflineSleeperClient",
    "StoreError",
]

LEAGUE_FILE = "league.json"
ROSTERS_FILE = "rosters.json"
USERS_FILE = "users.json"
TRADED_PICKS_FILE = "traded_picks.json"
PLAYERS_FILE = "players.json"
VALUES_FILE = "fantasycalc_values.json"
META_FILE = "metadata.json"


class StoreError(RuntimeError):
    """Raised when saved league data is missing or does not match the request."""


def _read(path: Path) -> Any:
    if not path.exists():
        raise StoreError(f"{path} is missing — run the data-loading notebook first")
    return json.loads(path.read_text())


def _write(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1))


@dataclass(frozen=True, slots=True)
class OfflineSleeperClient:
    """Serves saved Sleeper payloads through the :class:`SleeperClient` interface."""

    path: Path

    def league(self, league_id: str) -> dict[str, Any]:
        return _read(self.path / LEAGUE_FILE)

    def rosters(self, league_id: str) -> list[dict[str, Any]]:
        return _read(self.path / ROSTERS_FILE)

    def users(self, league_id: str) -> list[dict[str, Any]]:
        return _read(self.path / USERS_FILE)

    def traded_picks(self, league_id: str) -> list[dict[str, Any]]:
        return _read(self.path / TRADED_PICKS_FILE)

    def players(self, sport: str = "nfl") -> dict[str, dict[str, Any]]:
        players = self.path / PLAYERS_FILE
        if not players.exists():
            raise StoreError(
                "No player names were saved. Re-run the data-loading notebook "
                "with save_player_names=True, or pass fetch_player_names=False."
            )
        return _read(players)


@dataclass(frozen=True, slots=True)
class OfflineFantasyCalcClient:
    """Serves saved fantasycalc values, checking they match the league shape.

    Values depend on ``numQbs``/``numTeams``, so silently serving a file fetched
    for a different shape would corrupt every downstream number.
    """

    path: Path

    def values(
        self,
        *,
        num_qbs: int = 1,
        num_teams: int = 12,
        ppr: float = 1.0,
        is_dynasty: bool = True,
    ) -> list[ValueEntry]:
        meta = _read(self.path / META_FILE).get("fantasycalc", {})
        requested = {
            "num_qbs": num_qbs,
            "num_teams": num_teams,
            "ppr": ppr,
            "is_dynasty": is_dynasty,
        }
        mismatched = {
            k: (meta.get(k), v) for k, v in requested.items() if meta.get(k) != v
        }
        if mismatched:
            detail = ", ".join(
                f"{k}: saved {saved!r}, requested {want!r}"
                for k, (saved, want) in mismatched.items()
            )
            raise StoreError(
                f"Saved values do not match this league shape ({detail}). "
                "Re-run the data-loading notebook."
            )
        return [ValueEntry.from_api(row) for row in _read(self.path / VALUES_FILE)]


@dataclass(frozen=True, slots=True)
class LeagueStore:
    """A directory of saved league data."""

    path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))

    @property
    def exists(self) -> bool:
        return (self.path / META_FILE).exists()

    @property
    def metadata(self) -> dict[str, Any]:
        return _read(self.path / META_FILE)

    def sleeper(self) -> OfflineSleeperClient:
        return OfflineSleeperClient(self.path)

    def fantasycalc(self) -> OfflineFantasyCalcClient:
        return OfflineFantasyCalcClient(self.path)

    # ------------------------------------------------------------------ save

    def save(
        self,
        config: ExpansionConfig,
        *,
        save_player_names: bool = True,
        sleeper: SleeperClient | None = None,
        fantasycalc: FantasyCalcClient | None = None,
    ) -> dict[str, Any]:
        """Fetch everything this league needs and write it to :attr:`path`.

        fantasycalc is queried at the *expanded* league size, so the saved values
        are only valid for this ``new_teams``; the metadata records that and
        :class:`OfflineFantasyCalcClient` enforces it.
        """
        sleeper = sleeper or SleeperClient(cache_dir=config.cache_dir)
        fantasycalc = fantasycalc or FantasyCalcClient(cache_dir=config.cache_dir)
        self.path.mkdir(parents=True, exist_ok=True)

        league = sleeper.league(config.league_id)
        settings = parse_league_settings(league)
        rosters = sleeper.rosters(config.league_id)
        users = sleeper.users(config.league_id)
        traded_picks = sleeper.traded_picks(config.league_id)

        _write(self.path / LEAGUE_FILE, league)
        _write(self.path / ROSTERS_FILE, rosters)
        _write(self.path / USERS_FILE, users)
        _write(self.path / TRADED_PICKS_FILE, traded_picks)

        from .config import ValuationConfig

        valuation = ValuationConfig(
            num_teams=len(rosters) + config.new_teams,
            num_qbs=settings.qb_slots,
            ppr=1.0,
        )
        params = {
            "num_qbs": valuation.num_qbs,
            "num_teams": valuation.fantasycalc_num_teams,
            "ppr": valuation.ppr,
            "is_dynasty": True,
        }
        values = fantasycalc.client.get(
            f"{fantasycalc.base_url}/values/current",
            params={
                "isDynasty": "true",
                "numQbs": params["num_qbs"],
                "numTeams": params["num_teams"],
                "ppr": params["ppr"],
            },
        )
        values.raise_for_status()
        _write(self.path / VALUES_FILE, values.json())

        if save_player_names:
            rostered = {
                str(p) for roster in rosters for p in (roster.get("players") or [])
            }
            everyone = sleeper.players()
            _write(
                self.path / PLAYERS_FILE,
                {pid: row for pid, row in everyone.items() if pid in rostered},
            )

        metadata = {
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "league_id": config.league_id,
            "league_name": settings.name,
            "season": settings.season,
            "new_teams": config.new_teams,
            "n_rosters": len(rosters),
            "starter_slots": list(settings.starter_slots),
            "bench_slots": settings.bench_slots,
            "taxi_slots": settings.taxi_slots,
            "is_superflex": settings.is_superflex,
            "n_values": len(values.json()),
            "has_player_names": save_player_names,
            "fantasycalc": params,
        }
        _write(self.path / META_FILE, metadata)
        return metadata

    # ------------------------------------------------------------------ load

    def load(self, config: ExpansionConfig, **kwargs: object):
        """Rebuild a :class:`LeagueSnapshot` from the saved payloads.

        Same code path as a live load — only the clients differ.
        """
        from .pipeline import load_league

        meta = self.metadata
        if meta["league_id"] != config.league_id:
            raise StoreError(
                f"Saved data is for league {meta['league_id']}, not {config.league_id}"
            )
        if meta["new_teams"] != config.new_teams:
            raise StoreError(
                f"Saved values were fetched for {meta['new_teams']} new teams, "
                f"not {config.new_teams}. Re-run the data-loading notebook."
            )
        kwargs.setdefault("fetch_player_names", meta.get("has_player_names", False))
        return load_league(
            config, sleeper=self.sleeper(), fantasycalc=self.fantasycalc(), **kwargs
        )

    def analysis(self, config: ExpansionConfig, **kwargs: object):
        """Rebuild an :class:`ExpansionAnalysis` from the saved payloads."""
        from .pipeline import ExpansionAnalysis

        return ExpansionAnalysis(snapshot=self.load(config, **kwargs), config=config)

    def describe(self) -> str:  # pragma: no cover - display only
        meta = self.metadata
        return (
            f"{meta['league_name']} ({meta['season']}) — {meta['n_rosters']} teams, "
            f"+{meta['new_teams']} expansion\n"
            f"fetched {meta['fetched_at']} · {meta['n_values']} valued assets · "
            f"fantasycalc numQbs={meta['fantasycalc']['num_qbs']} "
            f"numTeams={meta['fantasycalc']['num_teams']}"
        )
