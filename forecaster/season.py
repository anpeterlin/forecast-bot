"""Find which bot tournaments to forecast on, without hard-coding a season.

The framework ships a constant for the current season that goes stale when a new
season starts and the lockfile has not been updated. This looks the season up.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)
TOURNAMENTS_URL = "https://www.metaculus.com/api/projects/tournaments/"
MINIBENCH_ID = "minibench"


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def pick_season_ids(projects: list[dict[str, Any]], now: datetime) -> list[int]:
    """Seasonal bot tournaments that are accepting forecasts at `now`.

    A season is any tournament whose name contains "FutureEval" and whose
    forecasting window contains `now`. MiniBench is handled separately.
    """
    picked: list[tuple[datetime, int]] = []
    for p in projects:
        name = (p.get("name") or "").lower()
        slug = (p.get("slug") or "").lower()
        if "futureeval" not in name and "futureeval" not in slug and "aib" not in slug:
            continue
        if "minibench" in name or "minibench" in slug:
            continue
        start, end = _parse(p.get("start_date")), _parse(p.get("forecasting_end_date"))
        if start is None or end is None or not (start <= now <= end):
            continue
        picked.append((start, int(p["id"])))
    return [pid for _, pid in sorted(picked, reverse=True)]


def pick_market_pulse_ids(projects: list[dict[str, Any]], now: datetime) -> list[int]:
    """Market Pulse rounds that are accepting forecasts at `now`.

    Bots can win prizes there, and a forecast has to be kept up to date for as long
    as its question is open, so these rounds get refreshed forecasts.
    """
    picked: list[tuple[datetime, int]] = []
    for p in projects:
        name = (p.get("name") or "").lower()
        slug = (p.get("slug") or "").lower()
        if "market-pulse" not in slug and "market pulse" not in name:
            continue
        start = _parse(p.get("start_date"))
        end = _parse(p.get("forecasting_end_date")) or _parse(p.get("close_date"))
        if start is None or end is None or not (start <= now <= end):
            continue
        picked.append((start, int(p["id"])))
    return [pid for _, pid in sorted(picked, reverse=True)]


def fetch_projects(token: str | None, timeout: int = 30) -> list[dict[str, Any]]:
    headers = {"User-Agent": "forecast-bot/1.0", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Token {token}"
    with urlopen(Request(TOURNAMENTS_URL, headers=headers), timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data if isinstance(data, list) else data.get("results", [])


def current_tournaments(fallback_season_id: int | str | None) -> list[int | str]:
    """Season id(s) plus MiniBench. Order: env override, live lookup, framework constant."""
    ids: list[int | str] = []
    override = os.getenv("AIB_TOURNAMENT_ID", "").strip()
    if override:
        ids = [int(x) if x.strip().isdigit() else x.strip() for x in override.split(",") if x.strip()]
    else:
        try:
            ids = list(pick_season_ids(fetch_projects(os.getenv("METACULUS_TOKEN")), datetime.now(timezone.utc)))
        except Exception as e:  # network or shape change: fall back, never crash the run
            logger.warning(f"Season lookup failed ({e}); using framework constant.")
        if not ids and fallback_season_id is not None:
            ids = [fallback_season_id]
    if os.getenv("FB_RUN_MINIBENCH", "true").lower() != "false" and MINIBENCH_ID not in ids:
        ids.append(MINIBENCH_ID)
    return ids


def refresh_tournaments() -> list[int | str]:
    """Tournaments whose standing forecasts are refreshed. Order: env override, live lookup."""
    if os.getenv("FB_RUN_MARKET_PULSE", "true").lower() == "false":
        return []
    override = os.getenv("FB_REFRESH_TOURNAMENT_ID", "").strip()
    if override:
        return [int(x) if x.strip().isdigit() else x.strip() for x in override.split(",") if x.strip()]
    try:
        return list(pick_market_pulse_ids(fetch_projects(os.getenv("METACULUS_TOKEN")), datetime.now(timezone.utc)))
    except Exception as e:  # never crash the run over an optional tournament
        logger.warning(f"Market Pulse lookup failed ({e}); skipping it this run.")
        return []


def extra_tournaments() -> list[int | str]:
    """One-off tournaments to forecast on once, named in FB_EXTRA_TOURNAMENT_ID (comma-separated ids or slugs)."""
    raw = os.getenv("FB_EXTRA_TOURNAMENT_ID", "").strip()
    return [int(x) if x.strip().isdigit() else x.strip() for x in raw.split(",") if x.strip()]
