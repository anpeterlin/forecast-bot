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
BOTS_RANKED = ("include", "bots_only")  # Metaculus's own flag: bots appear in the ranking that pays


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


def _is_yearly_contest(name: str, slug: str) -> bool:
    return "acx" in slug or "acx" in name.split() or "astral codex" in name


def prize_tournaments_to_review(projects: list[dict[str, Any]], now: datetime, entered: list[Any]) -> list[dict[str, Any]]:
    """Open tournaments with prize money that the bot is not in and that a person should read the rules of.

    Listed: every one that ranks bots, and any ACX yearly contest that does not (its announcement
    may still allow AI entrants). Nothing here is entered automatically, because whether a bot can
    be paid is in each tournament's own rules.
    """
    mine = {str(e).lower() for e in entered}
    rows: list[dict[str, Any]] = []
    for p in projects:
        name, slug = (p.get("name") or ""), (p.get("slug") or "")
        try:
            prize = float(p.get("prize_pool") or 0)
        except (TypeError, ValueError):
            prize = 0.0
        ranked = p.get("bot_leaderboard_status") in BOTS_RANKED
        if prize <= 0 or not (ranked or _is_yearly_contest(name.lower(), slug.lower())):
            continue
        if str(p.get("id")).lower() in mine or (slug and slug.lower() in mine):
            continue
        start = _parse(p.get("start_date"))
        end = _parse(p.get("forecasting_end_date")) or _parse(p.get("close_date"))
        if start is None or end is None or not (start <= now <= end):
            continue
        share = (now - start) / (end - start) if end > start else 1.0
        rows.append({
            "id": p.get("id"), "name": name, "prize_pool_usd": prize, "bots_ranked": ranked,
            "forecasting_ends": end.date().isoformat(), "share_of_window_gone": round(share, 2),
            "questions": p.get("questions_count"),
        })
    return sorted(rows, key=lambda r: -r["prize_pool_usd"])


def pick_yearly_contest_ids(projects: list[dict[str, Any]], now: datetime) -> list[int]:
    """The ACX yearly prediction contest, while it is accepting forecasts.

    Astral Codex Ten's announcement for 2027 says AI forecasting agents may enter and can win
    prizes ($10,000 pool). Its questions are open for weeks and are forecast once.
    """
    picked: list[tuple[datetime, int]] = []
    for p in projects:
        name = (p.get("name") or "").lower()
        slug = (p.get("slug") or "").lower()
        if not _is_yearly_contest(name, slug):
            continue
        if p.get("bot_leaderboard_status") not in BOTS_RANKED:  # the 2026 contest showed bots but did not rank them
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
    """Contests outside the season that pay bots and are forecast once.

    Those named in FB_EXTRA_TOURNAMENT_ID (comma-separated ids or slugs), plus the ACX yearly
    contest found by live lookup while it is open (set FB_RUN_ACX=false to leave it out).
    """
    raw = os.getenv("FB_EXTRA_TOURNAMENT_ID", "").strip()
    ids: list[int | str] = [int(x) if x.strip().isdigit() else x.strip() for x in raw.split(",") if x.strip()]
    if os.getenv("FB_RUN_ACX", "true").lower() != "false":
        try:
            for found in pick_yearly_contest_ids(fetch_projects(os.getenv("METACULUS_TOKEN")), datetime.now(timezone.utc)):
                if found not in ids:
                    ids.append(found)
        except Exception as e:  # never crash the run over an optional contest
            logger.warning(f"Yearly contest lookup failed ({e}); skipping it this run.")
    return ids
