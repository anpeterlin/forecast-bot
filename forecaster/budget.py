"""How the job spends the Claude API credit: what a last-resort forecast may cost, and what is left over.

Why it exists. On 28 December 2026 the research sessions were down for fifteen hours while
MiniBench opened a round. The job answered four questions itself, reached a flat daily limit,
and let 25 questions close unanswered with about $80 of that cycle's credit unused. A flat
limit cannot tell a quiet week from an outage. This module looks at the record instead:

* how many questions a day the tournaments have been asking,
* what share of them the research sessions failed to answer lately,
* how much credit is left and how many days it has to last.

From those it works out what one last-resort forecast can afford, and picks the richest size
of pass that fits. When the sessions are failing often the passes get leaner so that every
question can still be answered; when the sessions are healthy each rare last resort gets a
full pass, and the credit the fallback does not need is released for extra passes.

A question is left unanswered only when the credit itself is used up.

Pure arithmetic over the ledger (status/coverage.json): no network, no files, no framework imports.
"""
from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

MINIBENCH = "minibench"


@dataclass(frozen=True)
class Size:
    """One size of API pass: how much research it may do, and what it is expected to cost."""

    name: str
    searches: int
    fetches: int
    fetch_tokens: int
    usd: float  # used until the record holds enough real passes of this size


# What a pass costs. Measured on 28 December 2026 with the tool versions the passes now use
# (web_search_20260318 and web_fetch_20260318, which keep search results and pages out of the
# model's context unless it picks them out with code), one pass of each size on test question 43329:
# lean $0.41 (4 searches, 1 page), standard $0.38 (6 searches, no page), full $0.41 (9 searches,
# 4 pages). With the first tool versions the six full passes on record (25 to 28 December) cost
# $1.21 to $2.53 each. The figures below allow for tournament questions taking more reasoning than
# a test question; they are used only until three real passes of a size are on record, and then
# `expected_cost` goes by the record.
LEAN = Size("lean", 4, 2, 6000, 0.45)
STANDARD = Size("standard", 6, 4, 8000, 0.60)
FULL = Size("full", 10, 8, 12000, 0.80)
SIZES = {s.name: s for s in (LEAN, STANDARD, FULL)}

LOOKBACK_DAYS = float(os.getenv("FB_BUDGET_LOOKBACK_DAYS", "14") or 14)
HALF_LIFE_DAYS = float(os.getenv("FB_BUDGET_HALF_LIFE_DAYS", "3") or 3)  # how fast an old outage stops counting
MIN_SHARE = float(os.getenv("FB_BUDGET_MIN_SHARE", "0.15") or 0.15)  # never plan for fewer failures than this
SEASON_WEIGHT = float(os.getenv("FB_BUDGET_SEASON_WEIGHT", "2") or 2)  # a season question may cost this many MiniBench ones
HOLDBACK_USD = float(os.getenv("FB_BUDGET_HOLDBACK_USD", "2") or 2)  # the estimates are not the Console's figures
OUTAGE_HOURS = float(os.getenv("FB_OUTAGE_HOURS", "6") or 6)


def _time(text: Any) -> datetime | None:
    try:
        made = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return made if made.tzinfo else made.replace(tzinfo=timezone.utc)


def weight(tournament_id: Any) -> float:
    """How much one question of this tournament may cost, in MiniBench questions.

    The season pays $50,000 over a few hundred questions and a MiniBench round $1,000 over about 60.
    """
    return 1.0 if str(tournament_id).lower() == MINIBENCH else SEASON_WEIGHT


def _first_forecast_entries(ledger: dict[str, Any], skip: Iterable[Any]) -> list[dict[str, Any]]:
    """The record's questions that are scored on one forecast standing at the close (not the refreshed tournaments)."""
    left_out = {str(s).lower() for s in skip}
    return [e for e in (ledger.get("questions") or {}).values() if isinstance(e, dict) and str(e.get("tournament")).lower() not in left_out]


def by_session(entry: dict[str, Any]) -> bool:
    """True if a research session answered this question (posted, and not by the job's own last resort)."""
    return entry.get("status") == "posted" and not entry.get("last_resort")


def sessions_down(ledger: dict[str, Any], now: datetime, skip: Iterable[Any] = (), hours: float | None = None) -> bool:
    """True if the research sessions look to be out of action right now.

    Judged from the three questions that closed most recently within the last few hours: if at
    least two closed and no session answered any of them, the sessions are taken to be down.
    """
    hours = OUTAGE_HOURS if hours is None else hours
    recent: list[tuple[datetime, dict[str, Any]]] = []
    for entry in _first_forecast_entries(ledger, skip):
        closes = _time(entry.get("close_time"))
        if closes is None or not (now - timedelta(hours=hours) < closes <= now):
            continue
        if entry.get("status") in ("posted", "missed"):
            recent.append((closes, entry))
    latest = [e for _, e in sorted(recent, key=lambda row: row[0])[-3:]]
    return len(latest) >= 2 and not any(by_session(e) for e in latest)


@dataclass(frozen=True)
class Outlook:
    """What the rest of the credit cycle is expected to ask of the fallback."""

    share: float  # of questions, the part the sessions are expected not to answer
    units_per_day: float  # questions a day, each counted at its weight
    days_left: float
    units_left: float  # share x units_per_day x days_left

    def reserve_usd(self, per_unit: float) -> float:
        return self.units_left * per_unit


def outlook(ledger: dict[str, Any], now: datetime, cycle_end: datetime, skip: Iterable[Any] = (), ended: Iterable[Any] = ()) -> Outlook:
    """Expected demand on the fallback from now to the end of the credit cycle, read off the record.

    `skip` names tournaments the fallback does not serve. `ended` names tournaments that have stopped
    asking for this cycle (a season that is over): their questions still count as evidence of how
    often the sessions fail, but no more of them are expected.
    """
    entries = _first_forecast_entries(ledger, skip)
    over = {str(t).lower() for t in ended}
    since = now - timedelta(days=LOOKBACK_DAYS)
    seen = [(t, e) for t, e in ((_time(e.get("first_seen")), e) for e in entries) if t is not None and since <= t <= now]
    earliest = min((t for t, _ in ((_time(e.get("first_seen")), e) for e in entries) if t is not None), default=None)
    span = LOOKBACK_DAYS if earliest is None else max(1.0, min(LOOKBACK_DAYS, (now - earliest).total_seconds() / 86400.0))
    units_per_day = sum(weight(e.get("tournament")) for _, e in seen if str(e.get("tournament")).lower() not in over) / span

    good = bad = 0.0
    for entry in entries:
        closes = _time(entry.get("close_time"))
        if closes is None or closes > now or closes < since or entry.get("status") not in ("posted", "missed"):
            continue
        fresh = 0.5 ** ((now - closes).total_seconds() / 86400.0 / HALF_LIFE_DAYS)  # a recent outage counts for more
        if by_session(entry):
            good += fresh
        else:
            bad += fresh
    share = (bad + 0.5) / (good + bad + 2.0) if good + bad > 0 else MIN_SHARE  # a little caution while the record is thin
    share = min(1.0, max(MIN_SHARE, share))
    days_left = max(0.0, (cycle_end - now).total_seconds() / 86400.0)
    return Outlook(share=round(share, 4), units_per_day=round(units_per_day, 4), days_left=round(days_left, 4),
                   units_left=round(share * units_per_day * days_left, 4))


def expected_cost(ledger: dict[str, Any], size: Size) -> float:
    """What one pass of this size is expected to cost: the record's recent median once it has three, else the size's estimate.

    Only passes recorded with their size count. Rows written before sizes were recorded were made
    with the first tool versions, which cost several times as much.
    """
    costs: list[float] = []
    for row in ledger.get("last_resort") or []:
        passes = int(row.get("passes") or 0)
        if row.get("posted") and passes > 0 and row.get("size") == size.name:
            costs.append(float(row.get("usd") or 0.0) / passes)
    for row in ledger.get("api_extra") or []:
        if row.get("used") and row.get("size") == size.name:
            costs.append(float(row.get("usd") or 0.0))
    costs = [c for c in costs if math.isfinite(c) and c > 0][-12:]
    return round(statistics.median(costs), 4) if len(costs) >= 3 else size.usd


@dataclass(frozen=True)
class Plan:
    size: Size
    passes: int
    usd: float  # expected cost of the whole forecast


def plan_rescue(
    ledger: dict[str, Any],
    credit_left: float,
    look: Outlook,
    tournament_id: Any,
    waiting_units: float = 0.0,
) -> Plan | None:
    """The last-resort forecast this question can afford, or None if the credit is used up.

    `credit_left` is the cycle's credit less everything spent or already promised in this run.
    `waiting_units` is the weight of all the questions wanting a last resort right now: they are
    never planned for as fewer than they are.
    """
    lean = expected_cost(ledger, LEAN)
    if credit_left < 0.4 * lean:
        return None  # nothing left that could pay for even part of a pass
    spendable = max(0.0, credit_left - HOLDBACK_USD)
    units = max(look.units_left, waiting_units, 1.0)
    w = weight(tournament_id)
    allowance = spendable / units * w
    choices = [(FULL, 2)] if w > 1.0 else []
    choices += [(FULL, 1), (STANDARD, 1), (LEAN, 1)]
    for size, passes in choices:
        cost = expected_cost(ledger, size) * passes
        if cost <= allowance:
            return Plan(size, passes, round(cost, 4))
    return Plan(LEAN, 1, round(lean, 4))  # the allowance is short: still answer, as cheaply as a real pass can be


def rescue_reserve(ledger: dict[str, Any], look: Outlook) -> float:
    """Credit to keep for last-resort forecasts over the rest of the cycle; extra passes get what is beyond it."""
    return round(look.reserve_usd(expected_cost(ledger, STANDARD)), 2)
