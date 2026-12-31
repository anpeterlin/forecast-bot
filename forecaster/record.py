"""The bot's own record: which questions it answered, which it missed, and how its answers scored.

Two files in status/, both written by the posting job and by nothing else:

* coverage.json   one entry per tournament question the job has seen: when it was queued, when
                  its forecast was posted, whether it closed unanswered, and, once it resolves,
                  how each pass and the posted forecast scored.
* scorecard.json  totals worked out from coverage.json, and scorecard.md, the same as a table.

Why it exists. A question the bot does not answer scores nothing, and nothing else in the
repository shows that it happened. And without scores for resolved questions there is no
evidence for any setting: how many passes to run, whether pooling helps, whether second looks
help, whether the numeric ranges are wide enough.

File reading and writing and plain arithmetic only: no network and no framework imports.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from forecaster import budget

STATUS_DIR = Path(os.getenv("FB_STATUS_DIR", "status"))
COVERAGE = "coverage.json"
SCORECARD = "scorecard.json"
SCORECARD_TEXT = "scorecard.md"

WAITING, POSTED, MISSED, UNSUPPORTED = "waiting", "posted", "missed", "unsupported"


def _iso(when: datetime | None) -> str | None:
    if when is None:
        return None
    when = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
    return when.astimezone(timezone.utc).isoformat(timespec="seconds")


def _time(text: Any) -> datetime | None:
    try:
        made = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return made if made.tzinfo else made.replace(tzinfo=timezone.utc)


# ------------------------------------------------------------------------------ the ledger file
def load(name: str = COVERAGE) -> dict[str, Any]:
    path = STATUS_DIR / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    if name == COVERAGE and not isinstance(data.get("questions"), dict):
        data["questions"] = {}
    return data


def save(data: dict[str, Any], name: str = COVERAGE) -> bool:
    """Write the file if its content changed. Returns True if it was written."""
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    path = STATUS_DIR / name
    text = json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False, default=str) + "\n"
    text = text.encode("utf-8", "replace").decode("utf-8")
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


def save_text(text: str, name: str = SCORECARD_TEXT) -> bool:
    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    path = STATUS_DIR / name
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


# ------------------------------------------------------------------------------ coverage
def note_seen(ledger: dict[str, Any], question_id: int, facts: dict[str, Any], now: datetime, status: str = WAITING) -> None:
    """Record an open question that has no forecast yet. An entry is written once and its facts kept."""
    entry = ledger["questions"].get(str(question_id))
    if entry is None:
        entry = {"first_seen": _iso(now), "status": status}
        ledger["questions"][str(question_id)] = entry
    for key, value in facts.items():
        if value is not None and entry.get(key) in (None, ""):
            entry[key] = value
    if entry.get("status") == MISSED and status == WAITING:
        closes = _time(entry.get("close_time"))
        if closes is not None and closes > now:  # listed as open again: its window was extended
            entry["status"] = WAITING


def note_posted(ledger: dict[str, Any], question_id: int, now: datetime, passes: int, kind: str = "first") -> None:
    """Record that a forecast for this question was posted in this run.

    `kind` is "first" for the first forecast, "second_look" or "refresh" for a later one.
    """
    entry = ledger["questions"].setdefault(str(question_id), {"first_seen": _iso(now)})
    if kind == "first" or not entry.get("posted_at"):
        if not entry.get("posted_at"):
            entry["posted_at"] = _iso(now)
            entry["passes"] = int(passes)
    if kind == "second_look":
        entry["second_look_at"] = _iso(now)
    elif kind == "refresh":
        entry["refreshes"] = int(entry.get("refreshes") or 0) + 1
        entry["last_refresh_at"] = _iso(now)
    entry["status"] = POSTED


def close_out(ledger: dict[str, Any], now: datetime) -> list[tuple[int, dict[str, Any]]]:
    """Mark questions that closed while still waiting as missed. Returns the ones newly marked."""
    missed: list[tuple[int, dict[str, Any]]] = []
    for qid, entry in ledger["questions"].items():
        if entry.get("status") != WAITING:
            continue
        closes = _time(entry.get("close_time"))
        if closes is not None and closes <= now:
            entry["status"] = MISSED
            missed.append((int(qid), entry))
    return missed


def season_quiet(ledger: dict[str, Any], now: datetime, not_season: set[str], hours: float) -> bool:
    """True when the season stopped asking during this credit cycle: the rest of its credit has no season use.

    That is, the latest season question appeared in this cycle and more than `hours` ago. A new cycle with no
    season question yet is not quiet, because the next season may start any day.
    `not_season` names the tournaments that do not count (MiniBench, Market Pulse, one-off contests).
    """
    seen = [
        when for entry in (ledger.get("questions") or {}).values()
        if str(entry.get("tournament")).lower() not in not_season and (when := _time(entry.get("first_seen"))) is not None
    ]
    return bool(seen) and cycle_bounds(now)[0] <= max(seen) <= now - timedelta(hours=hours)


# ------------------------------------------------------------------------------ last-resort forecasts
def _work(usages: Any) -> dict[str, int]:
    """Tokens read and written and tools used over one or more passes, from the usage the API reported."""
    rows = [u for u in (usages if isinstance(usages, list) else [usages]) if isinstance(u, dict)]
    total = lambda *keys: int(sum(int(u.get(k) or 0) for u in rows for k in keys))  # noqa: E731
    return {
        "tokens_in": total("input_tokens", "cache_creation_input_tokens"),
        "tokens_cached": total("cache_read_input_tokens"),
        "tokens_out": total("output_tokens"),
        "searches": total("web_search_requests"),
        "fetches": total("web_fetch_requests"),
    }


def note_rescue(ledger: dict[str, Any], question_id: int, info: dict[str, Any], now: datetime) -> None:
    """Record one last-resort attempt and what it cost, whether or not it ended in a posted forecast."""
    log = ledger.setdefault("last_resort", [])
    row = {
        "at": _iso(now),
        "question_id": int(question_id),
        "usd": round(float(info.get("cost_usd") or 0.0), 4),
        "posted": bool(info.get("posted")),
        "passes": int(info.get("passes") or 0),
        "model": info.get("model"),
        "error": info.get("error"),
    }
    if info.get("size"):  # what the pass was allowed to read, and what it did read: the cost of each size is learned from these
        row["size"] = str(info["size"])
    if info.get("usage"):
        row["work"] = _work(info["usage"])
    if info.get("tools"):
        row["tools"] = info["tools"]
    log.append(row)
    del log[:-500]  # the last 500 attempts are plenty for the monthly budget and for a look back


# The Claude plan's included API credit: a fixed amount each cycle, and what is not used is lost.
API_MONTHLY_USD = float(os.getenv("FB_API_MONTHLY_USD", "100") or 100)
API_CYCLE_DAY = min(28, max(1, int(os.getenv("FB_API_CYCLE_DAY", "25") or 25)))  # day of the month the credit renews


def cycle_bounds(now: datetime, day: int | None = None) -> tuple[datetime, datetime]:
    """Start and end (UTC) of the credit cycle that `now` falls in."""
    day = API_CYCLE_DAY if day is None else day
    start = now.replace(day=day, hour=0, minute=0, second=0, microsecond=0)
    if start > now:
        start = start.replace(year=start.year - 1, month=12) if start.month == 1 else start.replace(month=start.month - 1)
    end = start.replace(year=start.year + 1, month=1) if start.month == 12 else start.replace(month=start.month + 1)
    return start, end


def note_api_pass(ledger: dict[str, Any], question_id: int, info: dict[str, Any], now: datetime) -> None:
    """Record one extra pass the job ran through the Claude API and what it cost, used or not."""
    log = ledger.setdefault("api_extra", [])
    row = {
        "at": _iso(now),
        "question_id": int(question_id),
        "usd": round(float(info.get("cost_usd") or 0.0), 4),
        "used": bool(info.get("used")),
        "model": info.get("model"),
        "error": info.get("error"),
    }
    if info.get("size"):
        row["size"] = str(info["size"])
    if info.get("usage"):
        row["work"] = _work(info["usage"])
    if info.get("tools"):
        row["tools"] = info["tools"]
    log.append(row)
    del log[:-3000]


def api_cycle_spend(ledger: dict[str, Any], now: datetime) -> dict[str, Any]:
    """Estimated USD spent through the API in the current credit cycle, by purpose."""
    start, end = cycle_bounds(now)
    spent = {"last_resort": 0.0, "api_extra": 0.0}
    passes = 0
    for key in spent:
        for row in ledger.get(key) or []:
            when = _time(row.get("at"))
            if when is not None and start <= when < end:
                spent[key] += float(row.get("usd") or 0.0)
                passes += 1 if key == "api_extra" and row.get("used") else 0
    return {
        "cycle_start": start.date().isoformat(), "cycle_end": end.date().isoformat(), "budget_usd": API_MONTHLY_USD,
        "last_resort_usd": round(spent["last_resort"], 2), "extra_passes_usd": round(spent["api_extra"], 2),
        "total_usd": round(spent["last_resort"] + spent["api_extra"], 2), "extra_passes_used": passes,
    }


def rescue_spend(ledger: dict[str, Any], now: datetime) -> tuple[float, float]:
    """Estimated USD spent on last-resort attempts so far today and so far this calendar month (UTC)."""
    day = month = 0.0
    for row in ledger.get("last_resort") or []:
        when = _time(row.get("at"))
        if when is None or (when.year, when.month) != (now.year, now.month):
            continue
        month += float(row.get("usd") or 0.0)
        if when.date() == now.date():
            day += float(row.get("usd") or 0.0)
    return round(day, 4), round(month, 4)


def minutes_between(start: Any, end: Any) -> float | None:
    a, b = _time(start), _time(end)
    return None if a is None or b is None else (b - a).total_seconds() / 60.0


# ------------------------------------------------------------------------------ scoring maths
def binary_points(p_yes: float, happened: bool) -> float:
    """Metaculus's baseline score for a yes/no forecast: 0 for 50%, +100 for certainty and right."""
    p = min(0.999999, max(0.000001, float(p_yes)))
    return 100.0 * (math.log2(p if happened else 1.0 - p) + 1.0)


def option_points(p_option: float, count: int) -> float:
    """Baseline score for the probability given to the option that happened, among `count` options."""
    p = min(1.0, max(0.000001, float(p_option)))
    return 100.0 * (math.log(p) / math.log(count) + 1.0) if count > 1 else 0.0


def bucket_points(p_bucket: float, buckets: int) -> float:
    """Baseline-style score for the probability given to the bucket that happened.

    Zero for a flat forecast over the range; Metaculus halves continuous log scores, so this does too.
    """
    p = max(1e-9, float(p_bucket))
    return 100.0 * math.log(p * buckets) / 2.0


def location(value: float, lower: float, upper: float, zero_point: float | None = None) -> float:
    """Where a value sits on the question's scale: 0 at the lower bound, 1 at the upper."""
    if zero_point is not None:
        ratio = (upper - zero_point) / (lower - zero_point)
        inside = (value - lower) * (ratio - 1.0) + (upper - lower)
        if inside <= 0:
            return -1.0
        return (math.log(inside) - math.log(upper - lower)) / math.log(ratio)
    return (value - lower) / (upper - lower)


def resolved_bucket(resolution: Any, lower: float, upper: float, buckets: int, zero_point: float | None = None) -> int | None:
    """Index of the bucket a numeric resolution falls in: -1 below the range, `buckets` above it, None if unreadable."""
    text = str(resolution).strip().lower()
    if text in ("below_lower_bound", "below lower bound"):
        return -1
    if text in ("above_upper_bound", "above upper bound"):
        return buckets
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    where = location(value, lower, upper, zero_point)
    if where < 0:
        return -1
    if where > 1:
        return buckets
    return min(buckets - 1, int(where * buckets))


def bucket_probability(heights: Sequence[float], bucket: int) -> float:
    """Probability a cumulative curve gives to one bucket; -1 and len-1 are the two outside shares."""
    n = len(heights) - 1
    if bucket < 0:
        return float(heights[0])
    if bucket >= n:
        return 1.0 - float(heights[-1])
    return float(heights[bucket + 1]) - float(heights[bucket])


def cumulative_at(heights: Sequence[float], bucket: int) -> float:
    """Cumulative probability at the middle of a bucket: where the result fell within the forecast (0 to 1)."""
    n = len(heights) - 1
    if bucket < 0:
        return float(heights[0]) / 2.0
    if bucket >= n:
        return (1.0 + float(heights[-1])) / 2.0
    return (float(heights[bucket]) + float(heights[bucket + 1])) / 2.0


# ------------------------------------------------------------------------------ the scorecard
def _mean(values: Iterable[float]) -> float | None:
    values = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return round(sum(values) / len(values), 2) if values else None


def fallback_plan(ledger: dict[str, Any], now: datetime, skip: Iterable[Any] = (), look: budget.Outlook | None = None) -> dict[str, Any]:
    """Where the fallback stands: how often the sessions failed lately and what a last resort gets now."""
    _, end = cycle_bounds(now)
    look = look or budget.outlook(ledger, now, end, skip=skip)
    left = API_MONTHLY_USD - api_cycle_spend(ledger, now)["total_usd"]
    plans = {}
    for label, tournament in (("minibench", budget.MINIBENCH), ("season", "season")):
        plan = budget.plan_rescue(ledger, left, look, tournament)
        plans[label] = "none: the credit is used up" if plan is None else f"{plan.passes} {plan.size.name} (about ${plan.usd:.2f})"
    return {
        "sessions_down_now": budget.sessions_down(ledger, now, skip=skip),
        "share_sessions_failed_recently": look.share,
        "last_resorts_expected_this_cycle": round(look.units_left, 1),
        "credit_left_usd": round(left, 2),
        "held_for_last_resorts_usd": min(round(max(left, 0.0), 2), budget.rescue_reserve(ledger, look)),
        "a_last_resort_gets": plans,
        "cost_per_pass_usd": {size.name: budget.expected_cost(ledger, size) for size in budget.SIZES.values()},
    }


def summarise(ledger: dict[str, Any], now: datetime, skip: Iterable[Any] = (), look: budget.Outlook | None = None) -> dict[str, Any]:
    """Totals over the ledger. Everything here is recomputed from the entries each time.

    `skip` names the tournaments whose forecasts are refreshed; the fallback does not serve them.
    `look` is the credit outlook the job worked out, when it has one.
    """
    entries = list(ledger["questions"].values())
    by_status: dict[str, int] = {}
    for e in entries:
        by_status[str(e.get("status"))] = by_status.get(str(e.get("status")), 0) + 1
    closed = [e for e in entries if e.get("status") in (POSTED, MISSED) and (_time(e.get("close_time")) or now) <= now]
    answered = [e for e in closed if e.get("status") == POSTED]
    waits = [m for m in (minutes_between(e.get("open_time"), e.get("posted_at")) for e in entries if e.get("posted_at")) if m is not None and m >= 0]
    scored = [e for e in entries if isinstance(e.get("score"), dict)]
    out: dict[str, Any] = {
        "updated": _iso(now),
        "questions_seen": len(entries),
        "by_status": dict(sorted(by_status.items())),
        "closed_questions": len(closed),
        "closed_answered": len(answered),
        "coverage_percent": round(100.0 * len(answered) / len(closed), 1) if closed else None,
        "missed_ids": sorted(int(q) for q, e in ledger["questions"].items() if e.get("status") == MISSED),
        "minutes_from_open_to_posted": {"mean": _mean(waits), "worst": round(max(waits), 1) if waits else None},
        "resolved_and_scored": len(scored),
    }
    attempts = ledger.get("last_resort") or []
    if attempts:
        out["last_resort"] = {
            "attempts": len(attempts),
            "forecasts_posted": sum(1 for a in attempts if a.get("posted")),
            "estimated_usd_this_month": rescue_spend(ledger, now)[1],
            "estimated_usd_in_all": round(sum(float(a.get("usd") or 0.0) for a in attempts), 2),
        }
    if attempts or ledger.get("api_extra"):
        out["api_credit"] = api_cycle_spend(ledger, now)
        try:
            out["fallback"] = fallback_plan(ledger, now, skip, look)
        except Exception:  # a notice only: never lose the scorecard over it
            pass
    kinds: dict[str, Any] = {}
    for kind in sorted({str(e.get("type")) for e in scored}):
        rows = [e["score"] for e in scored if str(e.get("type")) == kind]
        block: dict[str, Any] = {
            "count": len(rows),
            "posted": _mean(r.get("posted") for r in rows),
            "single_pass": _mean(v for r in rows for v in (r.get("passes") or [])),
            "first_two_pooled": _mean(r.get("first_two") for r in rows),
            "all_first_passes_pooled": _mean(r.get("first_pool") for r in rows),
        }
        looked = [r for r in rows if isinstance(r.get("second_look"), (int, float)) and isinstance(r.get("first_pool"), (int, float))]
        if looked:
            block["second_look"] = {
                "count": len(looked),
                "posted": _mean(r.get("posted") for r in looked),
                "without_it": _mean(r.get("first_pool") for r in looked),
            }
        if kind == "binary":
            block["calibration"] = _calibration([(r.get("p_yes"), r.get("happened")) for r in rows])
            # By outcome: about two thirds of this series' yes/no questions resolve No, and a bot that
            # believes too readily that things will happen loses its points there.
            sides = {}
            for label, flag in (("yes", True), ("no", False)):
                part = [r for r in rows if r.get("happened") is flag]
                if part:
                    sides[label] = {"count": len(part), "posted": _mean(r.get("posted") for r in part), "mean_p_yes": _mean(r.get("p_yes") for r in part)}
            block["by_outcome"] = sides
        if kind in ("numeric", "discrete", "date"):
            spots = [r.get("cumulative") for r in rows if isinstance(r.get("cumulative"), (int, float))]
            if spots:
                block["result_inside_10_to_90"] = f"{sum(0.1 <= s <= 0.9 for s in spots)} of {len(spots)} (well calibrated: about 80%)"
                block["result_inside_1_to_99"] = f"{sum(0.01 <= s <= 0.99 for s in spots)} of {len(spots)} (well calibrated: about 98%)"
        kinds[kind] = block
    out["baseline_points_by_type"] = kinds
    site: dict[str, list[float]] = {}
    for e in scored:
        for key, value in (e["score"].get("metaculus") or {}).items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                site.setdefault(key, []).append(float(value))
    out["metaculus_scores"] = {key: {"count": len(v), "mean": _mean(v), "sum": round(sum(v), 1)} for key, v in sorted(site.items())}
    return out


def _calibration(pairs: Sequence[tuple[Any, Any]]) -> list[dict[str, Any]]:
    """How often yes/no questions resolved Yes, by the probability the bot posted."""
    bands = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 1.0001)]
    table = []
    for low, high in bands:
        inside = [(p, h) for p, h in pairs if isinstance(p, (int, float)) and isinstance(h, bool) and low <= p < high]
        if inside:
            table.append({
                "posted_between": f"{low:.0%} and {min(high, 1.0):.0%}",
                "count": len(inside),
                "mean_posted": round(sum(p for p, _ in inside) / len(inside), 3),
                "share_yes": round(sum(1 for _, h in inside if h) / len(inside), 3),
            })
    return table


def scorecard_text(summary: dict[str, Any]) -> str:
    """The scorecard as a short page for a person or a later work session to read."""
    lines = [
        "# Scorecard",
        "",
        f"Written by the posting job. Last updated {summary.get('updated')}.",
        "",
        "## Coverage",
        "",
        f"- Questions seen: {summary.get('questions_seen')} ({', '.join(f'{k} {v}' for k, v in (summary.get('by_status') or {}).items())})",
        f"- Closed questions answered: {summary.get('closed_answered')} of {summary.get('closed_questions')}"
        + (f" ({summary['coverage_percent']}%)" if summary.get("coverage_percent") is not None else ""),
        f"- Missed question ids: {summary.get('missed_ids') or 'none'}",
    ]
    waits = summary.get("minutes_from_open_to_posted") or {}
    if waits.get("mean") is not None:
        lines.append(f"- Minutes from a question opening to its forecast being posted: mean {waits['mean']}, worst {waits['worst']}")
    rescue = summary.get("last_resort")
    if rescue:
        lines.append(
            f"- Last-resort forecasts (the job's own, when no research session answered in time): {rescue['forecasts_posted']} posted "
            f"in {rescue['attempts']} attempts; estimated API cost ${rescue['estimated_usd_this_month']:.2f} this month, ${rescue['estimated_usd_in_all']:.2f} in all"
        )
    credit = summary.get("api_credit")
    if credit:
        lines.append(
            f"- API credit, cycle {credit['cycle_start']} to {credit['cycle_end']}: estimated ${credit['total_usd']:.2f} of ${credit['budget_usd']:.0f} used "
            f"(${credit['extra_passes_usd']:.2f} on {credit['extra_passes_used']} extra passes, ${credit['last_resort_usd']:.2f} on last-resort forecasts)"
        )
    plan = summary.get("fallback")
    if plan:
        gets = plan.get("a_last_resort_gets") or {}
        lines.append(
            f"- Fallback: the sessions failed on about {plan['share_sessions_failed_recently']:.0%} of recent questions"
            + (" and look to be down now" if plan.get("sessions_down_now") else "")
            + (" (the season is quiet, so only MiniBench is planned for)" if plan.get("season_quiet") else "")
            + f"; about {plan['last_resorts_expected_this_cycle']:.0f} more last resorts are expected this cycle; ${plan['held_for_last_resorts_usd']:.2f} "
            f"of the ${plan['credit_left_usd']:.2f} left is held for them. A last resort now gets: MiniBench {gets.get('minibench')}, season {gets.get('season')}."
        )
    lines += ["", "## Scores on resolved questions", ""]
    kinds = summary.get("baseline_points_by_type") or {}
    if not kinds:
        lines.append("No question the bot answered has resolved yet.")
    else:
        lines += [
            "Baseline points: 0 is what an uninformed forecast earns, higher is better. They show whether pooling and",
            "second looks help; the tournament itself ranks on peer scores, shown further down when Metaculus supplies them.",
            "",
            "| Type | Resolved | Posted | One pass alone | First two pooled | First passes pooled |",
            "|---|---|---|---|---|---|",
        ]
        for kind, b in kinds.items():
            lines.append(f"| {kind} | {b['count']} | {b['posted']} | {b['single_pass']} | {b['first_two_pooled']} | {b['all_first_passes_pooled']} |")
        for kind, b in kinds.items():
            if b.get("second_look"):
                s = b["second_look"]
                lines.append(f"\nSecond looks, {kind}: {s['count']} questions, posted {s['posted']} against {s['without_it']} without the second look.")
            for label, side in (b.get("by_outcome") or {}).items():
                said = f"{side['mean_p_yes']:.0%}" if isinstance(side.get("mean_p_yes"), (int, float)) else "unknown"
                lines.append(f"\nYes/no questions that resolved {label.capitalize()}: {side['count']}, mean posted {said} Yes, mean score {side.get('posted')}.")
            for row in b.get("calibration") or []:
                lines.append(f"\nPosted between {row['posted_between']}: {row['count']} questions, mean posted {row['mean_posted']:.0%}, resolved Yes {row['share_yes']:.0%}.")
            for key in ("result_inside_10_to_90", "result_inside_1_to_99"):
                if b.get(key):
                    lines.append(f"\n{kind}, {key.replace('_', ' ')}: {b[key]}")
    site = summary.get("metaculus_scores") or {}
    if site:
        lines += ["", "## Scores from Metaculus", "", "| Score | Questions | Mean | Sum |", "|---|---|---|---|"]
        lines += [f"| {key} | {v['count']} | {v['mean']} | {v['sum']} |" for key, v in site.items()]
    others = summary.get("prize_tournaments_not_entered") or []
    if others:
        lines += [
            "", "## Prize tournaments the bot is not in", "",
            "Open now on Metaculus with prize money. Read each one's rules before entering: whether a bot can be paid is decided there.",
            "", "| Id | Tournament | Prize pool | Bots ranked | Forecasting ends | Share of its window gone | Questions |", "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {o['id']} | {o['name']} | ${o['prize_pool_usd']:,.0f} | {'yes' if o['bots_ranked'] else 'no'} | {o['forecasting_ends']} | {o['share_of_window_gone']:.0%} | {o['questions']} |"
            for o in others
        ]
    return "\n".join(lines) + "\n"
