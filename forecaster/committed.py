"""Forecasts committed to the repository by a separate research session.

Used when the scheduled job has no model credential of its own. The job writes one
file per open question to queue/. A research session reads those files, does the
research, and writes forecasts/<question id>.json. The job then posts what it finds.

Some tournaments need a forecast kept up to date while its question stays open. For those
the job puts a question back in the queue, marked "refresh", once its standing forecast is
old enough, and removes the used-up forecast file. A research session writes a new file,
and the job posts it because it is newer than the standing forecast.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORECAST_DIR = Path(os.getenv("FB_FORECAST_DIR", "forecasts"))
QUEUE_DIR = Path(os.getenv("FB_QUEUE_DIR", "queue"))
_REQUIRED = {
    "binary": "probability_yes_percent",
    "multiple_choice": "options",
    "numeric": "percentiles",
    "date": "percentiles",
}
_counters: dict[int, int] = {}


class NoCommittedForecast(Exception):
    """There is no usable forecast file for this question."""


def forecast_path(question_id: int) -> Path:
    return FORECAST_DIR / f"{int(question_id)}.json"


def load_passes(question_id: int) -> list[dict[str, Any]]:
    path = forecast_path(question_id)
    if not path.exists():
        raise NoCommittedForecast(f"no committed forecast for question {question_id}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise NoCommittedForecast(f"unreadable forecast file {path}: {e}") from e
    if not isinstance(data, dict):
        raise NoCommittedForecast(f"forecast file {path} is not an object")
    key = _REQUIRED.get(str(data.get("type")))
    passes = [
        p
        for p in (data.get("passes") or [])
        if isinstance(p, dict) and (key is None or p.get(key) not in (None, [], ""))
    ]
    if not passes:
        raise NoCommittedForecast(f"forecast file {path} has no usable passes")
    return passes


def has_forecast(question_id: int | None) -> bool:
    if question_id is None:
        return False
    try:
        load_passes(question_id)
    except NoCommittedForecast:
        return False
    return True


def created_at(question_id: int | None) -> datetime | None:
    """When the committed forecast for a question was written, or None if unknown."""
    if question_id is None:
        return None
    try:
        data = json.loads(forecast_path(question_id).read_text(encoding="utf-8"))
        made = datetime.fromisoformat(str(data["created_at"]).strip().replace("Z", "+00:00"))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return made if made.tzinfo else made.replace(tzinfo=timezone.utc)


def next_pass(question_id: int) -> dict[str, Any]:
    """Return the next committed pass for a question, cycling if fewer passes were written than asked for."""
    passes = load_passes(question_id)
    i = _counters.get(question_id, 0)
    _counters[question_id] = i + 1
    return {"output": passes[i % len(passes)]}


def strip_clock(prompt: str) -> str:
    """Drop the 'Now: ...' line so an unchanged question gives an unchanged queue file."""
    return re.sub(r"^Now: .*\n\n?", "", prompt, count=1, flags=re.M)


def write_queue(entries: dict[int, dict[str, Any]], scope: str) -> tuple[int, int]:
    """Write one file per wanted question and remove this scope's stale files. Returns (written, removed)."""
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    written = removed = 0
    for qid, entry in entries.items():
        path = QUEUE_DIR / f"{int(qid)}.json"
        text = json.dumps(entry, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            written += 1
    wanted = {int(q) for q in entries}
    for path in QUEUE_DIR.glob("*.json"):
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            old = {}
        if isinstance(old, dict) and old.get("scope") == scope and int(old.get("question_id") or -1) not in wanted:
            path.unlink()
            removed += 1
    return written, removed
