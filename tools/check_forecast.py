"""Check a forecast file before it is committed. Standard library only.

Usage: python3 tools/check_forecast.py <question id> [<question id> ...]

Reads queue/<id>.json (written by the posting job) and forecasts/<id>.json (written by a
research session). Prints one line per file and exits non-zero if any file would be
rejected or would post a malformed forecast.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TYPES = ("binary", "multiple_choice", "numeric", "discrete", "date")


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def options_in_prompt(prompt: str) -> list[str]:
    """Option names listed in a multiple-choice prompt, in order."""
    m = re.search(r"Options \(use these names exactly\):\n((?:- .*\n?)+)", prompt or "")
    return [line[2:].strip() for line in m.group(1).splitlines() if line.startswith("- ")] if m else []


def _parse_date(text: str) -> datetime:
    dt = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def range_problems(kind: str, pts: list[tuple[float, float]], rng: Any) -> list[str]:
    """Why the posting job could not use these values on a question with this range.

    `pts` are (percentile, value) pairs sorted by percentile; dates are timestamps. `rng` is the
    "range" object of the queue file. Only the two checks that the job's library also makes are
    applied, so a pass that fails here would be dropped at posting time anyway. The usual cause
    is a units or scale mix-up.
    """
    if not isinstance(rng, dict) or not pts:
        return []
    try:
        if kind == "date":
            lo, hi = _parse_date(rng.get("lower")).timestamp(), _parse_date(rng.get("upper")).timestamp()
        else:
            lo, hi = float(rng.get("lower")), float(rng.get("upper"))
    except (TypeError, ValueError):
        return []
    if not hi > lo:
        return []

    def show(v: float) -> str:
        return datetime.fromtimestamp(v, timezone.utc).date().isoformat() if kind == "date" else f"{v:g}"

    span = hi - lo
    values = [v for _, v in pts]
    where = f"the question's range is {show(lo)} to {show(hi)}"
    problems: list[str] = []
    if not any(lo - 0.25 * span <= v <= hi + 0.25 * span for v in values):
        problems.append(f"no value is in or near the range ({where}); check the units and scale")
    zero = rng.get("zero_point")
    if kind == "numeric" and _num(zero) and any(v < zero for v in values):
        problems.append(f"values below {zero:g} cannot be placed on this question's scale")
    return problems


def outcome_problems(p: dict[str, Any], rng: Any) -> list[str]:
    """Problems with a pass that gives a probability per outcome.

    `rng` is the "range" object of the queue file; its "outcomes" list holds the allowed values.
    """
    rows = p.get("outcomes")
    if not isinstance(rows, list) or not rows:
        return ["outcomes must be a non-empty list of {value, probability_percent}"]
    allowed = rng.get("outcomes") if isinstance(rng, dict) else None
    allowed = [float(v) for v in allowed] if isinstance(allowed, list) and all(_num(v) for v in allowed) else []
    step = (allowed[-1] - allowed[0]) / (len(allowed) - 1) if len(allowed) > 1 else 1.0
    total = 0.0
    seen: set[float] = set()
    for r in rows:
        if not isinstance(r, dict) or not _num(r.get("value")):
            return ["every outcome needs a numeric value"]
        share = r.get("probability_percent")
        if not _num(share) or share < 0 or share > 100:
            return ["every probability_percent must be a number from 0 to 100"]
        value = float(r["value"])
        if allowed:
            nearest = min(allowed, key=lambda v: abs(v - value))
            if abs(nearest - value) > 0.26 * abs(step):
                return [f"{value:g} is not one of the question's outcomes ({allowed[0]:g} to {allowed[-1]:g} in steps of {step:g})"]
            value = nearest
        if value in seen:
            return [f"outcome {value:g} is listed twice"]
        seen.add(value)
        total += float(share)
    errors: list[str] = []
    for key, is_open in (("below_range_percent", "open_lower"), ("above_range_percent", "open_upper")):
        extra = p.get(key)
        if extra is None:
            continue
        if not _num(extra) or extra < 0 or extra > 100:
            errors.append(f"{key} must be a number from 0 to 100")
        elif isinstance(rng, dict) and not rng.get(is_open) and extra > 0:
            errors.append(f"{key} must be 0 or left out: that end of the range is closed")
        else:
            total += float(extra)
    if not errors and abs(total - 100) > 1.0:
        errors.append(f"the probabilities sum to {total:g}, not 100")
    return errors


def check_pass(kind: str, p: Any, options: list[str], rng: Any = None) -> list[str]:
    if not isinstance(p, dict):
        return ["pass is not an object"]
    errors: list[str] = []
    if not str(p.get("rationale") or "").strip():
        errors.append("rationale is missing")
    if kind == "binary":
        v = p.get("probability_yes_percent")
        if not _num(v) or not 0.1 <= v <= 99.9:
            errors.append("probability_yes_percent must be a number from 0.1 to 99.9")
    elif kind == "multiple_choice":
        rows = p.get("options")
        if not isinstance(rows, list) or not rows:
            return errors + ["options must be a non-empty list"]
        names = [str(r.get("option")) if isinstance(r, dict) else "" for r in rows]
        values = [r.get("probability_percent") if isinstance(r, dict) else None for r in rows]
        if any(not _num(v) or v < 0 or v > 100 for v in values):
            errors.append("every probability_percent must be a number from 0 to 100")
        elif abs(sum(values) - 100) > 1.0:
            errors.append(f"option probabilities sum to {sum(values):g}, not 100")
        if options and sorted(names) != sorted(options):
            errors.append(f"option names must be exactly {options}; got {names}")
    elif kind == "discrete":
        errors += outcome_problems(p, rng)
    else:
        rows = p.get("percentiles")
        if not isinstance(rows, list) or len(rows) < 5:
            return errors + ["percentiles must list at least 5 points"]
        pts: list[tuple[float, float]] = []
        for r in rows:
            if not isinstance(r, dict) or not _num(r.get("percentile")) or not 1 <= r["percentile"] <= 99:
                return errors + ["every percentile must be a number from 1 to 99"]
            if kind == "numeric":
                if not _num(r.get("value")):
                    return errors + ["every value must be a number"]
                pts.append((r["percentile"], float(r["value"])))
            else:
                try:
                    pts.append((r["percentile"], _parse_date(r.get("date")).timestamp()))
                except (TypeError, ValueError):
                    return errors + [f"unreadable date: {r.get('date')!r} (use YYYY-MM-DD)"]
        pts.sort()
        if any(a[0] == b[0] for a, b in zip(pts, pts[1:])):
            errors.append("a percentile is repeated")
        if any(b[1] <= a[1] for a, b in zip(pts, pts[1:])):
            errors.append("values must strictly increase with the percentile")
        errors += range_problems(kind, pts, rng)
    return errors


def check(qid: int, root: Path = ROOT) -> list[str]:
    """Problems with forecasts/<qid>.json; an empty list means it is fine to commit."""
    fpath = root / "forecasts" / f"{qid}.json"
    qpath = root / "queue" / f"{qid}.json"
    try:
        data = json.loads(fpath.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"cannot read {fpath.name}: {e}"]
    if not isinstance(data, dict):
        return ["file is not a JSON object"]
    errors: list[str] = []
    kind = data.get("type")
    if kind not in TYPES:
        errors.append(f"type must be one of {TYPES}")
    if data.get("question_id") != qid:
        errors.append(f"question_id must be {qid}")
    try:
        _parse_date(data.get("created_at"))
    except (TypeError, ValueError, AttributeError):
        errors.append("created_at must be the UTC time the file was written, in ISO 8601 form")
    options: list[str] = []
    rng: Any = None
    if qpath.exists():
        try:
            queue = json.loads(qpath.read_text(encoding="utf-8"))
        except ValueError:
            queue = {}
        if queue.get("type") and kind != queue.get("type"):
            errors.append(f"type is {kind!r} but the queue file says {queue.get('type')!r}")
        options = options_in_prompt(str(queue.get("prompt") or ""))
        rng = queue.get("range")
    passes = data.get("passes")
    if not isinstance(passes, list) or not passes:
        return errors + ["passes must be a non-empty list"]
    if kind in TYPES:
        for i, p in enumerate(passes, 1):
            errors += [f"pass {i}: {e}" for e in check_pass(kind, p, options, rng)]
    return errors


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    bad = 0
    for arg in argv:
        try:
            qid = int(arg)
        except ValueError:
            print(f"{arg}: not a question id")
            bad += 1
            continue
        errors = check(qid)
        if errors:
            bad += 1
            print(f"{qid}: NOT OK")
            for e in errors:
                print(f"  - {e}")
        else:
            print(f"{qid}: ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
