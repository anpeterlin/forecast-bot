"""Pure aggregation maths. No network, no framework imports, so it is unit-testable."""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def clamp(p: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, p))


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def inv_logit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def aggregate_binary(
    probs: Sequence[float], lo: float = 0.01, hi: float = 0.99, extremize: float = 1.0
) -> float:
    """Mean of log-odds (geometric mean of odds), then clamp.

    Log-odds pooling is the standard choice under a log scoring rule: unlike the
    median it uses every run, and unlike the arithmetic mean it is not dragged
    toward 50% by one hedged run. `extremize` > 1 pushes away from 50%; it stays
    at 1.0 until resolved questions justify changing it.
    """
    if not probs:
        raise ValueError("no probabilities to aggregate")
    xs = [logit(clamp(float(p), 0.001, 0.999)) for p in probs]
    mean = sum(xs) / len(xs)
    return clamp(inv_logit(mean * extremize), lo, hi)


def normalize_options(
    weights: dict[str, float], options: Sequence[str], floor: float = 0.005
) -> dict[str, float]:
    """Map loose option probabilities onto the exact option list.

    Every option gets at least `floor` (a 0% on the option that happens is an
    unbounded loss under log scoring), then everything is rescaled to sum to 1.
    Unknown option names are ignored; missing options start at the floor.
    """
    if not options:
        raise ValueError("no options")
    canon = {_norm(o): o for o in options}
    out = {o: 0.0 for o in options}
    for name, w in weights.items():
        key = canon.get(_norm(name))
        if key is not None and w is not None and math.isfinite(float(w)):
            out[key] += max(0.0, float(w))
    total = sum(out.values())
    if total <= 0:
        out = {o: 1.0 for o in options}
        total = float(len(options))
    out = {o: v / total for o, v in out.items()}
    out = {o: max(floor, v) for o, v in out.items()}
    total = sum(out.values())
    return {o: v / total for o, v in out.items()}


def _norm(s: str) -> str:
    s = str(s).strip().lower()
    for prefix in ("option ", "option_", "option:"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return " ".join(s.replace('"', "").replace("'", "").split())


def clean_percentiles(pairs: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sort (percentile, value) pairs, drop bad rows, force strictly increasing values.

    Percentiles may arrive as 10 or 0.10; both become fractions in (0, 1).
    """
    rows: dict[float, float] = {}
    for p, v in pairs:
        try:
            p = float(p)
            v = float(v)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(p) and math.isfinite(v)):
            continue
        if p > 1.0:
            p = p / 100.0
        if 0.0 < p < 1.0:
            rows[round(p, 4)] = v
    ordered = sorted(rows.items())
    if len(ordered) < 3:
        raise ValueError("need at least three valid percentiles")
    values = sorted(v for _, v in ordered)  # repair mis-ordered values
    span = (values[-1] - values[0]) or max(abs(values[0]), 1.0)
    eps = span * 1e-6
    fixed: list[tuple[float, float]] = []
    prev = None
    for (p, _), v in zip(ordered, values):
        if prev is not None and v <= prev:
            v = prev + eps
        fixed.append((p, v))
        prev = v
    return fixed
