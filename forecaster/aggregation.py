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


def _shares(weights: Sequence[float] | None, count: int) -> list[float]:
    """Weights as shares that sum to 1; equal shares when none are given."""
    if weights is None:
        return [1.0 / count] * count
    if len(weights) != count or any(w < 0 for w in weights) or not sum(weights) > 0:
        raise ValueError("weights must be non-negative, one per item, and not all zero")
    total = float(sum(weights))
    return [float(w) / total for w in weights]


def aggregate_binary(
    probs: Sequence[float],
    lo: float = 0.01,
    hi: float = 0.99,
    extremize: float = 1.0,
    weights: Sequence[float] | None = None,
) -> float:
    """Mean of log-odds (geometric mean of odds), then clamp.

    Log-odds pooling is the standard choice under a log scoring rule: unlike the
    median it uses every run, and unlike the arithmetic mean it is not dragged
    toward 50% by one hedged run. `extremize` > 1 pushes away from 50%; it stays
    at 1.0 until resolved questions justify changing it. `weights` gives the runs
    unequal say.
    """
    if not probs:
        raise ValueError("no probabilities to aggregate")
    xs = [logit(clamp(float(p), 0.001, 0.999)) for p in probs]
    mean = sum(w * x for w, x in zip(_shares(weights, len(xs)), xs))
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

    Percentiles may arrive as 10 or 0.10; both become fractions in (0, 1). The scale is read
    from the whole set, so in a set that runs from 1 to 99 the 1 is the 1st percentile.
    """
    read: list[tuple[float, float]] = []
    for p, v in pairs:
        try:
            p = float(p)
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(p) and math.isfinite(v):
            read.append((p, v))
    scale = 100.0 if any(p > 1.0 for p, _ in read) else 1.0
    rows: dict[float, float] = {}
    for p, v in read:
        p = p / scale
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


def mean_cdf(cdfs: Sequence[Sequence[float]], weights: Sequence[float] | None = None) -> list[float]:
    """Pointwise mean of cumulative probabilities taken at the same points: a linear opinion pool.

    The pooled distribution is a mixture of the passes (equal parts unless `weights` says
    otherwise), so it keeps the probability that each pass put on its own answer. A pointwise
    median follows the middle pass and drops what the others said; when passes disagree that is
    close to betting everything on one of them, which a log score punishes hard whenever one of
    the others was right.
    """
    if not cdfs:
        raise ValueError("no distributions to pool")
    size = len(cdfs[0])
    if size == 0 or any(len(c) != size for c in cdfs):
        raise ValueError("distributions must have the same number of points")
    shares = _shares(weights, len(cdfs))
    return [sum(w * float(c[i]) for w, c in zip(shares, cdfs)) for i in range(size)]


def value_at(pairs: Sequence[tuple[float, float]], fraction: float) -> float:
    """Value at a cumulative fraction, by straight-line interpolation over cleaned (fraction, value) pairs.

    Outside the stated percentiles the nearest stated value is returned.
    """
    if not pairs:
        raise ValueError("no percentiles")
    if fraction <= pairs[0][0]:
        return pairs[0][1]
    for (p0, v0), (p1, v1) in zip(pairs, pairs[1:]):
        if fraction <= p1:
            return v0 + (v1 - v0) * (fraction - p0) / (p1 - p0)
    return pairs[-1][1]


def within_reach(
    pairs: Sequence[tuple[float, float]], lower: float, upper: float, reach: float = 1.9
) -> list[tuple[float, float]]:
    """Pull values lying far beyond the question's range back to within `reach` range-widths of it.

    Past a bound, a value only says how much probability lies outside the range. The framework
    rejects a whole pass if any value is more than two range-widths outside, which a long tail
    (a 99th percentile on an open-ended question) can reach.
    """
    span = upper - lower
    if not span > 0:
        return list(pairs)
    lo, hi = lower - reach * span, upper + reach * span
    if all(lo <= v <= hi for _, v in pairs):
        return list(pairs)
    return clean_percentiles([(p, min(hi, max(lo, v))) for p, v in pairs])
