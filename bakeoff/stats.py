"""Percentiles and the paired bootstrap confidence interval."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass


def derive_seed(*parts) -> int:
    """Stable 32-bit seed from any values (Python's hash() is salted per process)."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def percentile(values: list[float], q: float) -> float:
    """Percentile with linear interpolation between closest ranks (q from 0 to 100)."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


@dataclass(frozen=True)
class PairedDifference:
    mean: float
    low: float
    high: float
    n: int


def paired_bootstrap(a: list[float], b: list[float], samples: int = 5000,
                     confidence: float = 0.95, seed: int = 0) -> PairedDifference:
    """Confidence interval for mean(a - b), resampling the pairs together.

    a[i] and b[i] must refer to the same case. Resampling pairs keeps the
    case difficulty out of the variance, so the interval is much narrower
    than comparing two independent means.
    """
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and of equal length")
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = [sum(rng.choices(diffs, k=n)) / n for _ in range(samples)]
    tail = (1 - confidence) / 2 * 100
    return PairedDifference(
        mean=sum(diffs) / n,
        low=percentile(means, tail),
        high=percentile(means, 100 - tail),
        n=n,
    )
