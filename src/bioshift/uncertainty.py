"""Percentile bootstrap shared by the other modules."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def bootstrap_ci(
    statistic: Callable[..., float],
    *arrays: np.ndarray,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int | None = 0,
) -> tuple[float, float, float]:
    """Return (estimate, lower, upper) for `statistic(*arrays)` with paired resampling of rows."""
    arrays = tuple(np.asarray(a) for a in arrays)
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("all arrays must have the same length")
    if n < 2:
        raise ValueError("need at least two observations")
    rng = np.random.default_rng(seed)
    est = float(statistic(*arrays))
    reps = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        reps[i] = statistic(*(a[idx] for a in arrays))
    alpha = (1 - level) / 2
    lo, hi = np.nanpercentile(reps, [100 * alpha, 100 * (1 - alpha)])
    return est, float(lo), float(hi)
