"""How much laboratory measurement error widens one person's estimate."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def measurement_interval(
    model: Callable[[pd.DataFrame], np.ndarray],
    data: pd.DataFrame,
    cv: dict[str, float],
    n_draws: int = 2000,
    level: float = 0.95,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Monte Carlo propagation of analytical error, person by person.

    Each biomarker in `cv` is perturbed with multiplicative Gaussian noise whose coefficient of
    variation is the laboratory's analytical CV (for example 0.03 for 3%). The model is re-run on
    every draw, and each person gets the central `level` interval of their own predictions.
    Biomarkers not listed in `cv` are treated as exact.
    """
    missing = set(cv) - set(data.columns)
    if missing:
        raise ValueError(f"cv lists columns not in data: {sorted(missing)}")
    rng = np.random.default_rng(seed)
    point = np.asarray(model(data), float)
    draws = np.empty((n_draws, len(data)))
    for i in range(n_draws):
        noisy = data.copy()
        for col, c in cv.items():
            noisy[col] = data[col].to_numpy(float) * (1 + rng.normal(0, c, len(data)))
        draws[i] = model(noisy)
    a = (1 - level) / 2
    lo, hi = np.percentile(draws, [100 * a, 100 * (1 - a)], axis=0)
    return pd.DataFrame({"estimate": point, "ci_low": lo, "ci_high": hi, "width": hi - lo}, index=data.index)
