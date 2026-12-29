"""Weights that make one population stand for another.

Two different things arrive as weights and are then handled identically. A survey such as NHANES
ships sampling weights, because some people were deliberately oversampled and each respondent
stands for a known number of others. Covariate shift produces importance weights, estimated here,
which reweight a source population so its inputs look like a target's. Both end up multiplying
rows in the same estimators, so every statistic in BioShift takes a single `weights` argument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check(values: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    """Validate weights against the data they apply to, defaulting to equal weights."""
    if weights is None:
        return np.ones(len(values))
    w = np.asarray(weights, float)
    if w.shape != (len(values),):
        raise ValueError(f"weights must have one value per observation ({len(values)}), got {w.shape}")
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    if w.sum() <= 0:
        raise ValueError("weights must not sum to zero")
    return w


def weighted_mean(values, weights=None) -> float:
    """Weighted mean."""
    v = np.asarray(values, float)
    w = _check(v, weights)
    return float(np.sum(w * v) / np.sum(w))


def weighted_quantile(values, q: float, weights=None) -> float:
    """Weighted quantile by linear interpolation of the weighted empirical CDF."""
    v = np.asarray(values, float)
    w = _check(v, weights)
    order = np.argsort(v)
    v, w = v[order], w[order]
    # Midpoints of each observation's share of the total weight, the usual convention.
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def effective_sample_size(weights) -> float:
    """Kish's effective sample size, (sum w)^2 / sum w^2.

    How many equally weighted observations the weighted sample is worth. Importance weights that
    concentrate on a handful of rows give an ESS far below the row count, which is the warning
    that a reweighted estimate rests on very few people.
    """
    w = np.asarray(weights, float)
    if w.sum() <= 0:
        raise ValueError("weights must not sum to zero")
    return float(w.sum() ** 2 / np.sum(w**2))


def _logistic_fit(x: np.ndarray, y: np.ndarray, ridge: float, max_iter: int = 100) -> np.ndarray:
    """Ridge-penalised logistic regression by iteratively reweighted least squares."""
    beta = np.zeros(x.shape[1])
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0.0  # never shrink the intercept
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        w = np.clip(p * (1 - p), 1e-8, None)
        # Solve the weighted normal equations for the Newton step.
        step = np.linalg.solve(x.T @ (w[:, None] * x) + penalty, x.T @ (y - p) - penalty @ beta)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def density_ratio(
    source: pd.DataFrame,
    target: pd.DataFrame,
    columns: list[str] | None = None,
    ridge: float = 1.0,
    clip: float | None = 10.0,
) -> np.ndarray:
    """Importance weights that make `source` resemble `target` in the given columns.

    Estimated by classification: fit a logistic model to tell the two populations apart, then take
    p/(1-p) per source row, the standard probabilistic-classifier estimate of the density ratio
    p_target(x)/p_source(x). Weights are standardised internally, mean-normalised on return, and
    clipped at `clip` times the mean so one extreme row cannot dominate. Check
    `effective_sample_size` afterwards: reweighting only works where the two populations overlap,
    and a low ESS means they barely do.
    """
    cols = columns or [c for c in source.columns if c in target.columns and pd.api.types.is_numeric_dtype(source[c])]
    if not cols:
        raise ValueError("no shared numeric columns to estimate the density ratio from")
    s, t = source[cols].to_numpy(float), target[cols].to_numpy(float)
    if np.isnan(s).any() or np.isnan(t).any():
        raise ValueError("density_ratio needs complete rows; drop or impute missing values first")

    both = np.vstack([s, t])
    centre, scale = both.mean(0), np.where(both.std(0) > 0, both.std(0), 1.0)
    design = np.hstack([np.ones((len(both), 1)), (both - centre) / scale])
    labels = np.concatenate([np.zeros(len(s)), np.ones(len(t))])

    beta = _logistic_fit(design, labels, ridge)
    p = 1 / (1 + np.exp(-np.clip(design[: len(s)] @ beta, -30, 30)))
    ratio = p / np.clip(1 - p, 1e-12, None)
    # The classifier sees len(t)/len(s) as the base rate; divide it out to leave the density ratio.
    ratio = ratio * len(s) / len(t)
    ratio = ratio / ratio.mean()
    return np.clip(ratio, None, clip) if clip else ratio
