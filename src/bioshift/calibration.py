"""How a prediction agrees with a reference value in a new population."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from bioshift.uncertainty import bootstrap_ci
from bioshift.weights import _check, weighted_mean


def _bias(p, r, w):
    return weighted_mean(p - r, w)


def _slope(p, r, w):
    """Weighted least-squares slope of predicted on reference."""
    rm, pm = weighted_mean(r, w), weighted_mean(p, w)
    var = np.sum(w * (r - rm) ** 2)
    return float(np.sum(w * (r - rm) * (p - pm)) / var) if var > 0 else np.nan


def _rho(p, r, w):
    """Spearman's rho, weighted by applying the weights to the ranks."""
    if np.allclose(w, w[0]):
        return float(stats.spearmanr(p, r).statistic)
    rp, rr = stats.rankdata(p), stats.rankdata(r)
    pm, rm = weighted_mean(rp, w), weighted_mean(rr, w)
    denom = np.sqrt(np.sum(w * (rp - pm) ** 2) * np.sum(w * (rr - rm) ** 2))
    return float(np.sum(w * (rp - pm) * (rr - rm)) / denom) if denom > 0 else np.nan


def calibration_report(predicted, reference, weights=None, n_boot: int = 2000, seed: int | None = 0) -> dict:
    """Separate the two ways a transported model can fail, for a continuous prediction.

    Discrimination (does it rank people correctly?) is Spearman's rho. Calibration (are the
    values right?) is the mean bias, predicted - reference, and the slope of predicted on
    reference (1 is ideal). A model can rank perfectly and still be miscalibrated, which is the
    usual failure under covariate shift. Each metric comes with a bootstrap interval, and
    `weights` (survey or importance) are resampled alongside the rows.
    """
    p, r = np.asarray(predicted, float), np.asarray(reference, float)
    if p.shape != r.shape:
        raise ValueError("predicted and reference must have the same shape")
    w = _check(p, weights)
    keep = np.isfinite(p) & np.isfinite(r)
    p, r, w = p[keep], r[keep], w[keep]
    out = {"n": int(len(p))}
    for name, fn in (("mean_bias", _bias), ("slope", _slope), ("spearman_rho", _rho)):
        est, lo, hi = bootstrap_ci(fn, p, r, w, n_boot=n_boot, seed=seed)
        out[name] = {"estimate": est, "ci_low": lo, "ci_high": hi}
    return out


def _brier(p, y, w):
    return weighted_mean((p - y) ** 2, w)


def _ece(p, y, w, n_bins: int) -> float:
    """Expected calibration error: mean |predicted - observed| across equal-width bins."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    total = np.sum(w)
    gap = 0.0
    for b in range(n_bins):
        m = idx == b
        if np.any(m) and np.sum(w[m]) > 0:
            gap += np.sum(w[m]) / total * abs(weighted_mean(p[m], w[m]) - weighted_mean(y[m], w[m]))
    return float(gap)


def classification_calibration(
    predicted_probability,
    outcome,
    weights=None,
    n_bins: int = 10,
    n_boot: int = 2000,
    seed: int | None = 0,
) -> dict:
    """The same split for a predicted probability: does it discriminate, and is it calibrated.

    Discrimination is the AUC. Calibration is the Brier score, the expected calibration error
    (mean absolute gap between predicted and observed risk across `n_bins` bins), and the
    calibration-in-the-large gap, mean predicted minus observed rate. A risk model transported to
    a population with a different outcome prevalence typically keeps its AUC and loses its
    calibration, so the AUC alone will not tell you whether its probabilities can be acted on.

    The returned `curve` is the per-bin table behind the ECE, ready to plot against the diagonal.
    """
    p, y = np.asarray(predicted_probability, float), np.asarray(outcome, float)
    if p.shape != y.shape:
        raise ValueError("predicted_probability and outcome must have the same shape")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("predicted_probability must lie in [0, 1]")
    if not np.all(np.isin(y[np.isfinite(y)], (0, 1))):
        raise ValueError("outcome must be binary, coded 0 and 1")
    w = _check(p, weights)
    keep = np.isfinite(p) & np.isfinite(y)
    p, y, w = p[keep], y[keep], w[keep]
    if len(np.unique(y)) < 2:
        raise ValueError("outcome must contain both classes")

    out = {
        "n": int(len(p)),
        "prevalence": weighted_mean(y, w),
        "mean_predicted": weighted_mean(p, w),
    }
    out["calibration_in_the_large"] = out["mean_predicted"] - out["prevalence"]
    for name, fn in (
        ("auc", _weighted_auc),
        ("brier", _brier),
        ("ece", lambda a, b, c: _ece(a, b, c, n_bins)),
    ):
        est, lo, hi = bootstrap_ci(fn, p, y, w, n_boot=n_boot, seed=seed)
        out[name] = {"estimate": est, "ci_low": lo, "ci_high": hi}

    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = [
        {
            "bin_low": edges[b],
            "bin_high": edges[b + 1],
            "n": int(np.sum(idx == b)),
            "mean_predicted": weighted_mean(p[idx == b], w[idx == b]) if np.any(idx == b) else np.nan,
            "observed_rate": weighted_mean(y[idx == b], w[idx == b]) if np.any(idx == b) else np.nan,
        }
        for b in range(n_bins)
    ]
    out["curve"] = pd.DataFrame(rows)
    return out


def _weighted_auc(p, y, w) -> float:
    """AUC as the weighted probability that a case outranks a control, ties counted as half."""
    pos, neg = y == 1, y == 0
    wp, wn = w[pos], w[neg]
    if wp.sum() <= 0 or wn.sum() <= 0:
        return np.nan
    # Rank-based form: sum over case/control pairs, vectorised through the sorted controls.
    order = np.argsort(p[neg])
    sp, sw = p[neg][order], wn[order]
    below = np.concatenate([[0.0], np.cumsum(sw)])
    lo = np.searchsorted(sp, p[pos], side="left")
    hi = np.searchsorted(sp, p[pos], side="right")
    concordant = below[lo] + 0.5 * (below[hi] - below[lo])
    return float(np.sum(wp * concordant) / (wp.sum() * wn.sum()))
