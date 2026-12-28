"""How a continuous prediction agrees with a reference value in a new population."""

from __future__ import annotations

import numpy as np
from scipy import stats

from bioshift.uncertainty import bootstrap_ci


def _bias(p, r):
    return float(np.mean(p - r))


def _slope(p, r):
    return float(np.polyfit(r, p, 1)[0])


def _rho(p, r):
    return float(stats.spearmanr(p, r).statistic)


def calibration_report(predicted, reference, n_boot: int = 2000, seed: int | None = 0) -> dict:
    """Separate the two ways a transported model can fail.

    Discrimination (does it rank people correctly?) is Spearman's rho. Calibration (are the
    values right?) is the mean bias, predicted - reference, and the slope of predicted on
    reference (1 is ideal). A model can rank perfectly and still be miscalibrated, which is the
    usual failure under covariate shift. Each metric comes with a bootstrap interval.
    """
    p, r = np.asarray(predicted, float), np.asarray(reference, float)
    if p.shape != r.shape:
        raise ValueError("predicted and reference must have the same shape")
    keep = np.isfinite(p) & np.isfinite(r)
    p, r = p[keep], r[keep]
    out = {"n": int(len(p))}
    for name, fn in (("mean_bias", _bias), ("slope", _slope), ("spearman_rho", _rho)):
        est, lo, hi = bootstrap_ci(fn, p, r, n_boot=n_boot, seed=seed)
        out[name] = {"estimate": est, "ci_low": lo, "ci_high": hi}
    return out
