"""Which inputs differ between the population a model was built on and the one it is applied to."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from bioshift.weights import _check, weighted_mean, weighted_quantile


def _weighted_ks(s, ws, t, wt) -> float:
    """Two-sample KS statistic on weighted empirical CDFs."""
    grid = np.unique(np.concatenate([s, t]))
    cdf_s = np.array([np.sum(ws[s <= g]) for g in grid]) / np.sum(ws)
    cdf_t = np.array([np.sum(wt[t <= g]) for g in grid]) / np.sum(wt)
    return float(np.max(np.abs(cdf_s - cdf_t)))


def _weighted_var(v, w) -> float:
    m = weighted_mean(v, w)
    return float(np.sum(w * (v - m) ** 2) / np.sum(w))


def feature_shift(
    source: pd.DataFrame,
    target: pd.DataFrame,
    columns: list[str] | None = None,
    source_weights=None,
    target_weights=None,
) -> pd.DataFrame:
    """Per-feature shift between two populations.

    Returns one row per feature with the two-sample Kolmogorov-Smirnov statistic (any difference
    in distribution), the standardised mean difference (location, in pooled SD units), and the
    medians. Rows are sorted by KS statistic, largest shift first.

    Pass `source_weights` or `target_weights` to work on a weighted population: survey sampling
    weights, or importance weights from `density_ratio`. The KS p-value is only reported for the
    unweighted comparison, because the null distribution of the statistic depends on the weights
    and the usual asymptotic formula no longer applies.
    """
    cols = columns or [c for c in source.columns if c in target.columns and pd.api.types.is_numeric_dtype(source[c])]
    ws_all = _check(source.index.to_numpy(), source_weights)
    wt_all = _check(target.index.to_numpy(), target_weights)
    weighted = source_weights is not None or target_weights is not None

    rows = []
    for c in cols:
        keep_s, keep_t = source[c].notna().to_numpy(), target[c].notna().to_numpy()
        s, ws = source[c].to_numpy(float)[keep_s], ws_all[keep_s]
        t, wt = target[c].to_numpy(float)[keep_t], wt_all[keep_t]
        if len(s) < 2 or len(t) < 2:
            raise ValueError(f"{c}: need at least two non-missing values in each population")

        pooled = np.sqrt((_weighted_var(s, ws) + _weighted_var(t, wt)) / 2)
        rows.append(
            {
                "feature": c,
                "ks_statistic": _weighted_ks(s, ws, t, wt) if weighted else stats.ks_2samp(s, t).statistic,
                "ks_pvalue": np.nan if weighted else stats.ks_2samp(s, t).pvalue,
                "smd": (weighted_mean(t, wt) - weighted_mean(s, ws)) / pooled if pooled > 0 else 0.0,
                "median_source": weighted_quantile(s, 0.5, ws),
                "median_target": weighted_quantile(t, 0.5, wt),
                "n_source": len(s),
                "n_target": len(t),
            }
        )
    return pd.DataFrame(rows).sort_values("ks_statistic", ascending=False, ignore_index=True)
