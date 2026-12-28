"""Which inputs differ between the population a model was built on and the one it is applied to."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def feature_shift(source: pd.DataFrame, target: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Per-feature shift between two populations.

    Returns one row per feature with the two-sample Kolmogorov-Smirnov statistic and p-value
    (any difference in distribution), the standardised mean difference (location, in pooled SD
    units), and the medians. Rows are sorted by KS statistic, largest shift first.
    """
    cols = columns or [c for c in source.columns if c in target.columns and pd.api.types.is_numeric_dtype(source[c])]
    rows = []
    for c in cols:
        s, t = source[c].dropna().to_numpy(float), target[c].dropna().to_numpy(float)
        if len(s) < 2 or len(t) < 2:
            raise ValueError(f"{c}: need at least two non-missing values in each population")
        ks = stats.ks_2samp(s, t)
        pooled = np.sqrt((s.var(ddof=1) + t.var(ddof=1)) / 2)
        smd = (t.mean() - s.mean()) / pooled if pooled > 0 else 0.0
        rows.append(
            {
                "feature": c,
                "ks_statistic": ks.statistic,
                "ks_pvalue": ks.pvalue,
                "smd": smd,
                "median_source": float(np.median(s)),
                "median_target": float(np.median(t)),
                "n_source": len(s),
                "n_target": len(t),
            }
        )
    return pd.DataFrame(rows).sort_values("ks_statistic", ascending=False, ignore_index=True)
