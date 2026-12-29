"""Transporting PhenoAge between two NHANES subpopulations.

PhenoAge was fit on NHANES III non-Hispanic white and black adults and is now applied to
populations it never saw. This example uses NHANES 2017-2018, which is public and needs no
credentials, to ask the question BioShift is built for: taking non-Hispanic white adults as the
source and Hispanic adults as the target, which biomarkers shift, and does the clock stay
calibrated once they do?

Nothing here is a claim about ageing in either group. NHANES is a complex survey and this
example ignores its weights, so it shows how to run the diagnostics, not what is true of a
population. It downloads about 20 MB on first run and caches it in examples/.nhanes_cache/.

    uv run python examples/nhanes.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import bioshift as bs

CACHE = Path(__file__).parent / ".nhanes_cache"
BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"

# NHANES file -> the columns we need from it.
FILES = {
    "DEMO_J": ["SEQN", "RIDAGEYR", "RIDRETH3", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"],
    "BIOPRO_J": ["SEQN", "LBXSAL", "LBXSCR", "LBXSGL", "LBXSAPSI"],
    "HSCRP_J": ["SEQN", "LBXHSCRP"],
    "CBC_J": ["SEQN", "LBXLYPCT", "LBXMCVSI", "LBXRDW", "LBXWBCSI"],
}

# NHANES reports these in clinical US units; PhenoAge expects the SI units of Levine et al.
TO_PHENOAGE = {
    "RIDAGEYR": ("age", 1.0),
    "LBXSAL": ("albumin", 10.0),  # g/dL -> g/L
    "LBXSCR": ("creatinine", 88.4),  # mg/dL -> umol/L
    "LBXSGL": ("glucose", 1 / 18.016),  # mg/dL -> mmol/L
    "LBXHSCRP": ("crp", 0.1),  # mg/L -> mg/dL
    "LBXLYPCT": ("lymphocyte_pct", 1.0),
    "LBXMCVSI": ("mcv", 1.0),
    "LBXRDW": ("rdw", 1.0),
    "LBXSAPSI": ("alkaline_phosphatase", 1.0),
    "LBXWBCSI": ("wbc", 1.0),
}

# Analytical coefficients of variation from the NHANES 2017-2018 laboratory method manuals,
# used to propagate each assay's measurement error through the clock.
ANALYTICAL_CV = {
    "albumin": 0.02,
    "creatinine": 0.03,
    "glucose": 0.02,
    "crp": 0.05,
    "lymphocyte_pct": 0.03,
    "mcv": 0.01,
    "rdw": 0.02,
    "alkaline_phosphatase": 0.03,
    "wbc": 0.02,
}


def fetch(name: str) -> pd.DataFrame:
    """Download one NHANES transport file, caching it next to this script."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{name}.xpt"
    if not path.exists():
        request = urllib.request.Request(f"{BASE}/{name}.xpt", headers={"User-Agent": "bioshift-example"})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    return pd.read_sas(path, format="xport")[FILES[name]]


def cohort() -> pd.DataFrame:
    """Adults 20-84 with a complete set of the ten PhenoAge inputs, in the clock's units."""
    merged = fetch("DEMO_J")
    for name in list(FILES)[1:]:
        merged = merged.merge(fetch(name), on="SEQN", how="inner")

    out = pd.DataFrame(
        {
            "seqn": merged["SEQN"].astype(int),
            "ethnicity": merged["RIDRETH3"],
            # WTMEC2YR is the examination weight, the right one whenever laboratory data is used.
            "survey_weight": merged["WTMEC2YR"],
        }
    )
    for nhanes_col, (name, factor) in TO_PHENOAGE.items():
        out[name] = merged[nhanes_col] * factor

    out = out[out["age"].between(20, 84) & (out["crp"] > 0) & (out["survey_weight"] > 0)]
    return out.dropna(subset=list(ANALYTICAL_CV) + ["age"]).reset_index(drop=True)


def report_calibration(label: str, pop: pd.DataFrame, weights=None) -> dict:
    """Print one calibration line and return the report."""
    report = bs.calibration_report(bs.phenoage(pop), pop["age"].to_numpy(), weights=weights)
    parts = [
        f"{k.replace('_', ' ')} {m['estimate']:+.3f} [{m['ci_low']:+.3f}, {m['ci_high']:+.3f}]"
        for k, m in ((k, report[k]) for k in ("mean_bias", "slope", "spearman_rho"))
    ]
    print(f"   {label:24s} n={report['n']:5d}  " + "  ".join(parts))
    return report


def main() -> None:
    df = cohort()
    # RIDRETH3: 3 = non-Hispanic white (PhenoAge's own training population), 1 and 2 = Hispanic.
    is_source = df["ethnicity"] == 3
    is_target = df["ethnicity"].isin([1, 2])
    biomarkers = [c for c in ANALYTICAL_CV]
    keep = biomarkers + ["age"]
    source, target = df.loc[is_source, keep], df.loc[is_target, keep]
    w_source = df.loc[is_source, "survey_weight"].to_numpy()
    w_target = df.loc[is_target, "survey_weight"].to_numpy()
    print(f"NHANES 2017-2018: {len(source)} non-Hispanic white (source), {len(target)} Hispanic (target)")
    print("Survey weights (WTMEC2YR) are applied throughout; variance is bootstrapped, which\n"
          "ignores the stratified cluster design and so understates the true survey error.\n")

    print("1. Which inputs shifted between the two populations")
    shift = bs.feature_shift(
        source, target, columns=biomarkers, source_weights=w_source, target_weights=w_target
    )
    print(shift.drop(columns=["n_source", "n_target", "ks_pvalue"]).to_string(index=False, float_format="%.4f"))
    print("\n   Largest shifts first. |SMD| above 0.2 is the usual threshold for a difference that\n"
          "   matters. No p-value: under weighting the KS null distribution no longer applies.\n")

    print("2. Is the clock still calibrated on the target population")
    # With no mortality follow-up here, chronological age is the reference: a transportable clock
    # should track it with slope near 1 and no systematic offset in either population.
    report_calibration("source", source, w_source)
    report_calibration("target", target, w_target)
    print("\n   Slope and rho answer 'does it rank people correctly?'; mean bias answers 'are the\n"
          "   values right?'. Reporting rho alone would hide an offset that applies to everyone.\n")

    print("3. Does reweighting the source onto the target explain the gap")
    # If the difference in bias were driven only by the shifted biomarkers, reweighting the source
    # to match the target's biomarker distribution should reproduce the target's bias.
    ratio = bs.density_ratio(source, target, columns=biomarkers)
    combined = w_source * ratio
    ess = bs.effective_sample_size(combined)
    print(f"   importance weights: ESS {ess:.0f} of {len(source)} rows ({100 * ess / len(source):.0f}%)")
    report_calibration("source reweighted", source, combined)
    print("\n   A reweighted source bias that lands on the target's says the shift in these ten\n"
          "   inputs accounts for the gap; one that stays put says something else drives it.\n")

    print("4. How wide is one person's estimate once laboratory error is accounted for")
    width = bs.measurement_interval(bs.phenoage, target.head(300), ANALYTICAL_CV, seed=0)["width"]
    print(f"   95% interval width from assay CVs alone: median {np.median(width):.2f} years, "
          f"IQR {np.percentile(width, 25):.2f}-{np.percentile(width, 75):.2f}")
    print("   Any age acceleration smaller than this is within measurement error.\n")

    print("5. Age acceleration, as a residual on the target population")
    acceleration = bs.age_acceleration(bs.phenoage(target), target["age"].to_numpy())
    estimate, low, high = bs.bootstrap_ci(
        lambda x, w: bs.weighted_mean(np.abs(x), w), acceleration, w_target, seed=0
    )
    print(f"   mean |acceleration| {estimate:.2f} years [{low:.2f}, {high:.2f}]")
    print("   Compare this against the measurement-error width above before reading anything into it.")


if __name__ == "__main__":
    main()
