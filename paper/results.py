"""Every number and figure in the manuscript, regenerated from NHANES in one run.

    uv run python paper/results.py

Writes paper/results.json and paper/figure1.png. Nothing in the manuscript is typed by hand:
each value quoted there is read back from the JSON this produces.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

from nhanes import ANALYTICAL_CV, cohort  # noqa: E402

import bioshift as bs  # noqa: E402

OUT = Path(__file__).parent
N_BOOT = 4000
SEED = 0


def bias_difference(src, tgt, cols, ws, wt, n_boot=N_BOOT, seed=SEED) -> dict:
    """Bootstrap the target-minus-source difference in mean bias, resampling each group."""
    ds = bs.phenoage(src[cols]) - src["age"].to_numpy()
    dt = bs.phenoage(tgt[cols]) - tgt["age"].to_numpy()
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for i in range(n_boot):
        a = rng.integers(0, len(ds), len(ds))
        b = rng.integers(0, len(dt), len(dt))
        reps[i] = bs.weighted_mean(dt[b], wt[b]) - bs.weighted_mean(ds[a], ws[a])
    observed = bs.weighted_mean(dt, wt) - bs.weighted_mean(ds, ws)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"estimate": float(observed), "ci_low": float(lo), "ci_high": float(hi)}


def main() -> None:
    df = cohort()
    is_src, is_tgt = df["ethnicity"] == 3, df["ethnicity"].isin([1, 2])
    biomarkers = list(ANALYTICAL_CV)
    cols = biomarkers + ["age"]
    src, tgt = df.loc[is_src, cols], df.loc[is_tgt, cols]
    ws = df.loc[is_src, "survey_weight"].to_numpy()
    wt = df.loc[is_tgt, "survey_weight"].to_numpy()

    results: dict = {
        "cohort": {
            "cycle": "NHANES 2017-2018",
            "n_source": int(len(src)),
            "n_target": int(len(tgt)),
            "age_range": [20, 84],
            "median_age_source": bs.weighted_quantile(src["age"].to_numpy(), 0.5, ws),
            "median_age_target": bs.weighted_quantile(tgt["age"].to_numpy(), 0.5, wt),
        }
    }

    # Table 1: input shift, weighted and unweighted.
    shift = bs.feature_shift(src, tgt, columns=biomarkers, source_weights=ws, target_weights=wt)
    results["shift_weighted"] = shift.to_dict("records")
    results["shift_unweighted"] = bs.feature_shift(src, tgt, columns=biomarkers).to_dict("records")

    # Table 2: calibration, each population, with and without the survey weights.
    calib: dict = {}
    for label, pop, w in (("source", src, ws), ("target", tgt, wt)):
        for kind, weights in (("unweighted", None), ("weighted", w)):
            r = bs.calibration_report(
                bs.phenoage(pop), pop["age"].to_numpy(), weights=weights, n_boot=N_BOOT, seed=SEED
            )
            calib[f"{label}_{kind}"] = r
    results["calibration"] = calib
    results["bias_difference_weighted"] = bias_difference(src, tgt, cols, ws, wt)
    results["bias_difference_unweighted"] = bias_difference(
        src, tgt, cols, np.ones(len(src)), np.ones(len(tgt))
    )

    # Sensitivity: NHANES top-codes age at 80, and unequally between these groups, so those rows
    # carry an age that is a lower bound. Repeat the headline comparison without them.
    keep_src = src["age"] < 80
    keep_tgt = tgt["age"] < 80
    results["top_coding"] = {
        "n_top_coded_source": int((~keep_src).sum()),
        "n_top_coded_target": int((~keep_tgt).sum()),
        "bias_difference_excluding_top_coded": bias_difference(
            src[keep_src], tgt[keep_tgt], cols, ws[keep_src.to_numpy()], wt[keep_tgt.to_numpy()]
        ),
        "calibration_source": bs.calibration_report(
            bs.phenoage(src[keep_src]), src.loc[keep_src, "age"].to_numpy(),
            weights=ws[keep_src.to_numpy()], n_boot=N_BOOT, seed=SEED,
        ),
        "calibration_target": bs.calibration_report(
            bs.phenoage(tgt[keep_tgt]), tgt.loc[keep_tgt, "age"].to_numpy(),
            weights=wt[keep_tgt.to_numpy()], n_boot=N_BOOT, seed=SEED,
        ),
    }

    # Does reweighting the source onto the target reproduce the target's bias?
    ratio = bs.density_ratio(src, tgt, columns=biomarkers)
    combined = ws * ratio
    results["reweighting"] = {
        "effective_sample_size": bs.effective_sample_size(combined),
        "n_rows": int(len(src)),
        "calibration": bs.calibration_report(
            bs.phenoage(src), src["age"].to_numpy(), weights=combined, n_boot=N_BOOT, seed=SEED
        ),
    }

    # Measurement error, from the assay CVs alone.
    width = bs.measurement_interval(bs.phenoage, tgt.head(300), ANALYTICAL_CV, seed=SEED)["width"]
    results["measurement_error"] = {
        "n": 300,
        "median_width_years": float(np.median(width)),
        "iqr_years": [float(np.percentile(width, 25)), float(np.percentile(width, 75))],
        "analytical_cv": ANALYTICAL_CV,
    }

    acceleration = bs.age_acceleration(bs.phenoage(tgt), tgt["age"].to_numpy())
    est, lo, hi = bs.bootstrap_ci(
        lambda x, w: bs.weighted_mean(np.abs(x), w), acceleration, wt, n_boot=N_BOOT, seed=SEED
    )
    results["mean_absolute_acceleration"] = {"estimate": est, "ci_low": lo, "ci_high": hi}

    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    figure(src, tgt, ws, wt, results)
    print(f"wrote {OUT / 'results.json'} and {OUT / 'figure1.png'}")
    print(f"\nweighted bias difference   {fmt(results['bias_difference_weighted'])}")
    print(f"unweighted bias difference {fmt(results['bias_difference_unweighted'])}")


def fmt(d: dict) -> str:
    return f"{d['estimate']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] years"


def figure(src, tgt, ws, wt, results) -> None:
    """Three panels: what shifted, what that did to calibration, and how big the gap is."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    grey, blue, orange = "#444444", "#1f77b4", "#d95f02"

    # Panel A: standardised mean difference per biomarker.
    sh = results["shift_weighted"]
    names = [r["feature"].replace("_", " ") for r in sh][::-1]
    smd = [r["smd"] for r in sh][::-1]
    axes[0].barh(names, smd, color=[orange if abs(v) > 0.2 else grey for v in smd])
    for x in (-0.2, 0.2):
        axes[0].axvline(x, color=grey, ls=":", lw=0.8)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_xlabel("standardised mean difference\n(target - source, pooled SD units)")
    axes[0].set_title("A  Inputs shift between populations", loc="left", fontsize=10)

    # Panel B: predicted against chronological age, with the identity line.
    for pop, colour, label in ((src, blue, "source"), (tgt, orange, "target")):
        axes[1].scatter(pop["age"], bs.phenoage(pop), s=4, alpha=0.25, color=colour, label=label, lw=0)
    lims = [18, 90]
    axes[1].plot(lims, lims, color="black", lw=1, label="identity")
    axes[1].set(xlim=lims, ylim=lims, xlabel="chronological age (years)", ylabel="PhenoAge (years)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].set_title("B  The clock tracks age in both", loc="left", fontsize=10)

    # Panel C: mean bias, unweighted next to weighted.
    labels, est, err, colours = [], [], [], []
    for kind in ("unweighted", "weighted"):
        for pop_label, colour in (("source", blue), ("target", orange)):
            m = results["calibration"][f"{pop_label}_{kind}"]["mean_bias"]
            labels.append(f"{pop_label}\n{kind}")
            est.append(m["estimate"])
            err.append([m["estimate"] - m["ci_low"], m["ci_high"] - m["estimate"]])
            colours.append(colour)
    axes[2].errorbar(
        range(4), est, yerr=np.array(err).T, fmt="o", capsize=4, lw=1.2,
        ecolor=grey, markerfacecolor="white", markeredgewidth=1.4,
    )
    for i, (y, c) in enumerate(zip(est, colours, strict=True)):
        axes[2].plot(i, y, "o", color=c, zorder=3)
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xticks(range(4), labels, fontsize=8)
    axes[2].set_ylabel("mean bias, PhenoAge - age (years)")
    axes[2].set_title("C  The gap is a weighting artefact", loc="left", fontsize=10)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "figure1.png", dpi=200)


if __name__ == "__main__":
    main()
