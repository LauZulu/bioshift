import numpy as np
import pandas as pd
import pytest

from bioshift import age_acceleration, bootstrap_ci, calibration_report, feature_shift, measurement_interval, phenoage
from bioshift.clocks import DIVISOR, GAMMA, PHENOAGE_COEFFICIENTS

EXAMPLE = {  # bio-learn/biolearn#220: 24.38 years with the paper's coefficients
    "age": 35, "albumin": 46, "creatinine": 80, "glucose": 4.9, "crp": 0.08, "lymphocyte_pct": 33,
    "mcv": 89, "rdw": 12.4, "alkaline_phosphatase": 62, "wbc": 5.6,
}


def cohort(n=400, seed=0, rdw_shift=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.uniform(20, 80, n), "albumin": rng.normal(44, 3, n), "creatinine": rng.normal(80, 15, n),
        "glucose": rng.normal(5.2, 0.6, n), "crp": rng.lognormal(-2, 0.8, n), "lymphocyte_pct": rng.normal(30, 7, n),
        "mcv": rng.normal(89, 4, n), "rdw": rng.normal(13, 0.9, n) + rdw_shift,
        "alkaline_phosphatase": rng.normal(70, 18, n), "wbc": rng.normal(6.5, 1.5, n),
    })


def test_phenoage_matches_the_independent_biolearn_example():
    assert phenoage(pd.DataFrame([EXAMPLE]))[0] == pytest.approx(24.38, abs=0.005)


def test_closed_form_equals_the_published_two_step_formula():
    df = cohort(200)
    c = PHENOAGE_COEFFICIENTS
    xb = c["intercept"] + sum(c[k] * (np.log(df[k]) if k == "crp" else df[k]) for k in c if k != "intercept")
    m = 1 - np.exp(-np.exp(xb) * (np.exp(120 * GAMMA) - 1) / GAMMA)
    two_step = 141.50225 + np.log(-0.00553 * np.log(1 - m)) / DIVISOR
    np.testing.assert_allclose(phenoage(df), two_step, atol=1e-9)


def test_high_risk_profiles_are_finite_and_not_capped():
    sick = {"age": 95, "albumin": 25, "crp": 10, "glucose": 20, "rdw": 22, "creatinine": 400}
    risky = pd.DataFrame([{**EXAMPLE, **sick}])
    value = phenoage(risky)[0]
    assert np.isfinite(value) and value > 115


def test_phenoage_rejects_non_positive_crp_and_missing_columns():
    with pytest.raises(ValueError, match="crp"):
        phenoage(pd.DataFrame([{**EXAMPLE, "crp": 0}]))
    with pytest.raises(ValueError, match="missing"):
        phenoage(pd.DataFrame([{k: v for k, v in EXAMPLE.items() if k != "rdw"}]))


def test_age_acceleration_is_a_residual():
    df = cohort(500)
    acc = age_acceleration(phenoage(df), df["age"])
    assert abs(acc.mean()) < 1e-9 and abs(np.corrcoef(acc, df["age"])[0, 1]) < 1e-9


def test_feature_shift_finds_the_shifted_biomarker_first():
    out = feature_shift(cohort(seed=1), cohort(seed=2, rdw_shift=1.0))
    assert out.loc[0, "feature"] == "rdw"
    assert out.loc[0, "smd"] > 0.8 and out.loc[0, "ks_pvalue"] < 1e-6


def test_feature_shift_is_quiet_when_nothing_changed():
    out = feature_shift(cohort(seed=1), cohort(seed=2)).set_index("feature")
    assert out["smd"].abs().max() < 0.25


def test_calibration_separates_bias_from_ranking():
    rng = np.random.default_rng(3)
    truth = rng.uniform(20, 80, 300)
    rep = calibration_report(truth + 5 + rng.normal(0, 1, 300), truth, n_boot=300)
    assert rep["mean_bias"]["ci_low"] > 4 and rep["mean_bias"]["ci_high"] < 6
    assert rep["spearman_rho"]["estimate"] > 0.99
    assert rep["slope"]["ci_low"] < 1 < rep["slope"]["ci_high"]


def test_measurement_interval_grows_with_laboratory_error():
    df = cohort(50)
    none = measurement_interval(phenoage, df, {"rdw": 0.0}, n_draws=200)
    some = measurement_interval(phenoage, df, {"rdw": 0.03, "albumin": 0.02}, n_draws=200)
    assert np.allclose(none["width"], 0) and (some["width"] > 0).all()
    with pytest.raises(ValueError, match="not in data"):
        measurement_interval(phenoage, df, {"ferritin": 0.05})


def test_bootstrap_ci_covers_the_mean_and_checks_lengths():
    x = np.random.default_rng(4).normal(10, 2, 400)
    est, lo, hi = bootstrap_ci(np.mean, x, n_boot=500)
    assert lo < 10 < hi and lo < est < hi
    with pytest.raises(ValueError):
        bootstrap_ci(lambda a, b: 0.0, x, x[:10])
