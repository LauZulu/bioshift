import numpy as np
import pandas as pd
import pytest

from bioshift import classification_calibration, density_ratio, effective_sample_size, feature_shift
from bioshift.calibration import _weighted_auc
from bioshift.weights import weighted_mean, weighted_quantile


def population(n=2000, seed=0, rdw_mean=13.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"rdw": rng.normal(rdw_mean, 0.9, n), "mcv": rng.normal(89, 4, n)})


def test_weighted_mean_and_quantile_match_the_unweighted_versions_when_weights_are_equal():
    x = np.array([1.0, 2.0, 3.0, 10.0])
    assert weighted_mean(x) == pytest.approx(4.0)
    assert weighted_quantile(x, 0.5) == pytest.approx(np.median(x), abs=0.5)


def test_weighted_mean_reproduces_a_known_duplication():
    # Weighting a row by 3 must equal repeating it three times.
    assert weighted_mean([1.0, 5.0], [3.0, 1.0]) == pytest.approx(np.mean([1, 1, 1, 5]))


def test_zero_weight_removes_an_observation():
    assert weighted_mean([1.0, 1000.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_effective_sample_size_is_n_for_equal_weights_and_one_for_a_single_spike():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50.0)
    assert effective_sample_size(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_weights_are_validated():
    with pytest.raises(ValueError, match="one value per observation"):
        weighted_mean([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        weighted_mean([1.0, 2.0], [1.0, -1.0])
    with pytest.raises(ValueError, match="sum to zero"):
        weighted_mean([1.0, 2.0], [0.0, 0.0])


def test_density_ratio_reweights_a_shifted_feature_onto_the_target():
    source, target = population(seed=1), population(seed=2, rdw_mean=14.0)
    w = density_ratio(source, target, columns=["rdw"])
    before = source["rdw"].mean()
    after = weighted_mean(source["rdw"].to_numpy(), w)
    # Reweighting must move the source mean most of the way towards the target's.
    assert abs(after - 14.0) < abs(before - 14.0) / 2


def test_density_ratio_is_near_uniform_when_the_populations_already_match():
    w = density_ratio(population(seed=1), population(seed=2), columns=["rdw", "mcv"])
    assert w.mean() == pytest.approx(1.0, abs=0.01)
    assert effective_sample_size(w) > 0.9 * len(w)


def test_density_ratio_rejects_missing_values_and_empty_columns():
    s = population(100)
    s.loc[0, "rdw"] = np.nan
    with pytest.raises(ValueError, match="complete rows"):
        density_ratio(s, population(100, seed=3), columns=["rdw"])
    with pytest.raises(ValueError, match="no shared numeric columns"):
        density_ratio(pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]}))


def test_feature_shift_weights_change_the_reported_shift():
    source, target = population(seed=1), population(seed=2, rdw_mean=14.0)
    plain = feature_shift(source, target, columns=["rdw"]).iloc[0]
    w = density_ratio(source, target, columns=["rdw"])
    reweighted = feature_shift(source, target, columns=["rdw"], source_weights=w).iloc[0]
    # Once the source is reweighted onto the target, the measured shift must shrink.
    assert abs(reweighted["smd"]) < abs(plain["smd"])
    assert np.isnan(reweighted["ks_pvalue"])  # not defined for a weighted comparison
    assert not np.isnan(plain["ks_pvalue"])


def risk(n=3000, seed=0, offset=0.0):
    """A well-calibrated risk model, optionally shifted off calibration by `offset`."""
    rng = np.random.default_rng(seed)
    p_true = rng.uniform(0.05, 0.95, n)
    y = rng.binomial(1, p_true)
    return np.clip(p_true + offset, 0.001, 0.999), y.astype(float)


def test_classification_calibration_is_clean_on_a_calibrated_model():
    p, y = risk()
    out = classification_calibration(p, y, n_boot=200)
    assert out["ece"]["estimate"] < 0.05
    assert abs(out["calibration_in_the_large"]) < 0.03
    assert out["auc"]["estimate"] > 0.75


def test_an_offset_breaks_calibration_while_leaving_discrimination_intact():
    p, y = risk()
    shifted, _ = risk(offset=0.15)
    clean = classification_calibration(p, y, n_boot=200)
    broken = classification_calibration(shifted, y, n_boot=200)
    # This is the whole point: same ranking, worse probabilities.
    assert broken["auc"]["estimate"] == pytest.approx(clean["auc"]["estimate"], abs=0.01)
    assert broken["ece"]["estimate"] > 5 * clean["ece"]["estimate"]
    assert broken["calibration_in_the_large"] > 0.1


def test_weighted_auc_matches_a_hand_computed_case():
    # Cases 0.9 and 0.4, controls 0.5 and 0.1: concordant 3 of 4 pairs.
    p = np.array([0.9, 0.4, 0.5, 0.1])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    assert _weighted_auc(p, y, np.ones(4)) == pytest.approx(0.75)
    # A tie between a case and a control counts as half.
    assert _weighted_auc(np.array([0.5, 0.5]), np.array([1.0, 0.0]), np.ones(2)) == pytest.approx(0.5)


def test_classification_calibration_curve_sums_back_to_the_data():
    p, y = risk()
    out = classification_calibration(p, y, n_boot=100)
    assert out["curve"]["n"].sum() == out["n"]


def test_classification_calibration_validates_its_inputs():
    p, y = risk(100)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        classification_calibration(p * 2, y)
    with pytest.raises(ValueError, match="binary"):
        classification_calibration(p, y + 2)
    with pytest.raises(ValueError, match="both classes"):
        classification_calibration(p, np.ones_like(y))
