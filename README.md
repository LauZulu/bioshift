# BioShift

[![ci](https://github.com/LauZulu/bioshift/actions/workflows/ci.yml/badge.svg)](https://github.com/LauZulu/bioshift/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://github.com/LauZulu/bioshift)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Does a biomedical model still work in a population it was not trained on?**

Most clinical models, including aging clocks, were fit on a few cohorts and are then applied everywhere. BioShift gives the checks you need before trusting one in a new population: which inputs shifted, whether the output is still calibrated (not just correctly ranked), how much of the gap the shift explains, and how wide one person's estimate is once laboratory error is taken into account.

```python
import bioshift as bs

shift = bs.feature_shift(reference_df, local_df)          # KS statistic and SMD per biomarker
age = bs.phenoage(local_df)                               # PhenoAge, constants tied to Levine et al. (2018)
report = bs.calibration_report(predicted, reference)      # bias, slope and Spearman rho, each with a bootstrap CI
risk = bs.classification_calibration(probability, event)  # AUC, Brier, ECE and the calibration curve
interval = bs.measurement_interval(bs.phenoage, local_df, {"rdw": 0.03, "albumin": 0.02})
```

## Why these checks

- **Shift.** A model is only as transportable as its inputs. At high altitude, for example, erythroid markers such as RDW and MCV move for physiological reasons, and a clock that weights them reads adaptation as ageing.
- **Calibration, separately from ranking.** Under covariate shift a model often keeps ranking people correctly while every value is off by a constant. Reporting Spearman's rho or the AUC alone hides this, so BioShift reports bias and slope, or Brier and ECE, next to them.
- **Measurement error, per person.** Two laboratories can measure the same sample differently. `measurement_interval` propagates each analyte's analytical CV through the model by Monte Carlo and returns an interval for every individual.
- **Constants with sources.** `phenoage` uses the coefficients and the 0.090165 constant from the original supplement (the 0.09165 in a published correction is a typo), in a closed form that does not overflow or cap high-risk profiles.

## Weights

Every estimator takes a `weights` argument, because two different things arrive as weights and are then handled identically:

- **Survey weights.** NHANES and similar surveys oversample some groups on purpose, so each respondent stands for a known number of others. Ignoring them describes the sample, not the population — see the example below for how much that can change a conclusion.
- **Importance weights.** `density_ratio(source, target)` estimates weights that make the source population's inputs resemble the target's, which asks how much of a performance gap the measured shift accounts for. Always read `effective_sample_size` next to it: reweighting only works where the two populations overlap.

## Worked example

`examples/nhanes.py` runs every check on NHANES 2017-2018, which is public and needs no credentials, taking non-Hispanic white adults (PhenoAge's own training population) as the source and Hispanic adults as the target:

```bash
uv run python examples/nhanes.py
```

It downloads about 20 MB on first run and caches it. The result is a worked illustration of why the weights matter. Unweighted, the clock's mean bias looks far worse on the target population (−1.15 years) than on the source (−0.20). With the examination weights applied, that gap is +0.16 years [−0.46, +0.79] and no longer distinguishable from zero. What survives is a bias of about −1.7 years in *both* groups, consistent with drift since the NHANES III cycle the clock was fit on rather than with anything about either population.

## Install

```bash
uv sync
uv run pytest
```

## Status

Version 0.2, research software. The methods generalise those developed for an MSc thesis on transporting PhenoAge to a high-altitude Colombian cohort; no data from that cohort is included. Not for clinical use.

The NHANES example bootstraps its intervals, which ignores the survey's stratified cluster design and so understates the true variance. For survey inference, use the design-based variance from a package such as `samplics` or R's `survey`.
