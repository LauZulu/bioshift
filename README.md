# BioShift

**Does a biomedical model still work in a population it was not trained on?**

Most clinical models, including aging clocks, were fit on a few cohorts and are then applied everywhere. BioShift gives the checks you need before trusting one in a new population: which inputs shifted, whether the output is still calibrated (not just correctly ranked), and how wide one person's estimate is once laboratory error is taken into account.

```python
import bioshift as bs

shift = bs.feature_shift(reference_df, local_df)        # KS statistic and standardised mean difference per biomarker
age = bs.phenoage(local_df)                              # PhenoAge, constants tied to Levine et al. (2018)
report = bs.calibration_report(predicted, reference)     # bias, slope and Spearman rho, each with a bootstrap CI
interval = bs.measurement_interval(bs.phenoage, local_df, {"rdw": 0.03, "albumin": 0.02})
```

## Why these four checks

- **Shift.** A model is only as transportable as its inputs. At high altitude, for example, erythroid markers such as RDW and MCV move for physiological reasons, and a clock that weights them reads adaptation as ageing.
- **Calibration, separately from ranking.** Under covariate shift a model often keeps ranking people correctly while every value is off by a constant. Reporting Spearman's rho alone hides this, so BioShift reports bias and slope next to it.
- **Measurement error, per person.** Two laboratories can measure the same sample differently. `measurement_interval` propagates each analyte's analytical CV through the model by Monte Carlo and returns an interval for every individual.
- **Constants with sources.** `phenoage` uses the coefficients and the 0.090165 constant from the original supplement (the 0.09165 in a published correction is a typo), in a closed form that does not overflow or cap high-risk profiles.

## Install and test

```bash
uv sync
uv run pytest
```

## Status

Version 0.1, research software. The methods generalise those developed for an MSc thesis on transporting PhenoAge to a high-altitude Colombian cohort; no data from that cohort is included. Not for clinical use.
