# An apparent ethnic difference in PhenoAge calibration is a survey-weighting artefact

**Laura Zuluaga Pineda**

Universidad de los Andes, Bogotá, Colombia

Correspondence: laura.zuluaga0712@gmail.com

---

## Abstract

Clinical ageing clocks are fit on a small number of cohorts and then applied to populations they never saw, so claims that a clock behaves differently in one group than another are common and consequential. Using NHANES 2017-2018, we show that one such claim can be produced and then removed by a single analytical choice. Taking non-Hispanic white adults as the source population PhenoAge was derived on and Hispanic adults as the target, an unweighted analysis finds the clock's mean bias to be 0.95 years more negative in the target group (95% CI −1.59 to −0.31). Applying the survey's examination weights, which exist precisely because minority groups are deliberately oversampled, the same difference is +0.16 years (−0.46 to +0.79) and is no longer distinguishable from zero. The finding that survives weighting is a bias of about −1.7 years shared by *both* groups, consistent with drift since the NHANES III cycle the clock was fit on rather than with any property of either population. Discrimination is nearly identical throughout (Spearman's rho 0.94 and 0.93), so an analysis reporting correlation alone would have missed the shared bias entirely while an unweighted analysis reporting bias would have attributed it to ethnicity. We provide the diagnostics as an open-source Python package, BioShift, in which survey weights and covariate-shift importance weights are the same argument to every estimator.

**Keywords:** ageing clocks, PhenoAge, transportability, calibration, survey weights, NHANES, health equity

---

## 1. Introduction

Biological-age clocks such as PhenoAge [1] summarise routine clinical chemistry into a single number intended to track ageing better than chronological age does. PhenoAge was fit on NHANES III (1988-1994) participants and validated against mortality, and it is now applied widely, including to populations whose ancestry, environment and laboratory practice differ from that derivation sample.

Whether such a model *transports* is usually asked by checking whether it still correlates with the outcome. This is the wrong check. Under covariate shift a model routinely keeps ranking individuals correctly while every value it returns is displaced by a constant [2]. Correlation and the AUC are invariant to exactly that displacement. A clock that reads two years young for everyone in a population will show an undiminished rho and will still mislead every clinical decision taken from its absolute value.

A second, less discussed failure is analytical rather than statistical. Complex surveys such as NHANES oversample minority groups by design so that subgroup estimates are precise enough to be useful. Each respondent therefore stands for a known and very unequal number of people in the population, and the unweighted sample describes neither population. Analyses of NHANES subgroups that ignore the weights are nonetheless common.

Here we combine these two points. We ask whether PhenoAge's calibration differs between the population it was derived on and a population it was not, and we show that the answer depends entirely on whether the survey design is respected. We release the diagnostics as a package so the check is cheap to repeat on other models and other populations.

## 2. Methods

### 2.1 Data

We used NHANES 2017-2018, the most recent cycle with the complete set of PhenoAge inputs released as public-use files requiring no credentials. We merged the demographic file with the standard biochemistry profile, the high-sensitivity CRP file and the complete blood count, and retained participants aged 20 to 84 with all ten clock inputs present, a positive CRP value and a positive examination weight. This gave 1,711 non-Hispanic white adults (`RIDRETH3` = 3), the group corresponding to PhenoAge's derivation sample, which we call the source, and 1,140 Hispanic adults (`RIDRETH3` 1 or 2), which we call the target. Weighted median age was 52 years in the source and 41 in the target.

Biomarkers were converted from the clinical units NHANES reports to the SI units of the original publication: albumin g/dL to g/L, creatinine mg/dL to µmol/L, glucose mg/dL to mmol/L and CRP mg/L to mg/dL.

### 2.2 The clock

We implemented PhenoAge from the coefficients in the supplement of Levine et al. [1], in the closed form

PhenoAge = 141.50225 + ln(−0.00553 ln S) / 0.090165,

where S is the ten-year survival implied by the linear predictor. We use 0.090165, the value in the original supplement, rather than the 0.09165 printed in a subsequent correction, which the author has confirmed to be a typographical error and which at least one widely used package propagates. The two differ systematically: PhenoAge(0.090165) = 1.01647 × PhenoAge(0.09165) − 2.331. Our implementation reproduces the independently computed reference value of 24.38 years for the worked example distributed with the `biolearn` package.

### 2.3 Diagnostics

**Input shift.** For each biomarker we report the two-sample Kolmogorov-Smirnov statistic between source and target and the standardised mean difference in pooled standard deviation units, both computed on the weighted empirical distributions. We do not report a KS p-value for weighted comparisons: the statistic's null distribution depends on the weights and the usual asymptotic formula does not apply.

**Calibration against chronological age.** NHANES public-use files carry no linked mortality follow-up, so we used chronological age as the reference. This is a weaker reference than mortality and a clock is not required to equal chronological age, but it is the right reference for the question asked here, which is comparative: a clock that transports should stand in the same relation to age in both populations. We report the mean bias (PhenoAge minus age), the weighted least-squares slope of PhenoAge on age, and Spearman's rho, each with a percentile bootstrap interval from 4,000 resamples.

**Reweighting.** To ask how much of any gap the measured input shift accounts for, we estimated importance weights by the standard probabilistic-classifier route: a ridge-penalised logistic model separating source from target, taking p/(1−p) per source row, divided by the base rate, mean-normalised and clipped at ten times the mean. These were multiplied by the survey weights. We report Kish's effective sample size alongside, since reweighting is only meaningful where the two populations overlap.

**Measurement error.** Each analyte's analytical coefficient of variation, taken from the NHANES laboratory method manuals, was propagated through the clock by Monte Carlo (2,000 draws of multiplicative Gaussian noise) to give each individual an interval reflecting assay error alone.

### 2.4 Statistical notes and limitations

Intervals are percentile bootstrap intervals that resample rows and carry their weights. This is not a design-based variance: it ignores the stratified cluster structure (`SDMVSTRA`, `SDMVPSU`) and therefore understates the true survey error. Our conclusions are comparative and the direction of this bias is towards narrower intervals, so the finding that the weighted between-group difference is *not* distinguishable from zero is conservative with respect to this limitation; the finding that the unweighted difference *is* distinguishable from zero is not, and should be read as an illustration rather than a survey estimate.

NHANES top-codes age at 80, affecting 242 source and 28 target participants. Because this is unequal between groups we repeated the headline comparison excluding them.

### 2.5 Software and reproducibility

All diagnostics are implemented in BioShift (https://github.com/LauZulu/bioshift), MIT licensed, with 24 unit tests and continuous integration on Python 3.11 to 3.13. Every number and figure in this manuscript is produced by `paper/results.py` in that repository, which downloads NHANES directly from the CDC and writes `paper/results.json`; no value here is entered by hand. No individual-level data is redistributed.

## 3. Results

### 3.1 The inputs shift

Four of the nine biomarkers differ between the populations by more than the conventional threshold of 0.2 standardised mean difference units (Figure 1A, Table 1): MCV (−0.31), creatinine (−0.25), alkaline phosphatase (+0.20) and lymphocyte percentage (+0.19), the last marginally. These are real distributional differences in inputs the clock weights, and they are exactly the circumstance under which a transported model is expected to drift.

**Table 1.** Weighted input shift, source to target, ordered by KS statistic.

| Biomarker | KS | SMD | Median source | Median target |
|---|---|---|---|---|
| Creatinine (µmol/L) | 0.179 | −0.250 | 76.0 | 69.0 |
| MCV (fL) | 0.157 | −0.307 | 89.8 | 88.2 |
| Lymphocyte (%) | 0.112 | +0.190 | 29.6 | 31.1 |
| Alkaline phosphatase (U/L) | 0.107 | +0.202 | 72.0 | 77.0 |
| CRP (mg/dL) | 0.076 | +0.019 | 0.179 | 0.214 |
| RDW (%) | 0.062 | +0.057 | 13.3 | 13.4 |
| Albumin (g/L) | 0.046 | −0.044 | 41.0 | 41.0 |
| WBC (10³/µL) | 0.036 | +0.011 | 7.2 | 7.2 |
| Glucose (mmol/L) | 0.022 | +0.036 | 5.16 | 5.11 |

### 3.2 The clock discriminates equally well in both populations

PhenoAge tracks chronological age closely and almost identically in the two groups (Figure 1B): Spearman's rho 0.938 (0.928 to 0.946) in the source and 0.926 (0.913 to 0.938) in the target, with slopes of 1.068 and 1.053. Any analysis stopping here would conclude that the clock transports.

### 3.3 The apparent calibration gap does not survive weighting

Unweighted, the mean bias is −0.20 years (−0.60 to +0.19) in the source and −1.15 years (−1.63 to −0.63) in the target: a between-group difference of −0.95 years (−1.59 to −0.31), which excludes zero and would ordinarily be reported as evidence that the clock behaves differently in the target population.

With the examination weights applied, the mean bias is −1.81 years (−2.22 to −1.39) in the source and −1.65 years (−2.10 to −1.16) in the target. The difference is +0.16 years (−0.46 to +0.79): the gap is gone, and its sign has reversed (Figure 1C, Table 2).

Excluding the top-coded participants gives a difference of +0.40 years (−0.23 to +1.05), again not distinguishable from zero, with biases of −2.10 and −1.70 years. The conclusion is unchanged.

**Table 2.** Calibration against chronological age.

| Population | Weighting | n | Mean bias (years) | Slope | Spearman rho |
|---|---|---|---|---|---|
| Source | none | 1,711 | −0.20 (−0.60, +0.19) | 1.084 | 0.938 |
| Source | examination | 1,711 | −1.81 (−2.22, −1.39) | 1.068 | 0.938 |
| Target | none | 1,140 | −1.15 (−1.63, −0.63) | 1.058 | 0.929 |
| Target | examination | 1,140 | −1.65 (−2.10, −1.16) | 1.053 | 0.926 |

### 3.4 What survives is a shared bias

Both weighted estimates sit near −1.7 years and their intervals exclude zero. PhenoAge reads systematically young against chronological age in this cycle, in both populations. Since the clock was derived on NHANES III (1988-1994) and applied here to 2017-2018, the natural reading is drift across survey cycles — in assay methods, in the relationship between these biomarkers and mortality, or in both — rather than anything specific to either group. Testing that directly would require running the same comparison across cycles, which we have not done.

### 3.5 Reweighting is inconclusive here

Importance weights matching the source's inputs to the target's gave an effective sample size of 690 of 1,711 rows (40%), and a reweighted source bias of −2.56 years (−3.16 to −1.87). This overshoots the target's −1.65 and its interval is wide. With no gap left to explain after weighting, and with overlap this limited, we report the reweighting as inconclusive rather than as evidence either way. We include it because the effective sample size is the diagnostic that tells you so.

### 3.6 Measurement error sets a floor

Propagating the assay CVs alone gives a median 95% interval width of 4.45 years per person (IQR 4.30 to 4.64). Mean absolute age acceleration in the target population is 5.14 years (4.83 to 5.50). Individual age acceleration of a few years is therefore barely separable from laboratory error, which bears on the use of these clocks as individual-level readouts, whatever their behaviour in aggregate.

## 4. Discussion

The same data supports two opposite claims about whether an ageing clock is fair across populations, depending on whether the survey design is respected. The unweighted analysis produces a clean, plausible, publishable-looking finding — a clock mis-calibrated in a minority population, with the input shift to explain it — and that finding is an artefact of the sampling design. NHANES oversamples Hispanic participants deliberately; the unweighted sample is not a description of either population.

This matters beyond one clock. Claims of differential model performance across ethnic groups carry weight in health-equity discussions and motivate recalibration efforts. An artefactual claim is not a conservative error: it misdirects attention and can justify population-specific adjustments that correct nothing.

The complementary point is methodological. Discrimination and calibration fail independently, and the shared −1.7 year bias we find is invisible to rho, which is essentially identical between groups and close to its ceiling. A transportability check that reports correlation alone cannot detect the one real problem in this analysis.

**Limitations.** Chronological age is a weaker reference than mortality, and the comparison is cross-sectional. Our bootstrap intervals are not design-based (Section 2.4). `RIDRETH3` categories are coarse social categories, not measures of genetic ancestry or of environment. We analysed one cycle, so the drift interpretation in Section 3.4 is a hypothesis we have not tested. Finally, the inconclusive reweighting (Section 3.5) means we cannot say what *would* drive a gap in a population where one survives weighting.

**Conclusion.** Before concluding that a clinical model is biased against a population, apply the survey weights, report calibration separately from discrimination, and check the effective sample size of any reweighting. These are cheap checks. They are implemented in BioShift, and in this case three of them were enough to overturn the headline.

## Data and code availability

NHANES 2017-2018 public-use files: https://wwwn.cdc.gov/nchs/nhanes/. Code, tests and the script regenerating every number and figure: https://github.com/LauZulu/bioshift (MIT).

## Acknowledgements

This work generalises methods developed for an MSc thesis in the BIOMAC group at Universidad de los Andes. No data from that cohort is used here.

## References

[1] Levine ME, Lu AT, Quach A, et al. An epigenetic biomarker of aging for lifespan and healthspan. *Aging* 2018;10(4):573-591.

[2] Quiñonero-Candela J, Sugiyama M, Schwaighofer A, Lawrence ND, eds. *Dataset Shift in Machine Learning*. MIT Press, 2009.

[3] Liu Z, Kuo PL, Horvath S, et al. A new aging measure captures morbidity and mortality risk across diverse subpopulations. *PLoS Medicine* 2018;15(12):e1002718.

[4] Centers for Disease Control and Prevention. National Health and Nutrition Examination Survey: Analytic Guidelines, 2011-2018. National Center for Health Statistics, 2020.

[5] Van Calster B, McLernon DJ, van Smeden M, et al. Calibration: the Achilles heel of predictive analytics. *BMC Medicine* 2019;17:230.

[6] Kish L. *Survey Sampling*. Wiley, 1965.

---

![Figure 1](figure1.png)

**Figure 1.** (A) Standardised mean difference per biomarker, target minus source, weighted; dotted lines mark ±0.2. (B) PhenoAge against chronological age in both populations, with the identity line; the vertical edge at 80 is NHANES age top-coding. (C) Mean bias with 95% bootstrap intervals, unweighted and weighted, by population. The between-group gap visible on the left is absent on the right.
