# Dataset shift-vector method

The committed `shift_vectors.csv` contains the 20 ordered off-diagonal pairs among PTB-XL, MIMIC-IV-ECG, CPSC2018, Georgia 12-Lead, and CODE-15%.

## Population shift (PS)

Age is represented by the shared bins `0-44`, `45-74`, and `75+`; sex is represented as `female` and `male`. Unknown age/sex counts are retained in the source table for auditability but excluded from the demographic probability distributions. Each non-missing category receives a Jeffreys pseudocount of 0.5 before normalization.

For ordered pair `i -> j`, the demographic divergence is

`D_demo(i || j) = D_KL(age_i || age_j) + D_KL(sex_i || sex_j)`.

Adding the marginal KL values is the KL divergence of the age/sex product-of-marginals model. This is used because the published MIMIC aggregate provides marginal age and sex counts but not their joint cross-tabulation. Natural logarithms are used, so values are in nats.

`PS = 1` when `D_demo > 0.10 nats`. The 0.10-nat threshold was fixed without using model AUROC results. It is intentionally above tiny sampling fluctuations in these large cohorts while still identifying a material demographic distribution change. Because KL is directed, `PS(i -> j)` can differ from `PS(j -> i)`.

## Device shift (DS)

`DS = 1` when the distributed sampling rate differs or when both hardware families are documented and differ. Unknown hardware is not treated as proof of a difference. With the currently documented metadata, all CODE-15% comparisons have `DS = 1` because CODE-15% is distributed at 400 Hz while the other four datasets are at 500 Hz; other pairs have `DS = 0`.

## Label shift (LS)

`LS = 1` when the raw coding convention differs. The conventions used here are SCP-ECG (PTB-XL), machine-report text (MIMIC-IV-ECG), the custom CPSC 9-class schema, SNOMED-CT (Georgia), and CODE custom binary labels. Therefore every off-diagonal pair has `LS = 1`, even though preprocessing later maps all sources into the same five benchmark targets.

Here, LS denotes a **raw annotation-schema difference**, not the statistical
definition of label-prevalence shift and not a measured amount of label noise.

## Estimability and dependence

These indicators describe the included transfers. They do not identify separate
causes or fixed shares of the generalization gap. In particular:

- LS is constant over all 20 external pairs and is therefore inseparable from an
  intercept in a regression of external gaps.
- DS exactly equals whether CODE-15% is the source or target. On the external
  design it is the sum of the CODE source and CODE target indicators, so it adds
  no rank after source and target fixed effects. It cannot isolate hardware from
  CODE-specific cohort, annotation or preprocessing differences.
- With an intercept and four source plus four target indicators, the design has
  rank 9. Adding PS, DS and LS gives 12 columns but rank 10. Only PS adds rank;
  this algebraic fact does not establish a causal demographic effect or adequate
  statistical power. PS also depends on the demographic cohort limitations below.
- The four architectures reuse the same 20 ordered dataset pairs. Within each
  architecture, four external gaps share a trained source model and its source
  diagonal, and four source models are scored on each target test cohort.
  The resulting 80 external model cells are not 80 independent dataset draws.

Report observed group means, dataset composition and spread descriptively. The
spread across these dependent cells is not a confidence interval. An ordinary
one-way ANOVA over the cells ignores their shared structure, and a nonsignificant
result does not establish that population, device or annotation differences have
no effect. A mixed-effects model does not resolve constant or confounded
covariates, and variance estimates from five datasets would require substantial
qualification. The optional weighted composite score is a declared sensitivity
convention, not an estimate of causal attribution.

Reproduce the no-training design audit and descriptive group table with:

```bash
python -m src.evaluation.shift_estimability \
  --output-dir analysis_outputs/reviewer_revision
```

The outputs are `shift_estimability.json`, `shift_descriptive_groups.csv`, and
`shift_dependent_cells.csv`. They use the committed consensus five-class results
and retain negative gaps. No effect model is fitted. The exact original ANOVA
procedure has not been established from retained code, so this audit does not
substitute a reconstructed F statistic or p-value for the publication discrepancy.

## Data provenance and limitation

PTB-XL, CPSC2018, Georgia, and CODE-15% counts were calculated from record-level public metadata. MIMIC counts come from the published full-cohort table covering 800,034 ECGs because the linked age/sex file is credentialed. They do **not** describe the current 50,000-record benchmark manifest exactly. Recompute the MIMIC row from the selected `study_id` values after credentialed MIMIC-IV-ECG-Ext-ICD metadata is available.

Rebuild the pair table with:

```bash
python3 -m src.evaluation.shift_vectors \
  --demographics data/shift_metadata/demographic_counts.csv \
  --output results/shift_metadata/shift_vectors.csv
```
