# Uncertainty from fixed predictions

The maintained uncertainty code computes test-cohort uncertainty conditional on
fixed trained models. It does not measure training-seed variance, uncertainty
across hospitals, or confidence intervals for pooled generalization gaps.

## Available historical intervals

`analysis_outputs/reviewer_revision/uncertainty_historical_intervals.csv` restores
450 archived AUROC interval rows: 25 cells × six metrics × three architectures
(ECG-FM, InceptionTime, Transformer). These include per-class intervals and macro
AUROC. No archived ResNet1D intervals were recovered. AP intervals are absent.

These are **historical recording-bootstrap intervals**, not recomputed patient
intervals. The restoration validates all cell keys, interval bounds, replicate
counts, and archived point metrics/record counts against the canonical consensus
reference. Counts and prevalence are joined from frozen test manifests. Matching
metrics and counts do not prove identical record membership; the original historical draw identities have not been recovered. The initial
active run-directory audit found only smoke predictions, which were excluded.
A subsequent targeted Drive recovery supplied six original prediction cells;
their new patient intervals are reported separately below.

The retained input summaries and SHA-256 provenance are provided so restoration
can be repeated from a clone:

```bash
python -m src.evaluation.restore_historical_uncertainty \
  --archive-root analysis_outputs/reviewer_revision/uncertainty_sources
```

The JSON status receipt lists partial coverage and blockers. Archived point
summaries are consistency evidence, not substitutes for the missing raw scores.
The historical restore does not recompute patient, paired, or AP intervals.
The targeted recovery below now provides a partial patient-aware analysis,
including one ResNet cell. Remaining original predictions are still needed for
complete matrix coverage. Recovery or inference from verified original
checkpoints can enable those steps without retraining.

## Recomputed intervals from six recovered original prediction cells

`analysis_outputs/reviewer_revision/uncertainty_recomputed_intervals.csv` reports
new 1000-replicate patient-cluster percentile intervals for all five ECG-FM
source-to-MIMIC cells and the ResNet1D CPSC2018-to-CODE cell. Each cell has
AUROC/AP for five endpoints and fixed-endpoint macro AUROC/AP (72 rows total).
The seed is 42; identical sorted target cohorts reuse patient draws across source
models. Both outcomes must be present for class metrics; a missing class makes
the fixed-set macro undefined for that draw, with valid/invalid counts reported.

All six prediction files have exactly the frozen test record-ID sets and all
five target label columns match. Recomputed per-class and macro AUROCs agree
with the canonical saved reference within 1.2e-16 (floating point roundoff).
Each MIMIC cell has 5000 records from 2327 patients; CODE has 5000 records from
4867 patients. These are conditional intervals for the original fixed models,
not training-seed uncertainty or an independent checkpoint-identity audit.

`uncertainty_recomputed_audit.json` records provider file IDs/URLs, hashes, record
and patient counts, and metric differences. Raw predictions and transfer receipts
remain in ignored `output/reviewer_revision/original_predictions/`; no record IDs,
patient identifiers, or per-record scores are included in committed summaries.
After authorized recovery to that layout, reproduce with:

```bash
python scripts/recompute_recovered_uncertainty.py --replicates 1000 --seed 42
```

The coverage is six of 100 matrix cells. Historical recording intervals remain
separate and must not be relabeled as the new patient intervals. Full uncertainty
coverage, original historical draw verification, paired architecture comparisons,
and generalization-gap intervals are unfinished.

## Compute new intervals after recovering verified predictions

Each prediction CSV needs unique `record_id` values and matched binary
`target_LABEL` / finite `[0,1]` `probability_LABEL` columns. Current utilities
require fully observed endpoints and reject missing labels; do not turn
unobserved labels into negatives. Use the same prespecified label set throughout.

For genuine patient identifiers, provide an independently verified manifest
containing `record_id`, `subject_id`, and `split`. Predictions must match test
records in this manifest; patient IDs spanning splits are rejected. A patient
bootstrap samples patients with replacement and includes every recording of each
sampled patient, preserving multiplicities. It need not preserve recording count.

```bash
python -m src.evaluation.prediction_uncertainty \
  --predictions /path/to/verified/test_predictions.csv \
  --patient-manifest data/week2/mimic_iv_week2.csv \
  --replicates 1000 --seed 42 \
  --output output/uncertainty/mimic_cell.csv
```

PTB-XL, MIMIC and CODE manifests are documented as patient-aware; establish the
actual original artifact provenance before use. CPSC2018 and Georgia manifests
currently contain recording-level surrogate IDs. **Do not pass those surrogate
IDs as patient IDs.** When genuine IDs are unavailable, explicitly choose the
recording fallback and report unresolved within-patient dependence:

```bash
python -m src.evaluation.prediction_uncertainty \
  --predictions /path/to/verified/georgia_predictions.csv \
  --allow-record-bootstrap \
  --output output/uncertainty/georgia_cell.csv
```

Each output reports AUROC and AP, fixed-set macro versions, point estimate,
positive/negative counts, prevalence, resampling unit, requested/valid/invalid
draw counts, and percentile 95% bounds. A draw missing either outcome makes that
class's AUROC and AP undefined under the declared policy. Macro metrics are
undefined if any prespecified class is undefined; the utility never silently
averages a smaller endpoint set. All originally undefined metrics remain visible.
Intervals based on few valid draws need qualification rather than silent use.

## Paired model comparisons

Add `--paired-predictions /path/to/other_predictions.csv` to the single-cell
command. Output is left model minus right model. Record cohorts must match
exactly; the utility aligns record order and rejects differing targets or patient
membership. Both models receive identical patient/record bootstrap draws. This
supports same-target comparisons of fixed predictions without treating the two
sets of predictions as independent samples.

This command does not compute cross-target or source-diagonal gap intervals.
Those require reuse of source-diagonal draws and a declared dependence-aware
aggregation. Neither per-cell intervals nor cell-level resampling should be
presented as confidence intervals for aggregate gaps.

## Integration with the matrix analysis

`src.evaluation.week3_analysis` accepts repeated `--patient-manifest DATASET=CSV`
arguments. Pass verified patient manifests for the sources with genuine IDs and
`--allow-record-bootstrap` to permit explicit fallback for remaining targets.
It sorts predictions by record ID, validates consistent target cohorts/labels
across fits, and reuses target bootstrap draws across sources and architectures.
A recording count alone is insufficient to establish matching cohorts.

```bash
python -m src.evaluation.week3_analysis \
  --matrix resnet1d=/path/to/resnet1d_five_label_matrix_long.csv \
  --expected-architectures resnet1d \
  --shift-table results/shift_metadata/shift_vectors.csv \
  --patient-manifest ptbxl=data/week2/ptbxl_week2.csv \
  --patient-manifest mimic_iv=data/week2/mimic_iv_week2.csv \
  --patient-manifest code_ii=data/week2/code_ii_week2.csv \
  --allow-record-bootstrap \
  --output-dir output/uncertainty/matrix
```

Use `--bootstrap-replicates 0` for a table-only analysis without predictions.
Patient IDs are never inferred as genuine from a column name. Training remains a
separate stage; none of these commands trains or fine-tunes a model.
