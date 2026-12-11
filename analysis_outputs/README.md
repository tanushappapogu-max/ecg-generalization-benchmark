# Saved benchmark analyses

These folders contain aggregate results and audit reports. They let you inspect
the reported experiments without downloading waveforms. Per-record predictions
are access-dependent run artifacts. Six targeted original cells have now been
recovered and reconciled; this is partial coverage, not a full release of every
publication prediction. See the [artifact audit](../docs/artifact_provenance.md).

## Which files to use

| Folder | Contents | What was run |
| --- | --- | --- |
| `reviewer_posthoc_mapping/` | Four endpoint definitions, all four models, all 25 source-target cells per model | Rescoring fixed five-label predictions |
| `reviewer_posthoc_binary/` | Binary scores derived from five-label probabilities and their gap summaries | Post-hoc aggregation; no binary retraining |
| `pi_revision/` | Split prevalence, acquisition metadata, directional gap comparisons, and revision status | Descriptive audits of saved results and manifests |
| `prevalence_calibration/` | Observed and source-prevalence-weighted AP, calibration-in-the-large error, and Brier score | Rescoring fixed predictions with manifest/reference checks |
| `reviewer_revision/` | Metric provenance, endpoint decomposition, and shift-design audits | New analyses of retained aggregate tables; no model training |

For the main five-label benchmark, select `mapping_variant ==
"consensus_five_class"` from
[`reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv`](reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv).
That subset has 100 cells: four architectures × five sources × five targets.
The other variants change the endpoint definition and should not be pooled
with the main benchmark.

For example, reproduce the README's cross-dataset mean AUROCs:

```bash
python - <<'PY'
import pandas as pd

results = pd.read_csv(
    "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv"
)
baseline = results[results["mapping_variant"].eq("consensus_five_class")]
external = baseline[baseline["source_dataset"].ne(baseline["target_dataset"])]
print(external.groupby("architecture")["macro_auroc"].mean().sort_values(ascending=False))
PY
```

This produces an observed ordering of saved runs. It does not establish that
ResNet1D consistently outperforms InceptionTime across independent training
seeds. ECG-FM belongs to a separate pretraining-exposure case study.

## Metric provenance and matched endpoint comparison

Rebuild the revision summaries without waveforms or model weights:

```bash
python scripts/reviewer_metrics.py
```

Outputs in `reviewer_revision/metrics/` include the per-model summary, model-set
endpoint summary, cell/source endpoint decomposition, record counts and an audit
JSON. The consensus external AUROC of 0.9024 averages all four model means;
0.9238 is ResNet1D's external mean. The primary binary comparison uses the same
retained records for the five-label and collapsed endpoints:

| Model set | Five-label external AUROC | Binary external AUROC | Matched five-label gap | Binary gap | Relative reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| From scratch | 0.930714 | 0.938838 | 0.040620 | 0.026375 | 35.1% |
| ECG-FM | 0.911421 | 0.905900 | 0.073910 | 0.072590 | 1.8% |
| All four | 0.925891 | 0.930604 | 0.048943 | 0.037929 | 22.5% |

The binary endpoint retains records with at least one benchmark label and uses
the maximum of the four abnormal-class probabilities as its primary score.
Its negative group is a normal proxy among retained records, not proof of the
absence of all other ECG pathology. No binary model was trained for this result.

The archived `reviewer_posthoc_binary/posthoc_binary_summary.csv` also contains
`absolute_gap_reduction` and `percent_gap_reduction` against an **all-record**
five-label gap. Those are historical unmatched-cohort sensitivity values, not
the matched 22.5% estimand. Prefer the explicitly named matched fields from the
revision report; do not combine the two denominators. Future post-hoc generator
outputs identify matched and unmatched comparisons separately. Archived cell
bootstrap intervals do not account for the shared source models and test
cohorts and should not be presented as valid independent-cell inference.

The all-model pair mean improves for 10 of 20 directions and worsens for 10.
Every MIMIC-source pair mean improves, while every CPSC2018-source and
Georgia-source pair mean worsens. The decomposition reports source-diagonal
and external changes separately; these patterns alone do not identify their
clinical or acquisition causes. A reduced gap can result from a lower source
diagonal, so external AUROC must be inspected alongside it.

For the all-four summary, the absolute gap reduction of 0.011014 comprises a
source-diagonal decrease of 0.006301 and an external increase of 0.004713. For
ECG-FM, its 0.001320 gap reduction comprises a source-diagonal decrease of
0.006841 and an external decrease of 0.005521. This is an arithmetic
decomposition of a changed endpoint, not a causal account of improved transfer.

The frozen-manifest audit also shows different retained fractions and
coannotations in the five test cohorts:

| Dataset | Test records | Binary eligible | Normal plus benchmark abnormal |
| --- | ---: | ---: | ---: |
| PTB-XL | 2,198 | 1,267 | 5 |
| CPSC2018 | 688 | 496 | 0 |
| Georgia | 1,034 | 403 | 0 |
| MIMIC-IV-ECG | 5,000 | 4,732 | 875 |
| CODE-15% | 5,000 | 2,321 | 0 |

See [endpoint cohort audit](reviewer_revision/data_audit_endpoints.csv). These
are metadata facts about benchmark labels, not an adjudication that annotations
are clinically contradictory. They motivate checking case mix and definitions;
they do not prove why one source's gap changes. Matching records within each
endpoint comparison does not equalize case mix across datasets.

## Statistical scope

Shift indicators are descriptive. Label-schema coding is constant across the
20 external pairs; device coding marks CODE-15% comparisons. Repeated
architecture results share source fits and target cohorts. An omnibus ANOVA,
a composite weighting convention, or an unqualified mixed model does not
identify separate causal population, device or label effects in this design.
See [shift methodology](../results/shift_metadata/METHOD.md).

Original per-record predictions are needed for new rare-class intervals,
patient-aware paired uncertainty and cohort-level checks. Aggregate AUROC values
and prevalence counts cannot reconstruct score distributions. See the
[uncertainty guide](../docs/uncertainty.md) for the required inputs and scope.
Existing smoke-run predictions are not substitutes for publication predictions.
The recovered ResNet1D CPSC2018-to-CODE cell and five ECG-FM-to-MIMIC cells
match canonical AUROCs and frozen-manifest record IDs/labels. Their new
patient-bootstrap intervals provide targeted evidence; intervals across all
remaining cells, seed variation and aggregate gaps remain incomplete.

Original source configurations, parameter policies, test metrics and training
histories were recovered for all 20 architecture/source fits. All record seed
42, CUDA and completion. The source-run metric exports differ from canonical
diagonal values by up to approximately `2.0649e-5`; this is recorded rather than
treated as exact identity. The six verified matrix prediction cells reproduce
their canonical metrics to floating-point tolerance. Config recovery establishes
original settings for these recovered runs, not an authenticated identity of
the exact workshop upload or a recovered set of all trained checkpoint binaries.

## Prevalence and calibration audit

The saved [audit report](prevalence_calibration/audit.json) records checks of
100 prediction cells and 500 label cells against the frozen manifests and
reference AUROCs. The maximum recorded absolute AUROC difference was
approximately `1.11e-16`. This describes that saved audit; it is not a claim
that per-record predictions were downloaded or recomputed during every code
test.

To rerun it, supply the original prediction tree:

```text
prediction_root/
  resnet1d/
    ptbxl__to__ptbxl/test_predictions.csv
    ptbxl__to__cpsc2018/test_predictions.csv
    ...
  inception_time/...
  transformer/...
  ecg_fm/...
```

Each CSV needs `record_id`, plus `target_<label>` and `probability_<label>` for
each of the five labels listed in the root README. All 25 directions must be
present for every architecture. The labels and record IDs must agree with the
target test manifest.

```bash
python -m src.evaluation.prevalence_calibration_audit \
  --prediction-root /path/to/prediction_root \
  --manifest-root data/week2 \
  --prevalence-csv analysis_outputs/pi_revision/label_prevalence_by_split.csv \
  --reference-csv analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv \
  --output-dir output/prevalence_calibration
```

Positive and negative cases are weighted to the source **training** prevalence
for each label. Scores and records stay fixed. The Brier score reflects more
than calibration alone; the mean-probability-minus-prevalence statistic measures
calibration in the large. Rare-label results should be read alongside the
positive counts.

## Paper provenance

The [paper package](../paper/README.md) contains the final proceedings PDF and
original Figure 1–4 artwork. Run `python scripts/summarize_results.py` for the
complete four-model summary and per-model matrices. The
[plot reproduction script](../scripts/reproduce_figures.py) reads the committed
binary and endpoint tables, writing separate reproductions to `output/`.

The old three-model figure snapshot and exploratory retrained-binary results
are outside this paper's reference package. The
[scope record](pi_revision/REVISION_STATUS.md) distinguishes completed supporting
analyses from the publication's remaining limitations.

The [review response matrix](../docs/reviewer_response_matrix.md) records the
remaining evidence requirements. Updating these guides does not modify the
published PDF, original figures, or archived reference CSVs.
