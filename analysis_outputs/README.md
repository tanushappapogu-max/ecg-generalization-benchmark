# Saved benchmark analyses

These folders contain aggregate results and audit reports. They let you inspect
the reported experiments without downloading waveforms. The per-record
prediction files used to produce them are external run artifacts and are not
included here.

## Which files to use

| Folder | Contents | What was run |
| --- | --- | --- |
| `reviewer_posthoc_mapping/` | Four endpoint definitions, all four models, all 25 source-target cells per model | Rescoring fixed five-label predictions |
| `reviewer_posthoc_binary/` | Binary scores derived from five-label probabilities and their gap summaries | Post-hoc aggregation; no binary retraining |
| `pi_revision/` | Split prevalence, acquisition metadata, directional gap comparisons, and revision status | Descriptive audits of saved results and manifests |
| `prevalence_calibration/` | Observed and source-prevalence-weighted AP, calibration-in-the-large error, and Brier score | Rescoring fixed predictions with manifest/reference checks |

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
