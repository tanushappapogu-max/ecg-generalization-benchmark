# BIBM 2026 supporting analyses

The maintained reference is [the final proceedings paper](../../paper/bibm2026-paper.pdf).
These saved analyses support its results and do not represent new training runs.

| Analysis | Status and files |
| --- | --- |
| Directional normal-versus-abnormal sensitivity | Complete from fixed predictions: `normal_abnormal_cell_gap_changes.csv` (80 external model cells) and `normal_abnormal_pair_summary.csv` (20 ordered dataset pairs) |
| ECG-FM transfer to MIMIC-IV-ECG | Descriptive per-class AUROCs in `mimic_ecg_fm_per_class.csv` |
| Label prevalence | Frozen split counts in `label_prevalence_by_split.csv` |
| Acquisition metadata | Available source information in `acquisition_metadata.csv`; missing device models are not imputed |
| Alternative endpoints | Fixed-prediction sensitivity tables in `../reviewer_posthoc_mapping/` |
| Prevalence and calibration | Saved audit in `../prevalence_calibration/`; source-prevalence weighting does not fit a target calibrator |

The publication retains cross-dataset waveform duplicates and a second
foundation model with disjoint pretraining as unresolved limitations. No completed
results for either are included. Population, acquisition, and label-schema
indicators are descriptive; the saved tables do not establish a causal decomposition.
