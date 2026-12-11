# Artifact provenance and recovery audit

Audited December 11, 2026. No training, inference, checkpoint mutation or tensor deserialization was performed. The machine-readable inventory is [provenance_audit.json](../analysis_outputs/reviewer_revision/provenance_audit.json).

## Recovered artifacts

| Artifact | Location | What it establishes |
| --- | --- | --- |
| Closest available editable manuscript | `output/repo-cleanup-2026-12-04/paper_submission/ai4biosig2026/main.tex` | Its abstract matches the headline text in the attached review. Its title is *A Directional, Attribution-Based Benchmark…*, and the author field is anonymous. It is not authenticated as the exact MakingSense upload. |
| Self-contained manuscript assets | The same directory's `figures/` | Four referenced PDFs exist: methods, four-model heatmaps, generalization summary and endpoint sensitivity. References are embedded in the TeX source; it has no external `input`, `include` or bibliography-file dependency. A new revision can be based on a copy, preserving the archive. |
| Locally compiled candidate | `output/submission/main.pdf` | A local PDF exists, but its identity as the rejected upload remains unverified. |
| Historical bootstrap summaries | `output/repo-cleanup-2026-12-04/paper_figures/source_data/` | ECG-FM, InceptionTime and Transformer each have a 150-row bootstrap table: 25 cells × macro plus five class metrics. They are saved historical intervals, not a new bootstrap calculation. No corresponding ResNet1D interval table was located. |
| Archived Colab workers | `output/repo-cleanup-2026-12-04/notebooks/run_*.ipynb` | Intended commands and Drive output structure survive. The four workers each contain seven cells and no saved execution outputs; defaults are smoke mode. They do not establish completed training. |
| Pre-cleanup backup | `output/repo-cleanup-2026-12-04/before-cleanup.tar.gz` | Its 228-member inventory contains source and notebook history, without a complete original run/prediction archive. It was inspected without restoring over active files. |

The archived worker structure suggests looking in the prepared Drive project's `results/MASTER_COLAB_RUNS/full/01_FIVE_CLASS_CHECKPOINTS` and `02_FIVE_CLASS_MATRICES` locations for original artifacts. This is a recovery lead, not confirmation that those directories exist or contain the published runs. Original per-record predictions and the complete source-fit archive were not recovered from the searched local scope.

The anonymous archived manuscript reports ANOVA as **F = 0.14, p = 0.87** in its results and discussion, consistent with the review text. That establishes a written historical value; it does not validate the original grouping or statistical computation. The active shift audit must independently reconstruct any diagnostic calculation and label its dependence limitations.

## Installed ECG-FM checkpoint

The local file `data/checkpoints/ecg-fm/mimic_iv_ecg_physionet_pretrained.pt` is 1,090,825,421 bytes. Its SHA-256 is:

```text
4d0142bcb485eb9f0c7845e0c19ff3463f6ae9d0e458eab69136efe90ceb9b7e
```

That hash matches the local Hugging Face cache ETag; the cache revision is `584219ea492cdeef2e19ffbdf9c6ecc874ba427e`. This verifies consistency with the local download receipt. An independent upstream checksum comparison was not performed. ZIP contents and selected pickle opcode strings were inspected without executing pickle deserialization or loading model tensors.

The [official ECG-FM documentation](https://github.com/bowang-lab/ECG-FM/blob/main/README.md) identifies this checkpoint basename as pretrained on MIMIC-IV-ECG v1.0 and PhysioNet 2021 v1.0.3. The [PhysioNet 2021 source documentation](https://physionet.org/content/challenge-2021/1.0.3/) includes PTB-XL, CPSC2018 and Georgia among its component datasets. This supports documented dataset exposure for four benchmark datasets. It does not establish exact patient/record overlap with each benchmark split.

| Benchmark dataset | Documented pretraining dataset exposure | Exact benchmark record intersection |
| --- | --- | --- |
| MIMIC-IV-ECG | Explicit upstream source | Unverified |
| PTB-XL | Component of PhysioNet 2021 | Unverified |
| CPSC2018 | Component of PhysioNet 2021 | Unverified |
| Georgia | Component of PhysioNet 2021 | Unverified |
| CODE-15% | Not listed in the documented sources | Unverified; absence from the named corpus list does not prove absence of all patient overlap |

The current implementation in `src/models/ecg_fm.py` freezes the convolutional feature extractor, sets context-encoder freeze updates to zero, and allows the context encoder and classification head to train. The archived manuscript's methods and figure caption describe the same policy. The review's frozen-backbone-plus-adapter description differs. Original per-run `parameter_policy.json`, configurations and checkpoint lineage are required to establish which policy produced the reported numbers. A pretrained checkpoint and current defaults alone cannot answer that historical question.

## Candidate settings, not verified historical settings

The archived full-mode worker commands use seed 42, at most 50 epochs and patience 10. They specify batch size 32 and learning rate 0.001 for the convolutional baselines, batch size 16 and learning rate 0.0003 for the Transformer, and batch size 4, accumulation 8 and learning rate 0.000001 for ECG-FM with `--freeze-feature-extractor`. No worker was executed during this audit. These settings must remain candidates until original run configurations are recovered or a new validation-only policy is explicitly frozen.

## Search limits and unresolved dependencies

Local searches recursively covered `output`, `tmp`, `bridge` and `data/artifacts`, including the backup member list and archived notebooks/manuscripts. The known local run directory and pretrained checkpoint metadata were inspected. Bounded read-only Library searches for the directional benchmark title and MakingSense and Slack searches for MakingSense and artifact terms in the project channel did not recover an authenticated rejected PDF or complete experiment artifact set. These were lexical searches, not an exhaustive inventory of every connected account.

The following remain unresolved:

- Exact MakingSense uploaded PDF and revision identity.
- Complete original source-fit configurations, histories, trained checkpoints and per-record predictions.
- ResNet1D historical per-class intervals and patient-aware recomputation for every architecture.
- Exact pretraining record intersections and original ECG-FM adaptation provenance.

New revision files should identify the recovered source as a candidate basis and preserve its hashes, rather than silently treating it as the exact rejected submission. Saved historical bootstrap intervals may be presented only with their original method/provenance limits; they do not provide training-seed variance or new patient-cluster uncertainty.
