# Reviewer response and evidence matrix

This is an internal revision record for MakingSense submission 38. The decision
was reject; both official reviewers rated the submission 6. The table records
repository changes and outstanding evidence, not a submitted rebuttal or a
claim that reviewer concerns are fully resolved.

The bundled BIBM proceedings PDF and original figures remain unchanged. The
exact rejected workshop PDF has not been reconciled with that publication.
A separate [revision source](../paper/revision/README.md) is being prepared from
an archived manuscript with a matching abstract. It is not established as the
exact rejected upload. Changes to that draft do not alter the proceedings PDF.

## Status definitions

- **Corrected interpretation:** the repository now states a supportable scope
  or resolves a reporting ambiguity; this does not create new experimental data.
- **Recomputed from saved tables:** a derived result can be verified without
  waveforms, prediction recovery or training.
- **Prepared, evidence blocked:** analysis tooling or a protocol can be prepared,
  but publication-level outputs require missing verified artifacts.
- **Requires experiment:** new model fits or new controlled data comparisons
  remain deferred.

## Responses

| Reviewer concern | Status and action | Evidence / completion requirement |
| --- | --- | --- |
| ResNet1D 0.924 versus InceptionTime 0.919 lacks training variance | **Corrected interpretation; requires training.** Present the observed single-run difference and leave repeatable ordering unresolved. Three-seed run design is separate from completed experiments. | [Scope](benchmark_scope.md); [training handoff](training_handoff.md). Finish independent source fits and seed-indexed results before ranking consistently. |
| Test-record bootstrap does not capture training variance | **Corrected interpretation; targeted predictions recovered.** Separate uncertainty conditional on model weights from variation over fits. New patient-bootstrap intervals cover six verified cells; repeated training remains deferred. | [Uncertainty guide](uncertainty.md), `analysis_outputs/reviewer_revision/uncertainty_recomputed_intervals.csv`. This is not all-cell, aggregate-gap or seed uncertainty. |
| Mean AUROC 0.902 versus 0.924 is unclear | **Recomputed from saved tables.** 0.9024 averages all four model means; 0.9238 is ResNet1D alone. | [Metric report generator](../scripts/reviewer_metrics.py), `analysis_outputs/reviewer_revision/metrics/model_summary.csv`; root README uses explicit model sets. |
| Pooled gap 0.049 → 0.038 versus per-model gaps is unclear | **Recomputed from saved tables.** Use matched-record gaps and identify the aggregation: all four 22.5%, from scratch 35.1%, ECG-FM 1.8%. | `analysis_outputs/reviewer_revision/metrics/endpoint_summary.csv`. Historical unmatched comparator fields remain archived and are labeled sensitivity values in [analysis guide](../analysis_outputs/README.md). |
| Binary endpoint should not imply a separately trained classifier | **Corrected interpretation.** The primary result collapses existing probabilities and labels. | [Scope](benchmark_scope.md). Any independently trained binary comparison is a separate deferred experiment. |
| Why does binary collapse help every MIMIC-source pair and hurt CPSC/Georgia-source pairs? | **Recomputed decomposition and cohort audit; causal explanation unresolved.** Separate source-diagonal and external changes. Audit exclusions, normal coannotations and class mix. | `analysis_outputs/reviewer_revision/metrics/endpoint_decomposition_cells.csv`, `endpoint_decomposition_sources.csv` and `analysis_outputs/reviewer_revision/data_audit_endpoints.csv`. Further native-label and broader prediction audits are needed for deeper explanations. |
| Why is ECG-FM's matched reduction only 1.8%? | **Recomputed descriptive result.** Keep the same matched denominator and inspect diagonal/external changes instead of using the larger unmatched percentage. | Model-set endpoint and decomposition tables. Attribution to pretraining or model mechanism requires additional evidence. |
| Five-class label space is too narrow | **Corrected scope; requires experiment.** Restrict conclusions to the core task. Plan a broader compatible endpoint track with observed-label masks. | [Scope](benchmark_scope.md); [revision plan](reviewer_revision_plan.md). Complete native-label recovery, clinical mapping review and retraining before claiming expanded coverage. |
| Normal/sinus-rhythm definitions differ | **Corrected interpretation.** Treat normal as a source-specific proxy; any of four abnormalities is not every clinically abnormal ECG. | Root README and [mapping guide](../analysis_outputs/reviewer_posthoc_mapping/README.md). True semantic equivalence remains unestablished. |
| Alternative mappings cannot recover excluded diagnoses | **Corrected interpretation; requires experiment for full ablation.** Fixed-output sensitivity is distinct from native-label remapping and retraining. | [Mapping guide](../analysis_outputs/reviewer_posthoc_mapping/README.md). Rebuild affected manifests and fit new outputs for excluded diagnoses. |
| ANOVA cells are dependent and analysis is low powered | **Corrected interpretation; estimability audit.** Show shared-source/shared-target structure, descriptive groups and rank deficiencies. Do not present nonsignificance as no effect. | [Shift audit](../src/evaluation/shift_estimability.py), `analysis_outputs/reviewer_revision/shift_estimability.json` and `shift_descriptive_groups.csv`. No causal replacement model is claimed. |
| Use mixed models/regression and effect-size intervals | **Design limitation documented.** LS is constant; DS adds no rank beyond source/target fixed effects. A regression cannot recover unidentified separate effects. | [Shift methodology](../results/shift_metadata/METHOD.md). Estimable exploratory associations need explicit dependence assumptions; separate device/label attribution requires new design variation. |
| What effect size can the design detect? | **Unresolved.** There are five datasets, not 80 independent shift experiments. Avoid a single unsupported detectable-effect value. | If pursued, provide design-based simulations with declared variance/effect assumptions. No power simulation result is fabricated. |
| ANOVA F and p reporting differ | **Discrepancy documented; exact reconstruction blocked.** Review reports F = 0.14, p = 0.87; package records a proceedings/poster difference. | [Paper provenance](../paper/README.md); shift audit marks original ANOVA not recomputed. Recover exact grouping and inputs before issuing a numerical correction. |
| Composite score is a thin contribution | **Corrected interpretation.** Keep it optional and descriptive; weights are conventions and cannot allocate causal shares. | Root README, [scope](benchmark_scope.md), [shift methodology](../results/shift_metadata/METHOD.md). It is not the main novelty claim. |
| 50,000-record MIMIC/CODE selections may drive findings | **Requires experiment.** Separate training-seed, training-selection, training-size and evaluation-sample sensitivity; keep held-out patients fixed for training comparisons. | [Revision plan](reviewer_revision_plan.md). New subsets, actual eligible data availability and repeated source fits are deferred. |
| CODE resampling from 400 to 500 Hz may matter | **Documented; requires controlled experiment.** Preserve signal units/order/time; compare preprocessing under an explicit contract. | [Data guide](data.md), [revision plan](reviewer_revision_plan.md). Existing results do not establish resampling robustness. |
| Rare-class results have only 84–137 positives | **Partly addressed from recovered predictions.** Six cells now support new 1,000-replicate patient-aware AUROC/AP intervals with counts. Broader coverage remains incomplete. | [Uncertainty guide](uncertainty.md), `analysis_outputs/reviewer_revision/uncertainty_recomputed_intervals.csv`. Recovered cells are ResNet1D CPSC2018→CODE plus all five ECG-FM sources→MIMIC. Historical 450 recording-bootstrap rows are separately labeled. |
| Which datasets allow patient-level splits? | **Corrected interpretation.** PTB-XL uses official folds; MIMIC/CODE patient-aware policy; CPSC/Georgia record-level surrogate IDs do not establish patient separation. | Root README, [data guide](data.md), frozen manifests. Patient independence remains unverified where real IDs are missing. |
| Cross-dataset duplicate patients/waveforms may exist | **Unresolved data audit.** Separate known patient IDs from exact/near-duplicate waveform checks; neither guarantees the other. | [Scope](benchmark_scope.md), [revision plan](reviewer_revision_plan.md). Complete an explicit duplicate audit before claiming decontamination. |
| ECG-FM pretraining exposure makes comparison hard to interpret | **Documented dataset exposure; record intersections unresolved.** Upstream sources establish four included benchmark datasets; recovered original parameter policies establish adaptation. Keep ECG-FM separate from scratch baselines. | [Artifact provenance](artifact_provenance.md), [scope](benchmark_scope.md). Exact record-level exposure and all trained-checkpoint lineage remain unverified. |
| Add disjoint pretrained model or restrict analysis to CODE target | **CODE-target reporting supported; new comparison deferred.** CODE is absent from documented named pretraining corpora. Inspect its target rows separately without asserting absence of every possible patient intersection. | Consensus reference table filtered to ECG-FM and `target_dataset == code_ii`, excluding diagonal; [artifact provenance](artifact_provenance.md). A second exposure-audited pretrained baseline and its repeated fits remain deferred. |
| Frozen backbone plus adapter versus current fine-tuning description | **Original parameter policy recovered.** All five ECG-FM runs record frozen convolutional extraction and trainable context/head: 399,872 frozen parameters and 89,977,989 trainable parameters. The review description is inconsistent with these policies. | `analysis_outputs/reviewer_revision/provenance_run_summary.json`, original policy exports and [artifact provenance](artifact_provenance.md). Exact workshop PDF identity remains unresolved. |
| Transformer may be under-tuned | **Requires protocol review and training.** Document actual search effort; tune on source validation only with a declared comparable budget. | [Training handoff](training_handoff.md). No claim that weaker Transformer performance reflects architecture alone. |
| Hyperparameters, early stopping and compute are missing | **Original settings partly recovered.** Configurations, parameter policies, metrics and histories now cover all 20 source fits, seed 42/CUDA/complete. This documents settings and completed epochs, not a missing search history or exact total compute. | [Reproduction guide](reproducibility.md), `analysis_outputs/reviewer_revision/provenance_run_summary.json`. Original GPU-hours and search effort are not inferred from smoke runs; measure future runs. |
| Release exact splits, configs and evaluation code | **Metadata recovery substantially repaired.** Frozen manifests, evaluation code and all 20 source-run config/policy/metric/history sets are available. | [Data guide](data.md), [reproduction guide](reproducibility.md), [artifact provenance](artifact_provenance.md). Source metric exports differ from canonical diagonals by at most about `2.0649e-5`; do not silently claim exact identity. Full trained binaries and remaining prediction matrices remain dependencies. |
| Release per-record predictions | **Partial original recovery; access limits explicit.** Six targeted prediction cells match frozen IDs, labels and canonical AUROCs. Remaining matrix cells and redistribution terms still require recovery/review. | [Analysis guide](../analysis_outputs/README.md), `analysis_outputs/reviewer_revision/uncertainty_recomputed_audit.json`. Smoke predictions are excluded; targeted recovery is not a blanket public release. |
| Novelty beyond existing cross-dataset ECG work is limited | **Framing corrected; full comparison pending.** Explain directional evaluation, endpoint sensitivity and reproducible protocol without claiming firstness from dataset count. | [Scope](benchmark_scope.md). Complete a source-verified related-work comparison and demonstrate new evidence before claiming a substantive advance. |
| Dense figures and Table 2 mixing diagonal/external results | **Interpretation clarified; revision draft separate.** New revision tables separate quantities; original publication artwork is preserved. | [Paper provenance](../paper/README.md), [revision source](../paper/revision/README.md) and generated revision tables. The exact rejected upload remains unverified. |
| Explicit privacy, access and consent statement | **Repository statement added.** Inherit individual source governance and avoid inventing consent/approval or blanket redistribution permission. | [Scope: governance](benchmark_scope.md#reproducibility-and-data-governance); no clinical validation claim. Source-specific manuscript citations still need checking. |

## Ready versus completed

No model is trained by this revision pass. Prepared scripts, source-run lists or
future commands are not completed experiments. In particular, the three-seed
from-scratch design requires 45 source fits and 225 source-target evaluations;
an original fit counts only if its exact configuration and provenance match.

Training should begin only after the preflight identifies available data,
original-artifact gaps and resolved prospective configurations. Statistical
reporting repairs do not remove the need for repeated training, broader label
experiments, sampling/preprocessing robustness or exposure-controlled model
comparisons. Some concerns can be resolved by narrower claims; others remain
empirical limitations until those experiments are completed.
