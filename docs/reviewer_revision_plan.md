# ECG benchmark: reviewer revision plan

Prepared December 10, 2026, from the attached MakingSense reviews and a read-only audit of this checkout. This document plans work; it does not report new training experiments.

## Verdict and objective

The rejection identifies two separate problems: insufficient evidence for close model comparisons, and an insufficiently differentiated benchmark contribution. Both reviewers rated the submission 6. Better prose alone will not resolve their concerns, and more training alone will not establish novelty.

The revision should make it possible for another researcher to add a model, reproduce every directional result, and determine which conclusions survive training randomness, cohort selection, and endpoint definitions. Preserve the full transfer matrix, versioned mappings, negative transfer results, prevalence audit, and explicit pretraining exposure limitations.

## What the audit established

| Finding | Evidence in this checkout | Consequence |
| --- | --- | --- |
| The 0.902 versus 0.924 discrepancy is explainable | Consensus model summaries average to 0.9024268 across all four models; ResNet1D alone is 0.9238210 | Correct the aggregation labels and generate manuscript numbers from one table |
| The matched binary headline reproduces | Across 80 external cells, matched five-label gap = 0.0489427 and binary gap = 0.0379287; relative reduction = 22.5039% | Keep the qualified result, with its denominator and model set stated |
| Pooling matters | From-scratch models alone give a 35.0693% matched reduction; ECG-FM gives 1.7865% | Make from-scratch results primary and label the historical four-model pooled result explicitly |
| Two binary summaries use different comparators | `posthoc_binary_summary.csv` includes reductions against all-record five-label gaps; `pi_revision` computes the matched-record comparison | Publish one named primary estimand; separate unmatched sensitivity results |
| Label-schema attribution is unidentified in the current external design | `LS = 1` for every external pair | No regression can estimate a distinct LS coefficient with an intercept from these pairs |
| Device coding is confounded with dataset identity | DS marks CODE comparisons; other hardware metadata are incomplete | Do not interpret a DS coefficient as an isolated device effect |
| Demographic metadata are mismatched | Shift documentation uses full-cohort MIMIC demographics rather than the selected 50,000-record cohort | Recompute selected-cohort distributions when authorized metadata are available, or retain an explicit limitation |
| Split limitations are partly documented already | CPSC2018 and Georgia use recording-level surrogate subject IDs | Move this limitation into the revised manuscript; surrogate IDs do not establish patient independence |
| ECG-FM adaptation descriptions differ | Review says frozen backbone plus adapter; current reproduction guide says frozen convolutional extractor with trainable context encoder and head | Recover the exact submitted implementation and original run provenance before choosing the description |
| ANOVA reporting needs verification | `paper/README.md` records p = 0.87 on the poster versus 0.14 in proceedings text; the review reports F = 0.14, p = 0.87 | Recompute the statistic from its original inputs and distinguish F from p |
| The local run directory is not the published run archive | `data/week2/runs` contains smoke/data-check outputs, not the complete published model set | Recover original checkpoints, configs, histories and per-record predictions before assuming cheap reanalysis is possible |

These observations concern the attached review and current repository. The bundled paper is the BIBM proceedings version; it is not verified as the exact rejected AAAI workshop PDF.

## Phase 0 — establish provenance and freeze the revision design

Estimated human effort: 1–2 working days, excluding artifact retrieval delays.

- Recover the exact rejected PDF and supplement. Compare them with the BIBM publication and current code. Record which reviewer complaints apply to which version.
- Inventory original source fits by architecture, source, training seed, config, checkpoint hash, mapping version and split hash. Mark missing artifacts explicitly. Never substitute smoke checkpoints.
- Verify waveform completeness and access for all five sources; inspect partial downloads and archive coverage before promising new subsets. Inventory available GPU hardware without launching paid jobs.
- Preserve published tables and artwork. Put new outputs in a separate revision directory and write a change log.
- Freeze primary endpoints, aggregation rules, seed list, validation-only tuning policy, cohort rules, uncertainty methods and ablation matrix before new experiments.
- Create a review response matrix: concern, action, artifact, result, manuscript location and remaining limitation. Completion means evidence exists, not merely that a paragraph was added.

**Exit condition:** the original experiment can be identified, reproduction blockers are listed, and the prospective run matrix has a measured compute estimate. Do not launch a large seed sweep before resolving mismatches in adaptation and labels.

## Phase 1 — repair reporting and statistical interpretation

Estimated human effort: 2–4 working days after source artifacts are available. Some analyses require inference if original predictions cannot be recovered.

### 1. Reconcile every number and define every average

- Generate abstract, tables, captions and README values from a canonical machine-readable result table.
- Define per-cell macro-AUROC, averaging over 20 external directions, per-model gaps, matched-record binary gaps and four-model versus from-scratch pooling.
- Retain negative gaps. State that a smaller gap can result from a worse source diagonal; always report source and external AUROC alongside the gap.
- Identify the exact records retained by each endpoint, including all-zero labels and normal/abnormal conflicts. Show cohort counts and per-class positive/negative counts.
- Describe the binary endpoint as any of the four benchmark abnormalities versus the retained normal proxy. It does not cover all clinically abnormal ECGs. State that the current result collapses saved predictions and is not a separately trained binary model.
- Recompute and correct the ANOVA reporting in the new manuscript; document any confirmed published reporting error transparently.

**Deliverable:** metric definitions, numerical provenance table and consistent generated tables.

### 2. Replace the attribution claim with an estimability audit

The current design cannot isolate population, device and label effects. A mixed model is not an automatic repair: LS is constant, DS is tied to CODE, and there are only five datasets.

- Remove causal decomposition and the omnibus ANOVA as headline evidence. A nonsignificant result does not establish absence of an effect.
- Report shift groups descriptively, with their dataset composition and dependence structure.
- Audit design-matrix rank and collinearity before fitting any exploratory model. A model with source/target effects must identify which covariates remain estimable; omit unidentified coefficients.
- If exploratory modeling is retained, account for shared trained source models and repeated source/target datasets, show effect sizes and uncertainty, and state the fragility of variance estimates from five datasets. Test conclusions with leave-one-dataset-out sensitivity where estimable.
- If answering the power question, use design-based simulations over explicitly assumed effect and variance scenarios. Do not call 80 dependent cells 80 independent replications or give one definitive detectable-effect claim.
- Move the weighted composite score to an optional appendix or remove it from the core contribution. Weight choices cannot identify biological causes.

**Deliverable:** a clear statement of what can and cannot be estimated, with optional exploratory analysis. Separate population/device attribution would require additional independent datasets or a new controlled design.

### 3. Add uncertainty for rare classes and paired endpoint comparisons

- Add positive/negative counts and 95% intervals to per-class results in the affected tables. Report AUROC and AP, with observed prevalence next to AP.
- Bootstrap patients where genuine patient IDs exist; use recording-level resampling with an explicit dependence limitation elsewhere. Preserve pairing when comparing models or endpoint rules on the same records.
- Reuse each resampled target cohort across compared models; reuse the source-diagonal draw wherever that same source fit enters a gap. Do not independently resample each derived gap as if it had unrelated inputs.
- State how bootstrap samples missing a class are handled. Report undefined metrics rather than silently changing the class average.
- Separate uncertainty conditional on a trained model from variation across training seeds. The existing test-record bootstrap does not replace repeated training.

**Deliverable:** per-class interval tables and clearly labeled uncertainty for endpoint and model differences. Inference applies to the included datasets, without implying a random sample of hospitals.

### 4. Explain the binary direction pattern

- Decompose endpoint changes into source-diagonal change and external-target change, by source, target, class and architecture.
- Inspect all-zero exclusions, normal proxy definitions, diagnosis co-occurrence, class prevalence, score aggregation and normal-class performance.
- The existing table shows all four MIMIC-source pair means improve, while all CPSC2018-source and Georgia-source pair means worsen. This is a pattern to explain, not evidence of a cause.
- Compare the prespecified max-abnormal rule with noisy-OR and one-minus-normal as sensitivity analyses; do not select the rule that produces the largest reduction.
- Explain ECG-FM's matched reduction of approximately 1.8% with the same decomposition. Keep incompatible unmatched percentages out of this comparison.
- Distinguish a descriptive endpoint change from an intervention on label noise. Changing the task does not prove harmonization removes a particular fraction of distribution shift.

**Deliverable:** one readable directional plot, a decomposition table, and qualified explanations tied to observed evidence.

## Phase 2 — establish repeatability and fair training comparisons

Estimated human effort: 2–3 days to prepare and inspect runs, plus measured GPU time.

### 5. Confirm training policy, then run independent seeds

- Recover actual original settings: search space and number of trials, learning rate, optimizer, loss weighting, augmentation, batch size, accumulation, epochs, early stopping, model size, windowing and trainable parameters. If no tuning occurred, say so.
- Check the Transformer for execution or optimization problems. Give each architecture a declared, comparable tuning budget using source validation data only. External test scores must not drive tuning.
- Fix configurations before final repeated runs. Use three prespecified training seeds as the initial complete design, for example 17, 42 and 2026. Keep manifests and test cohorts fixed.
- Three from-scratch models × five sources × three seeds = **45 trained source models** and **225 evaluation cells**, including 45 diagonals and 180 external cells. A source model is trained once and evaluated on five targets; each matrix cell is not separately trained.
- If the original seed is reproducible under the chosen configuration, it may count toward the three. Otherwise budget all 45 fits. Five seeds would require 75 source fits and 375 evaluation cells.
- If ECG-FM remains in the main experimental conclusions, repeat its five source fits across the same three seeds: 15 additional fits and 75 additional cells. Otherwise keep its single-run case study clearly separated.
- Report per-direction values, seed mean and SD, and paired architecture differences on the fixed benchmark. Use a declared hierarchical uncertainty procedure if combining seed and patient uncertainty; do not treat every direction as independent.
- If the evidence does not distinguish ResNet1D and InceptionTime, report the ordering as unresolved. Do not add runs only until a preferred ranking becomes significant.

**Deliverable:** complete seed-indexed matrices, uncertainty summaries and a revised ranking claim supported by the data.

### Compute budget

Measure one representative full run for each architecture on a small and a large source, then forecast the complete matrix from measured throughput, stopping behavior and inference cost. Record hardware, peak memory, training time, epochs completed and total GPU-hours. No defensible GPU-hour or calendar promise can be made from the reviews alone. Recheck the forecast before scaling.

## Phase 3 — test sampling, preprocessing and data separation

### 6. Separate subset selection from training seed and training size

- For MIMIC and CODE, retain fixed patient-disjoint validation and test cohorts. Redraw training patients from eligible pools excluding every held-out patient.
- Initial controlled selection experiment: ResNet1D, two additional 40,000-record training selections per source, three training seeds. This adds **12 fits** across the two datasets. Hold the label policy and other settings fixed.
- Use nested 10,000-, 20,000- and 40,000-record training subsets to isolate size sensitivity. Reusing the 40,000-record reference adds **12 fits** for the two smaller sizes across two sources and three seeds.
- Respect patient grouping when targeting record counts; report actual counts. Keep stratification rules fixed and never select a subset for favorable outcomes.
- Separately assess evaluation-cohort sensitivity on additional eligible held-out patient samples if available. Report rare-class intervals; evaluating another cohort does not measure training-subset sensitivity.
- If sensitivity is substantial, expand beyond the initial architecture and reconsider the reference cohort. If archive coverage does not support redraws, obtain broader authorized data before claiming selection robustness.

**Deliverable:** separate plots for training-seed, training-selection, training-size and evaluation-sample variability. The 24 additional fits above are a targeted starting design, not a complete sweep over every architecture.

### 7. Test resampling explicitly

- Verify lead order, units, duration, padding, filtering and CODE's native 400 Hz handling.
- First compare current Fourier resampling with a documented polyphase alternative under the same 500 Hz signal contract and fixed cohorts. Report that this is a preprocessing sensitivity study.
- Evaluate affected transfer directions; for a selected architecture, training/inference preprocessing changes require refitting affected source models. Include CODE as source and target.
- A separate common-400-Hz experiment can test the target-rate choice, but all relevant sources and models must use that contract with time windows and temporal receptive fields accounted for. Feeding 400 Hz signals to models fitted at 500 Hz is not a valid isolated rate ablation.

**Deliverable:** a matched preprocessing comparison with a declared training budget and directional results. Scope expansion follows evidence from the first comparison.

### 8. Audit splits and duplicate leakage

- Publish the dataset-by-dataset split policy: PTB-XL official patient folds; patient-aware MIMIC/CODE; recording-level CPSC2018/Georgia unless genuine patient metadata are recovered.
- Verify actual subject membership against the exact cohort manifests. Do not infer patient independence from unique surrogate IDs.
- Audit exact and near-duplicate waveforms within and across datasets using canonical signal fingerprints and a documented similarity procedure. Validate thresholds on inspected candidate pairs and transformations.
- If duplicates are found, preserve original results as historical references and create a versioned decontaminated evaluation. Retrain when duplicates invalidate training/validation separation; remove contaminated target records for a clearly labeled external sensitivity analysis where appropriate.
- Unidentified repeat patients remain a limitation even after waveform duplicate checks.

**Deliverable:** split provenance, duplicate audit report, contamination counts and any revised results.

## Phase 4 — address coverage and foundation-model usefulness

### 9. Keep the five-class core and add an extension with more endpoints

- Narrow current claims to the five specified findings. Normal/sinus-rhythm is a source-specific proxy and must remain visible in the label definition.
- Build a native-label availability matrix with clinical definitions, annotation methods, mapping confidence and missingness. Seek qualified clinical review of ambiguous mappings.
- Keep the strict five-dataset core for comparable matrices. Add a broader endpoint track on datasets with genuinely compatible annotations; consider diagnoses such as ST/T changes or ventricular abnormalities only after availability and equivalence are verified.
- Treat unavailable annotations as unobserved, not negative. Use explicit masks. Report per-endpoint support and restrict aggregate comparisons to a common declared endpoint set.
- A broader label experiment requires native-label recovery and retraining. Post-hoc remapping of five saved outputs cannot recover omitted diagnoses.

**Deliverable:** versioned extended mapping and a trained extension experiment. Merely adding a limitations sentence addresses overclaiming but does not resolve the coverage concern.

### 10. Make pretraining exposure auditable

- Record the exact ECG-FM checkpoint, upstream version, pretraining cohorts and known record/split exposure. Distinguish dataset inclusion from confirmed record-level overlap.
- Resolve the frozen-backbone versus partially fine-tuned-encoder description from original logs and code. Current defaults alone do not establish what produced the publication results.
- Immediately separate CODE-target analysis, because CODE is reported as outside ECG-FM pretraining; verify this against the exact checkpoint. A held-out target addresses target pretraining exposure, but it does not make source exposure disappear or establish universal generalization.
- For an additional pretrained baseline, audit candidate checkpoints before choosing one. Add a model with documented disjoint pretraining if feasible; incomplete provenance does not count as disjointness.
- If no suitable checkpoint exists, report that limitation or design controlled source-only self-supervised pretraining. Do not relabel the latter as a ready-made disjoint foundation model. Neither adding a fifth model nor changing its name removes exposure confounding.

**Deliverable:** checkpoint exposure matrix, CODE-only result and, for the fuller revision, a repeated pretrained comparison with defensible provenance.

## Phase 5 — establish contribution and release the benchmark

### 11. Demonstrate what researchers can do with this benchmark

Existing work already studies cross-dataset ECG performance. Build a verified related-work table covering BenchMD, PhysioNet Challenge studies, Cardioformer and relevant newer work. Compare datasets, label coverage, transfer directions, seed repetition, pretraining disclosure, released splits/predictions and endpoint sensitivity. Do not claim a difference until the source supports it.

The proposed contribution is a reproducible protocol for examining how transfer direction and endpoint choice alter conclusions, with uncertainty and exposure tracking. Demonstrate that capability through actual results: for example, whether an aggregate ranking survives seed uncertainty and whether endpoint effects differ by direction. If the result is stable rather than a reversal, report that honestly. Dataset count alone is a weak novelty argument.

Rewrite introduction and abstract after the evidence is complete. Keep absolute external performance prominent, qualify the 22.5% pooled result, and distinguish repeatability findings from causal explanations. Broader acceptance remains uncertain even after technical repairs.

Because a BIBM publication is already present, document the substantive extension relative to that paper and check the intended venue's policies before submission.

### 12. Release reproducible artifacts and improve presentation

- Publish exact split manifests and their hashes, mapping rules/version, model configs, environment lock, checkpoint references, seed policy and hardware/runtime table.
- Release per-record probabilities and labels only to the extent source terms permit. Otherwise supply authorized-access reconstruction scripts and appropriately scoped derived summaries. Public source availability does not automatically establish prediction redistribution rights.
- Add a seed-aware evaluation entry point with completion checks, plus one command to rebuild tables and figures from eligible predictions.
- Validate metric aggregation, paired resampling, missing-label handling and completeness using meaningful focused checks. Run a clean analysis reproduction. Use a small training smoke run for execution checks; do not call it a full benchmark reproduction.
- Simplify dense figures, separate diagonal versus external ECG-FM information, put counts/intervals next to rare-class metrics, and remove repeated or differently framed numerical claims.
- Add an explicit data ethics statement describing inherited source governance, access requirements, privacy/consent information available from each dataset, and the absence of clinical validation. Do not invent new consent or approval claims.
- Complete the response matrix so every reviewer question points to a result, corrected text, documented limit or explicitly unfinished experiment.

**Deliverable:** a new researcher can reproduce the published summaries and add a model using the released protocol, with access-dependent steps clearly documented.

## Recommended execution order and stopping conditions

1. **First:** recover the submitted version and original artifacts; resolve metric, training-policy and split provenance.
2. **Next:** fix numerical reporting, remove unsupported attribution, define uncertainty and freeze the run matrix.
3. **Then:** complete fair three-seed baseline evaluation while developing rare-class intervals and the binary directional audit.
4. **Then:** run the targeted subset, preprocessing and duplicate sensitivity studies.
5. **For a broader resubmission:** complete the expanded-label track and an exposure-audited pretrained comparison, with an explicit extension over BIBM.
6. **Last:** regenerate manuscript figures/tables, audit every claim, reproduce the release and choose a venue suited to the resulting contribution.

The minimum credible revision includes provenance repairs, repeated from-scratch runs, rare-class uncertainty, explicit split limits, corrected attribution and a usable release. It must list label breadth, sampling/preprocessing robustness and disjoint pretraining as unresolved wherever the corresponding experiments remain incomplete. The fuller plan above is required to address those concerns empirically.

No implementation, paid compute launch, publication edit or submission is completed by this planning document.

## Sources checked

- Attached `Pasted text.txt`: MakingSense submission 38, rejection and two official reviews.
- Local evidence: `README.md`, `docs/reproducibility.md`, `docs/data.md`, `paper/README.md`, `results/shift_metadata/METHOD.md`, `analysis_outputs/reviewer_posthoc_mapping/`, `analysis_outputs/reviewer_posthoc_binary/`, `analysis_outputs/pi_revision/`, and associated source code.
- [BenchMD paper](https://arxiv.org/abs/2304.08486) and [official dataset documentation](https://github.com/rajpurkarlab/BenchMD/blob/main/dataset-info.md).
- [Cardioformer paper](https://arxiv.org/abs/2505.05538).
- [ECG-FM paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12530324/) and [official repository](https://github.com/bowang-lab/ECG-FM). Exact checkpoint exposure still requires an artifact-level audit.
