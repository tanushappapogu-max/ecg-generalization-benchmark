# Benchmark scope and interpretation

## What this benchmark enables

The saved protocol evaluates each of five source datasets against all five
targets under a shared signal contract and a versioned five-label mapping.
It exposes transfer direction rather than reporting only one pooled external
score. Fixed predictions also support endpoint and prevalence sensitivity
analyses without fitting another model.

This is a reusable evaluation protocol and documented assembly of public data.
Its value must be assessed against existing cross-dataset benchmarks. Dataset
count alone does not establish novelty, and the repository does not establish
that no prior benchmark provides these capabilities.

| Research question | Supported interpretation | Evidence still needed |
| --- | --- | --- |
| How do the saved models transfer between included datasets? | Inspect each directed source-target score and its source diagonal | Training-seed repeatability and rare-class uncertainty |
| Does endpoint definition affect reported performance? | Recompute fixed-prediction scores on explicitly defined endpoints/cohorts | Retraining for diagnoses omitted from the original outputs |
| Is a pooled improvement consistent across directions? | Compare all 20 ordered external pair summaries | Uncertainty preserving shared source models and target cohorts |
| Is an external score affected by prevalence? | Inspect AP, observed prevalence and source-prevalence sensitivity together | Broader prospective or clinical validation |
| Do population, device or annotation differences cause the gap? | Current indicators describe dataset differences | Independent variation or a controlled design capable of identifying each effect |
| Does pretraining improve generalization? | ECG-FM is a separate exposure case study in the current results | Verified checkpoint provenance and exposure-controlled repeated comparison |

## Endpoints and averaging

The core endpoints are normal/sinus-rhythm proxy, AF/AFL, first-degree AV block,
LBBB and RBBB. Native annotations are not clinically interchangeable merely
because the mapped column names match. A normal/sinus-rhythm label does not
guarantee absence of every other pathology.

Per-cell macro-AUROC averages the five endpoint AUROCs. A per-model external
mean averages 20 ordered off-diagonal cells equally. The observed consensus
external means are 0.9238 for ResNet1D, 0.9192 for InceptionTime, 0.8792 for
Transformer and 0.8875 for ECG-FM. Averaging all four model means gives 0.9024.
These are different aggregation levels, not estimates that should share a label.

The gap for source `i` and target `j` is the source diagonal minus external
AUROC. Negative gaps are retained. A small gap does not guarantee a high
external score: it can also arise from poor source performance.

The primary collapsed endpoint uses any of the four benchmark abnormalities
against the retained normal proxy. All-zero records are excluded and abnormal
labels take precedence when normal and abnormal labels coexist. Five-label and
binary scores are compared on the same retained records. The default binary
score is the maximum abnormal probability; noisy-OR and one-minus-normal are
alternative score rules, not separately trained models.

The matched mean gap changes from 0.048943 to 0.037929 across all four models,
a relative reduction of 22.5%. It changes from 0.040620 to 0.026375 for the three
from-scratch models, a 35.1% reduction. ECG-FM alone changes from 0.073910 to
0.072590, or 1.8%. These values describe a change of endpoint. They do not
estimate what fraction of distribution shift is caused by annotation mismatch.

For ECG-FM, both the source-diagonal and external AUROCs decrease under this
changed endpoint. The smaller gap is therefore not evidence of improved absolute
external performance. The [generated metric report](../analysis_outputs/reviewer_revision/metrics/endpoint_summary.csv)
reports both terms and their arithmetic contributions.

The aggregate pair mean gap falls for 10 directions and rises for 10. Source
diagonal and external changes must be examined separately before proposing an
explanation for the direction pattern.

## Dependence and attribution limits

The four architecture results for the same dataset pair are not four
independent population/device experiments. A trained source model is reused
across targets, and target test records are reused across source models.

All external pairs have label-schema indicator `LS = 1`. Its distinct effect
cannot be estimated from these rows with an intercept. The device indicator
marks comparisons involving CODE-15%, confounding device coding with dataset
identity and its other differences. MIMIC demographic shift indicators use
published full-cohort demographics rather than exact selected-cohort metadata.

Consequently, the existing design does not establish a causal decomposition.
A nonsignificant test does not establish no population/device effect, and
replacing ANOVA with a larger regression does not repair unidentified effects.
Weighted composite scores remain optional descriptive sensitivity conventions.

## Data separation and model provenance

PTB-XL uses official patient folds; MIMIC and CODE have patient-aware split
policies. CPSC2018 and Georgia use recording-level surrogate IDs and therefore
do not establish patient independence. Unique recording identifiers cannot
exclude repeat patients. Cross-dataset waveform duplication remains unresolved
until an explicit exact/near-duplicate audit is completed.

The close observed ResNet1D/InceptionTime ordering has not been tested across
independent training seeds. Test-record bootstrap intervals would condition on
the fitted model and cannot replace that missing training variance.

Documented ECG-FM pretraining sources include four of the five datasets. This
is dataset-level exposure, not a completed record-overlap audit. Original
configuration, parameter-policy, test-metric and history exports were recovered
for all 20 source fits: each records seed 42, CUDA and completion. Original
ECG-FM parameter policies verify 399,872 frozen convolutional parameters and
89,977,989 trainable context/head parameters. The review's frozen-backbone-plus-
adapter description is inconsistent with this recovered policy.

Recovered source metric exports differ from canonical diagonal values by up
to approximately `2.0649e-5`. This is close consistency, not exact identity.
Six targeted original matrix prediction cells match their canonical metrics
and frozen-manifest record IDs/labels, providing stronger cell-level lineage
evidence. Full trained checkpoint binaries, all matrix predictions and the
exact rejected upload remain outside that verified scope. CODE is absent
from the checkpoint's documented named pretraining corpora; this supports a
separate CODE-target exposure analysis without proving no possible patient
intersection or removing source exposure.

The [artifact provenance record](artifact_provenance.md) distinguishes the
installed checkpoint's documented dataset exposure, archived source descriptions
and the still-unverified identity of the exact workshop upload and original run.

## Reproducibility and data governance

Frozen manifests, mapping tables, aggregate result tables and evaluation code
support table-level reproduction. Original run metadata and six targeted
prediction cells have been recovered; remaining waveforms, trained checkpoints
and prediction matrices retain their own access and provenance requirements.
New patient-aware intervals can now be computed for the verified cells, but
they do not establish all-cell coverage or training-seed variance. Local smoke
outputs verify execution only and must not be used as publication runs.

The project uses existing public-source datasets under their individual access
and reuse conditions. Source governance, consent and privacy information must
be cited from those datasets; this repository makes no new consent or approval
claim. Public availability does not automatically authorize redistribution of
every derived prediction or linked clinical record. Access-dependent artifacts
should be reconstructed by authorized users where release is restricted.

This retrospective benchmark has no established prospective clinical validity.
Claims about all ECG diagnoses, patient-level independence for every source,
causal shift attribution or a clinically validated diagnostic system exceed
the available evidence.

See the [response matrix](reviewer_response_matrix.md) and
[training handoff](training_handoff.md) for the evidence still required.
