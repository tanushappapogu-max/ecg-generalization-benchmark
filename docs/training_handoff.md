# Training handoff for the reviewer revision

Training is deferred. The no-training preparation produces an auditable run
design and explicit blockers; it does not claim the full sweep can start on
the current checkout.

## Prepared

- [Three-seed prospective design](../configs/revision/seed_sweep.json): seeds
  17, 42 and 2026, three from-scratch architectures, five sources, 45 source
  fits and 225 evaluation cells. Each source fit is evaluated on all five targets.
- [Read-only preflight](../scripts/revision_preflight.py): manifest/source hashes,
  all-record path checks, local run metadata classification, dependency inventory
  and unique seed-specific output directories. The tool never invokes training.
- [Local preflight result](../analysis_outputs/reviewer_revision/preflight_local.json):
  generated December 11, 2026 with the MIMIC root override below. This result is a
  snapshot of this machine, not a statement that a fresh clone includes waveforms.

```bash
python scripts/revision_preflight.py \
  --signal-root mimic_iv=data/raw/mimic_50k \
  --output output/reviewer_revision/preflight.json
```

The snapshot contains absolute local paths for provenance. Regenerate it in the
intended training environment; filesystem paths alone are not portable evidence.

## Data state observed without decoding waveforms

| Source | Frozen records | Path check | Required before training |
| --- | ---: | --- | --- |
| PTB-XL | 21,799 | Manifest's NumPy exports absent at the configured root | Supply the exact exports, or obtain official data and prepare a cohort-preserving WFDB manifest |
| CPSC2018 | 6,877 | Manifest's NumPy exports absent at the configured root | Supply exports or prepare the WFDB adapter from the matching release |
| Georgia | 10,344 | NumPy exports absent; local official WFDB tree has three missing headers and two missing signal files | Recover matching official-release files before validating the cohort-preserving WFDB adapter |
| MIMIC-IV-ECG | 50,000 | All 50,000 headers and their referenced files present under `data/raw/mimic_50k` | Confirm signal-level QC and release/cohort provenance; the path audit does not decode signals |
| CODE-15% | 50,000 | Required HDF5 containers absent at the configured root | Supply/extract matching archives, verify checksums, exam IDs and signal quality |

No downloads were launched for this handoff. Existing archive or raw metadata
files do not by themselves satisfy a manifest's input requirements.

The Georgia adapter attempt identified missing headers for `E03328`, `E04049`
and `E07412`; a header-reference scan also found missing signals for `E00010`
and `E08038`. Local alternate archive copies use different calibration/format
headers. They were not substituted into the official tree. Recover files from
the matching release and verify units/calibration rather than combining copies
solely because the record IDs match. The attempted adapter was not retained as
a validated replacement; the frozen manifest is unchanged.

## Provenance and settings to resolve

The inspected `data/week2/runs` entries contain two Georgia ECG-FM smoke runs
and data-only checks. A smoke checkpoint is not an original benchmark model,
and its predictions cannot supply published-result confidence intervals.

Original configuration, parameter-policy, training-history and diagonal-metric
artifacts have now been recovered for all 20 source fits under
`analysis_outputs/reviewer_revision/provenance_recovered/`. The Drive catalog
and provenance audit record their source identities and hashes. All source runs
record seed 42 and CUDA. The five configs per from-scratch architecture agree
on the recorded training/model settings:

| Architecture | Learning rate | Batch | Accumulation | Maximum epochs | Patience | Weight decay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet1D | 1e-3 | 32 | 1 | 50 | 10 | 1e-4 |
| InceptionTime | 1e-3 | 32 | 1 | 50 | 10 | 1e-4 |
| Transformer | 3e-4 | 16 | 1 | 50 | 10 | 1e-4 |
| ECG-FM | 1e-6 | 4 | 8 | 50 | 10 | 1e-4 |

Recovered ECG-FM policies verify 399,872 frozen convolutional parameters and
89,977,989 trained context/head parameters. This resolves the difference between
partially fine-tuned ECG-FM and the review's fully frozen-backbone description
for the recovered runs.

Proposed fixed-setting repetition configs are prepared in
`configs/revision/resnet1d.json`, `inception_time.json` and `transformer.json`.
Each records hashes of its five source configurations and separates known
training arguments from original CLI settings not recorded in those files.
The Transformer candidate uses its recovered 3e-4 learning rate and batch 16,
rather than silently taking the shared CLI's 1e-3/batch-32 defaults.

These are proposed repetition settings, not newly tuned models. The original
search/trial budget, omitted CLI settings, original checkpoint identities and
exact canonical-matrix lineage still require reconciliation. Recovered diagonal
metrics differ from canonical matrix diagonals by up to approximately 2.1e-5;
close agreement does not prove identical artifacts. Keep metadata recovery
separate from the claim that a particular checkpoint generated a particular
canonical matrix. The original seed is not automatically certified for reuse.

Freeze the selected settings, source-validation tuning policy and resolved
environment before comparing seeds. The prospective design now points to the
three proposed configs but remains explicitly blocked.

## Conditions for launching the later sweep

1. Resolve original run provenance and version differences, or explicitly label
   the revision as a new experiment with its own fixed settings.
2. Supply all five sources through validated manifests and verify signal-level
   QC, HDF5 membership, source release and mapping identities.
3. Complete/review the split and duplicate audit. Surrogate IDs in CPSC2018 and
   Georgia still cannot establish patient independence.
4. Freeze source-validation tuning, architecture configs, checkpoint selection,
   endpoints, seed list and uncertainty policy. Do not use target test performance
   to select settings.
5. Measure the intended accelerator's full-run throughput/memory and establish
   a compute budget. No runtime or GPU-hour estimate has been invented here.
6. Populate the readiness declarations with supporting evidence and change the
   design status to `READY_FOR_REVIEW`. Re-run preflight with `--fail-on-blocked`.
   This only marks the inputs ready for review; the tool still never launches jobs.

Retain the single original seed only if its config, mapping/split hashes and run
provenance match the chosen design. Otherwise budget all 45 source fits. ECG-FM
repetitions, subset and resampling ablations are separate additions, not hidden
inside that 45-fit count.
