# Running the notebooks

These notebooks are the Colab workflows used to prepare and run the benchmark.
They call the Python code in `src/` and save checkpoints and results to Google
Drive. For a new local or server installation, start with the [repository
README](../README.md): the command-line tools do not depend on our original
Drive folder structure.

The notebooks are checked in without outputs. An empty output cell means the
saved output was cleared, not that an experiment passed or failed.

## Choose an entry point

| Notebook | What it runs | When to use it |
| --- | --- | --- |
| [run_benchmark.ipynb](run_benchmark.ipynb) | Four model families, each five-by-five evaluation matrix, pooled analysis, and the InceptionTime/ResNet1D binary ablations | One sequential Colab queue, including recovery of existing runs |
| [run_inception_time.ipynb](run_inception_time.ipynb) | InceptionTime training, matrix, analysis, and binary ablation | A dedicated runtime for this architecture |
| [run_resnet1d.ipynb](run_resnet1d.ipynb) | ResNet1D training, matrix, analysis, and binary ablation | A dedicated runtime for this architecture |
| [run_transformer.ipynb](run_transformer.ipynb) | Transformer training, matrix, analysis, and binary ablation | A dedicated runtime for this architecture |
| [run_ecg_fm.ipynb](run_ecg_fm.ipynb) | ECG-FM fine-tuning, matrix, analysis, and binary ablation; shared CODE-15% preparation | A dedicated runtime for ECG-FM or preparation of missing CODE archives |
| [overlap_audit_and_ecg_founder.ipynb](overlap_audit_and_ecg_founder.ipynb) | Directional waveform-overlap audit and a separate ECGFounder five-by-five comparison | Additional analyses once the manifests and waveforms are ready |

Use either the combined queue or the architecture workers for a given set of
five-label runs. They share checkpoint locations, so running both at once can
make two processes write to the same experiment. Workers for different
architectures can run on separate runtimes after the shared data preparation
finishes.

The combined queue's binary ablation includes two architectures. Each worker
also supports its own architecture's binary run. The workers write their binary
outputs to the later `REVIEWER_V2` directories; the combined queue retains its
original directories. Check the configuration and output directory before
combining results from these workflows.

## What you need first

- **Google Colab and a writable Google Drive project.** The notebooks mount
  Drive and depend on `google.colab`; they are not ordinary local Jupyter
  notebooks. Set `PROJECT_ROOT_OVERRIDE` in the controls cell to your project
  directory. Leaving it empty searches for the original team folder, `LSTS ECG
  Generalization Benchmark — START HERE`.
- **The five frozen manifests and their waveform files.** The manifest rows
  identify which records, labels, and splits to use. A manifest alone is not a
  waveform dataset. Obtain each dataset through its source's access process;
  restricted MIMIC-IV-ECG records are not distributed with this repository.
  See the repository README for data preparation and access details.
- **A CUDA GPU for full training.** The notebooks stop full runs without one.
  Start with smoke mode to check imports, records, and model execution. Smoke
  mode still stages data and downloads model weights; it is not a small,
  offline example.
- **Enough runtime disk and Drive storage.** The combined queue and workers
  require at least 120 GB of free local space before full local staging when
  MIMIC is not already staged. This is a preflight threshold, not an estimate
  of total storage for all waveforms, checkpoints, caches, and predictions.
  Check the available space before launching a long run.
- **Network access to the code and model dependencies.** The notebooks clone
  the repository and install its training dependencies. ECG-FM additionally
  uses `fairseq-signals` and the `wanglab/ecg-fm` pretrained checkpoint.
  ECGFounder downloads its official code at a pinned commit and the
  `PKUDigitalHealth/ECGFounder` checkpoint. These downloads can be large.
- **Repository access when required.** The active notebooks optionally read a
  `GITHUB_TOKEN` from Colab Secrets. Supply one only if your checkout needs
  authentication, with read access to the repository. Do not paste credentials
  into notebook cells or commit saved authentication output.

## Prepare your Drive layout

Use the following structure beneath `PROJECT_ROOT_OVERRIDE`. The dataset
directory names may have suffixes, but must begin with the prefixes shown.
Avoid multiple directories with the same prefix: the notebooks select the
first matching directory.

```text
your-project/
├── 01_DATASETS/
│   ├── 01_PTB_XL/
│   ├── 02_CPSC_2018/
│   ├── 03_GEORGIA_12_LEAD/
│   ├── 04_MIMIC_IV_ECG/
│   └── 05_CODE_15_PERCENT/
├── 02_CODE_AND_NOTEBOOKS/
│   └── 03_ECG_FM_TRAINING_AND_EVALUATION/
│       └── manifests/
│           ├── ptbxl_week2.csv
│           ├── cpsc2018_week2.csv
│           ├── georgia_week2.csv
│           ├── mimic_iv_week2.csv
│           └── code_ii_week2.csv
└── 03_RESULTS_AND_MODEL_OUTPUTS/
```

Place waveform files beneath the corresponding dataset directory, preserving
each manifest's `signal_path` convention. The notebooks handle the original
NumPy signal directories, Georgia archive parts, MIMIC waveform shards, and
CODE HDF5 archives. If your files use a different layout, adapt the root-resolution
cell or use the Python command-line tools with explicit roots.

Manifests are resolved from the shared manifest directory first, then the
dataset folder, then `data/week2/` in the cloned repository. The selected paths
are printed during preparation. Check them before a full run, especially if
you have older manifests in Drive.

## Run in this order

1. Open your chosen notebook in Colab and select a GPU runtime. Review the
   controls, set `PROJECT_ROOT_OVERRIDE`, and leave `MODE = "smoke"` for the
   first run. Every active notebook now defaults to smoke mode.
2. Run all cells from the top. Review the data-readiness report and resolve
   missing files, blocked datasets, or unwritable output locations. When using
   workers, finish the ECG-FM worker's shared CODE preparation before starting
   the other workers.
3. After the smoke audit passes, set `MODE = "full"` and
   `REQUIRE_ALL_FIVE_DATASETS = True`, then run from the top again. The combined
   queue permits partial data in its initial controls; enable the five-dataset
   requirement for a complete benchmark.
4. Inspect the final completion-audit CSV as well as the printed status.
   `SMOKE_AUDIT_COMPLETE` confirms setup only. `CURRENT_PARTIAL_RUN_COMPLETE`
   means some requested datasets were unavailable. The full-run success status
   applies to the notebook's configured architectures and analyses, not every
   possible experiment in this repository.
5. Run `overlap_audit_and_ecg_founder.ipynb` when the same frozen manifests and
   waveforms are ready. Inspect the overlap matches and removal summaries
   separately from the ECGFounder results. Its default evaluation uses the
   original manifests; generating filtered manifests does not automatically
   apply them to that matrix.

For the queue and workers, `SHIFT_TABLE_OVERRIDE` can point to your shift-vector
table. The default is `results/shift_metadata/shift_vectors.csv` in the cloned
repository. Keep the table consistent with the datasets and preprocessing you
actually used.

## Resume and find the outputs

The active notebooks separate smoke and full outputs beneath
`03_RESULTS_AND_MODEL_OUTPUTS/`. Training and matrix outputs use
`MASTER_COLAB_RUNS/<mode>/`; the overlap/ECGFounder notebook uses
`FINAL_2_EXPERIMENTS/<mode>/`.

If a Colab session ends, reconnect and run the notebook from the top. Completed
artifacts are checked before reuse, and the training commands resume from
saved checkpoints. Keep both the best and latest checkpoints. A checkpoint on
its own is not a completed experiment: final held-out metrics and predictions
must also be present.

Some output folder and audit filenames still contain the original team-member
names or `week2`/`week3` labels. They are preserved so existing checkpoints and
analysis paths remain usable. The notebook filenames and introductions now use
the architecture or analysis name.

The notebook setup cells fetch the repository's current `main` and print the
commit. Record that commit with your run configuration and outputs. An old
notebook opened from Drive can still contain old orchestration cells even when
it installs newer Python code, so start from the notebook in the checkout you
intend to use.

## Archived notebooks

The [archive](archive/) contains the early preparation experiments, data-loader
and training prototypes, the original complete-run orchestrator, and the first
ECG-FM workflows. They are retained to make the development history and
historical artifacts understandable. They depend on the original Drive paths
and may contain superseded or exploratory steps; use the active workflows for
new experiments.

| Archived notebook | Original role |
| --- | --- |
| [data_preparation_legacy.ipynb](archive/data_preparation_legacy.ipynb) | Initial Colab dataset preparation and inspection |
| [dataset_loader_legacy.ipynb](archive/dataset_loader_legacy.ipynb) | Standalone dataset-loader prototype |
| [training_harness_legacy.ipynb](archive/training_harness_legacy.ipynb) | Standalone training-loop prototype |
| [georgia_preprocessing_and_checkpoint.ipynb](archive/georgia_preprocessing_and_checkpoint.ipynb) | Georgia preprocessing and initial ECG-FM checkpoint check |
| [ecg_fm_training_legacy.ipynb](archive/ecg_fm_training_legacy.ipynb) | Early ECG-FM training from a Drive code bundle |
| [full_benchmark_legacy.ipynb](archive/full_benchmark_legacy.ipynb) | Original full-run queue, superseded by `run_benchmark.ipynb` |
