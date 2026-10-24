# Reproducing the benchmark

There are three levels of reproduction here: recomputing summaries from saved
tables, rescoring saved per-record predictions, and repeating model training.
The first works from a clone. The other two need external artifacts. Keep your
outputs separate from the committed reference tables until you have compared
them.

## Install and record your environment

Follow the root README's virtual-environment setup, then install:

```bash
python -m pip install -e '.[train,analysis,test]'
python -m pytest -q
mkdir -p output/environment
python --version > output/environment/python.txt
python -m pip freeze > output/environment/packages.txt
git rev-parse HEAD > output/environment/commit.txt
```

The dependency declarations specify supported minimums, not an exact recreation
of the original GPU environment. Record your resolved versions, CUDA/PyTorch
build, device, dataset releases, and checkpoint identity with the run. Use a
PyTorch installation appropriate to your hardware before launching training.

## 1. Recompute saved-table results

The [analysis guide](../analysis_outputs/README.md) includes a short command to
reproduce the four-model cross-dataset means. The root README's composite-score
example uses a complete saved InceptionTime matrix and the committed shift
table. Neither requires waveforms or a GPU.

Rebuild the current manuscript figures with the commands in
[paper_submission/README.md](../paper_submission/README.md). The generators use
committed analysis tables and write to the current manuscript's figure folder.
Review any changed figures before committing them. The older
[paper_figures](../paper_figures/README.md) generator reproduces a different,
earlier result snapshot.

## 2. Prepare manifests and waveforms

Follow [data.md](data.md). The examples below assume the committed NumPy/WFDB/
HDF5 layout under `data/raw/`. If you created adapted WFDB manifests, substitute
`data/artifacts/local_manifests` for `data/week2` in the commands.

Run a data-only ECG-FM input check before downloading its model:

```bash
python -m src.training.ecg_fm_pipeline \
  --manifest data/week2/ptbxl_week2.csv \
  --signal-root data/raw/ptbxl \
  --output-dir output/data_check/ptbxl \
  --data-only
```

This uses real waveform files and checks the input path. It does not train an
ECG-FM model or prove every waveform in the dataset is valid.

## 3. Train one source model

First run a small CPU smoke check:

```bash
python -m src.training.baseline_pipeline \
  --architecture resnet1d \
  --manifest data/week2/ptbxl_week2.csv \
  --signal-root data/raw/ptbxl \
  --output-dir output/smoke/resnet1d/ptbxl \
  --device cpu --num-workers 0 --smoke-test
```

A smoke result checks execution; it is not a benchmark result. For a full run
on a CUDA machine, use a separate output directory:

```bash
python -m src.training.baseline_pipeline \
  --architecture resnet1d \
  --manifest data/week2/ptbxl_week2.csv \
  --signal-root data/raw/ptbxl \
  --output-dir data/week2/runs/resnet1d/ptbxl \
  --device cuda --seed 42 --epochs 50 --patience 10 --resume
```

Repeat for each source dataset, changing the manifest, waveform root, and
dataset directory under the same architecture. `inception_time` and
`transformer` use the same entry point. Consult `--help` and the relevant
architecture notebook for the settings used by that workflow; defaults shared
by a CLI are not a substitute for a saved run configuration.

Each source run writes `run_config.json`, `parameter_policy.json`, training
history, best/latest checkpoints, and held-out metrics/predictions. Checkpoint
selection uses validation performance. Keep `last_checkpoint.pt` to resume an
interrupted run and `best_checkpoint.pt` for evaluation. Do not reuse a smoke
directory for a full experiment.

### ECG-FM

ECG-FM additionally requires the official
[fairseq-signals implementation](https://github.com/Jwoo5/fairseq-signals) and
the pretrained checkpoint used by the experiment. The Colab setup is in
[run_ecg_fm.ipynb](../notebooks/run_ecg_fm.ipynb). Follow that setup or prepare
an equivalent environment, record the external code revision/checkpoint, then
run:

```bash
python -m src.training.ecg_fm_pipeline \
  --manifest data/week2/ptbxl_week2.csv \
  --signal-root data/raw/ptbxl \
  --pretrained-checkpoint /path/to/mimic_iv_ecg_physionet_pretrained.pt \
  --output-dir data/week2/runs/ecg_fm/ptbxl \
  --device cuda --seed 42 --freeze-feature-extractor --resume
```

The convolutional feature extractor is frozen; the context encoder and
classification head are fine-tuned. Five-second windows are combined into a
recording-level prediction by averaging logits. See
[src/models/ecg_fm.py](../src/models/ecg_fm.py) and
[configs/ecg_fm/run_defaults.json](../configs/ecg_fm/run_defaults.json).
Installing the repository's `train` extra alone does not install
`fairseq-signals` or fetch pretrained weights.

## 4. Evaluate every source on every target

After training all five ResNet1D source models:

```bash
python -m src.evaluation.baseline_matrix \
  --architecture resnet1d \
  --source-runs-root data/week2/runs/resnet1d \
  --manifest-root data/week2 \
  --signal-root ptbxl=data/raw/ptbxl \
  --signal-root cpsc2018=data/raw/cpsc2018 \
  --signal-root georgia=data/raw/georgia \
  --signal-root mimic_iv=data/raw/mimic_iv \
  --signal-root code_ii=data/raw/code15 \
  --output-dir data/week3/results/resnet1d \
  --device cuda --fail-on-missing
```

`--source-runs-root` must contain a directory for each dataset, with its
`best_checkpoint.pt`. The evaluator does not train models or change splits.
It writes the long-form matrix, a source-by-target matrix, a completion summary,
and per-record predictions under `predictions/<source>__to__<target>/`.
`--fail-on-missing` makes missing cells a failure instead of accepting a partial
benchmark. Check for 25 completed and zero blocked cells per architecture.

For ECG-FM, use `src.evaluation.ecg_fm_matrix` with the same dataset/root
arguments and `--pretrained-checkpoint`; omit `--architecture`. For a different
baseline, change `--architecture` and both architecture-specific directories.

## 5. Pool the matrices and run follow-up analyses

Once all four matrices exist:

```bash
python -m src.evaluation.week3_analysis \
  --matrix resnet1d=data/week3/results/resnet1d/resnet1d_five_label_matrix_long.csv \
  --matrix inception_time=data/week3/results/inception_time/inception_time_five_label_matrix_long.csv \
  --matrix transformer=data/week3/results/transformer/transformer_five_label_matrix_long.csv \
  --matrix ecg_fm=data/week3/results/ecg_fm/ecg_fm_five_label_matrix_long.csv \
  --shift-table results/shift_metadata/shift_vectors.csv \
  --output-dir output/pooled_analysis \
  --bootstrap-replicates 1000 --seed 42
```

The analysis reads prediction directories next to the matrix files for
prediction-level bootstrap intervals. Preserve that layout. Missing prediction
artifacts cannot be reconstructed from a mean AUROC table. Check the output
summary and bootstrap outputs separately; a table-level analysis can run even
when predictions are unavailable.

For the prevalence/calibration audit, use the tree layout and command in the
[analysis guide](../analysis_outputs/README.md). That audit expects architecture
directories directly above the pair directories, without the matrix runner's
extra `predictions/` level; arrange a separate input tree or links to the
existing predictions accordingly.

Binary classifier training uses `src.training.binary_ablation_pipeline` and
`src.evaluation.binary_matrix`. Endpoint rescoring uses
`src.evaluation.posthoc_binary_from_predictions` or
`src.evaluation.posthoc_mapping_sensitivity`. These answer different questions:
keep retrained binary experiments separate from transformations of saved
five-label outputs.

## Common problems

| Symptom | What to check |
| --- | --- |
| `No module named src` | Activate the environment, install the project with `pip install -e ...`, and run from the checkout when using relative data paths. |
| Missing `signals/*.npy` | The committed manifest points to older NumPy exports. Supply those exports or create a WFDB-adapted manifest using the data guide. |
| MIMIC files not found | The waveform root should be above the manifest's `files/` directory. |
| CODE exam ID not found | The manifest points to an exam ID inside an HDF5 archive; confirm the archive filename and ID arrays match. |
| CUDA unavailable | Use the intended GPU environment for full runs; use `--device cpu --num-workers 0` for a small smoke check. |
| `fairseq-signals` missing | Complete ECG-FM's external setup; the ordinary training extra is not sufficient. |
| A matrix has blocked cells | Inspect `matrix_summary.json` and each row's `detail`; do not average away missing cells. |
| AUROC undefined | Check positive/negative counts, labels, and splits before treating a metric as a model failure. |
