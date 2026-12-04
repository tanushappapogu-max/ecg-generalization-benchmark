<div align="center">

<h1>A Directional Benchmark for Cross-Dataset Generalization in 12-Lead ECG Classification</h1>

<p><strong>Label Harmonization and Descriptive Shift Indicators</strong></p>

<p><strong>IEEE BIBM 2026</strong></p>

<p>
  <a href="https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf"><img src="https://img.shields.io/badge/Paper-Proceedings_PDF-B31B1B" alt="Read the proceedings paper"></a>
  <a href="https://video.computer.org/BIBM26/3jK19aBOhQrWPWJHW6WT1y-S51224-vishwanath.mp4"><img src="https://img.shields.io/badge/Presentation-Watch_Video-2563EB" alt="Watch the presentation video"></a>
  <a href="https://www3.cs.stonybrook.edu/~bibm2026/BIBM2026_Workshop_Program_Full.html#ws51"><img src="https://img.shields.io/badge/IEEE_BIBM-Conference_Program-00629B" alt="View the official conference program"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-555555" alt="Cite this work"></a>
</p>

<p>
  Siddharth Vishwanath<sup>*</sup>, Tanush Appapogu<sup>*</sup>,
  Sydney Ma<sup>†</sup>, Leslie Chung<sup>†</sup>, Kiran Nijjer
</p>

<p>
  <a href="https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf">
    <img src="https://identity.stanford.edu/wp-content/uploads/sites/3/2020/06/wordmark-full-nospace-red.png" width="260" alt="Stanford University">
  </a>
</p>

<p><strong>Stanford University</strong><br>
<sub>Author affiliation as listed in the published paper.</sub></p>

<p><sup>*</sup> Co-first authors. <sup>†</sup> Co-second authors.</p>

<p>
  <a href="#what-the-benchmark-holds-fixed"><img src="https://img.shields.io/badge/Datasets-5-053351?style=flat-square" alt="5 ECG datasets"></a>
  <a href="#results-and-how-to-read-them"><img src="https://img.shields.io/badge/Model_Families-4-664E82?style=flat-square" alt="4 model families"></a>
  <a href="#benchmark-pipeline"><img src="https://img.shields.io/badge/Train%E2%80%93Test_Evaluations-100-053351?style=flat-square" alt="100 train-test evaluations"></a>
</p>

<p>
  <a href="#paper-and-presentation">Paper &amp; video</a> ·
  <a href="#benchmark-pipeline">Pipeline</a> ·
  <a href="#quick-start-no-ecg-downloads">Quick start</a> ·
  <a href="#results-and-how-to-read-them">Results</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

## Introduction

How well does an ECG classifier work when the hospital, patient population, and
labeling system change? This repository studies that question by training on one
dataset at a time and evaluating on five datasets under a shared signal and label
format.

The benchmark compares **ResNet1D, InceptionTime, a 1D Transformer, and ECG-FM**
on PTB-XL, CPSC2018, Georgia, MIMIC-IV-ECG, and CODE-15%. Each model has a 5 × 5
source-to-target evaluation matrix. The diagonal measures performance on the
source dataset's held-out test set; the other cells measure transfer to another
dataset.

You can inspect the saved results and run the table-based analyses without
downloading ECG waveforms. Repeating training requires the original data and,
for ECG-FM, its pretrained checkpoint and model dependencies.

## Benchmark pipeline

<p align="center">
  <a href="paper/figures/fig1_methods_pipeline.pdf">
    <img src="docs/assets/bibm2026-methods-pipeline.png" width="100%" alt="Benchmark pipeline: five ECG datasets; harmonize signals and labels; train four model families; evaluate all source-target directions; describe dataset shifts and test endpoint definitions; report performance.">
  </a>
</p>

Five datasets, four model families, and **100 source-to-target evaluations**.
Each model's 5 × 5 matrix includes five within-dataset tests and 20 external
transfers. This is Figure 1 from page 4 of the proceedings paper. Click the
figure for the [original vector figure](paper/figures/fig1_methods_pipeline.pdf).

## Paper and presentation

The paper is available in the **2026 IEEE International Conference on
Bioinformatics and Biomedicine (BIBM)** proceedings and was presented at the
**AI4BioSig workshop** (paper **S51224**).

| Resource | Link |
| --- | --- |
| Published paper | [Read the proceedings PDF](https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf) |
| Recorded presentation | [Watch the presentation](https://video.computer.org/BIBM26/3jK19aBOhQrWPWJHW6WT1y-S51224-vishwanath.mp4) |
| Official conference listing | [AI4BioSig program — paper S51224](https://www3.cs.stonybrook.edu/~bibm2026/BIBM2026_Workshop_Program_Full.html#ws51) |
| Manuscript source and figure builds | [Submission package](paper_submission/README.md) |

The proceedings PDF above is the published version. The manuscript sources in
this repository retain a different working title and an anonymous author block.

## Where to start

| If you want to… | Start here |
| --- | --- |
| Try an analysis on your laptop | [Quick start](#quick-start-no-ecg-downloads) |
| Read the paper or watch the talk | [Paper and presentation](#paper-and-presentation) |
| Build the manuscript and figures | [Submission package](paper_submission/README.md) |
| Find the current results and their provenance | [Analysis guide](analysis_outputs/README.md) |
| Set up the datasets | [Data guide](docs/data.md) |
| Train and evaluate from the command line | [Reproduction guide](docs/reproducibility.md) |
| Run the experiments in Colab | [Notebook guide](notebooks/README.md) |
| Extend the benchmark | [Contributing](CONTRIBUTING.md) |

## Quick start: no ECG downloads

Use Python 3.11 or newer. Run these commands from a terminal; after cloning, keep
the repository root as your working directory.

```bash
git clone https://github.com/tanushappapogu-max/ecg-generalization-benchmark.git
cd ecg-generalization-benchmark
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[analysis,test]'
```

The shell examples use Bash or zsh, or WSL on Windows. The commands below use
`python` from the activated environment.

Compute the composite score for the saved InceptionTime matrix:

```bash
python -m src.evaluation.composite_score \
  --matrix paper_figures/source_data/inception_time_five_label.csv \
  --shift-table results/shift_metadata/shift_vectors.csv \
  --output output/quickstart/inception_time_score.csv
```

This writes one row for each of the 20 cross-dataset directions, including the
source AUROC, transfer AUROC, generalization gap, shift weight, and composite
score. It uses committed CSVs, runs on CPU, and does not load a model. The
`output/` folder is ignored by Git so you can experiment without changing the
reference results.

Run the small analysis checks:

```bash
python -m pytest -q tests/test_composite_score.py tests/test_prevalence_calibration_audit.py
```

For the complete test suite and training utilities, install the training extra:

```bash
python -m pip install -e '.[train,analysis,test]'
python -m pytest -q
```

The tests use small fixtures and synthetic signals; they do not reproduce the
full training runs. ECG-FM's external `fairseq-signals` implementation and
pretrained weights are separate setup steps, described in the
[reproduction guide](docs/reproducibility.md).
The [validation record](docs/validation.md) lists the locally checked environment
and the limits of those checks.

## What the benchmark holds fixed

Signals are represented as `float32` arrays with shape **(12, 5000)**: 12 leads,
10 seconds, 500 Hz, in millivolts. Lead order is
`I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`. The shared preprocessing
code reorders leads, converts units, resamples, and pads or truncates recordings.
Model-specific normalization and ECG-FM windowing happen in the model input
pipeline. See [signal_contract.py](src/data/signal_contract.py).

The five output columns always appear in this order:

| Column | Benchmark label |
| --- | --- |
| `normal` | Normal/sinus-rhythm proxy, defined separately for each source |
| `af_afl` | Atrial fibrillation or flutter, where available in the source labels |
| `av_block_1` | First-degree atrioventricular block |
| `lbbb` | Left bundle branch block |
| `rbbb` | Right bundle branch block |

This is a multilabel task: a recording can have more than one positive label.
The common names do not make the source annotations clinically identical. The
mapping tables in [data/label_mappings](data/label_mappings) and the
[mapping-sensitivity analysis](analysis_outputs/reviewer_posthoc_mapping/README.md)
make those differences explicit.

### Frozen cohorts

These counts come from the committed training manifests, not the size of each
original dataset release.

| Dataset | Code identifier | Train | Validation | Test | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| PTB-XL | `ptbxl` | 17,418 | 2,183 | 2,198 | 21,799 |
| CPSC2018 | `cpsc2018` | 5,501 | 688 | 688 | 6,877 |
| Georgia | `georgia` | 8,275 | 1,035 | 1,034 | 10,344 |
| MIMIC-IV-ECG | `mimic_iv` | 40,000 | 5,000 | 5,000 | 50,000 |
| CODE-15% | `code_ii` | 40,000 | 5,000 | 5,000 | 50,000 |

`code_ii` is the historical internal identifier for CODE-15%; it does not refer
to another dataset. We keep it, along with the `week2` and `week3` artifact
names, so existing checkpoints and predictions remain compatible.

Patient IDs are used to keep patients within a single split where they are
available. CPSC2018 and Georgia use recording-level surrogate IDs in these
manifests, so the same check cannot establish patient independence for those
two datasets. Do not generate a new random split when reproducing the saved
benchmark.

## Results and how to read them

The complete four-model reference is the `consensus_five_class` subset of
[posthoc_mapping_matrix_long.csv](analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv).
It contains 25 cells per model. Averaging the 20 off-diagonal macro-AUROCs gives:

| Model | Mean cross-dataset macro-AUROC |
| --- | ---: |
| ResNet1D | 0.9238 |
| InceptionTime | 0.9192 |
| ECG-FM | 0.8875 |
| Transformer | 0.8792 |

These are summaries of the saved runs. They are not estimates across repeated
training seeds. Macro-AUROC averages the five label-specific AUROCs; the
cross-dataset mean gives each ordered source-to-target cell equal weight.

For source `i` and target `j`, the generalization gap is
`AUROC(i → i) − AUROC(i → j)`. A positive gap means performance fell on the
external dataset. A negative gap is possible and is retained.

The optional composite score uses population (`PS`), device (`DS`), and
label-schema (`LS`) indicators:

```text
w(i,j) = PS(i,j) + 2 × DS(i,j) + 3 × LS(i,j)
Score  = clip(CD × (1 − mean(gap(i,j) / (w(i,j) + 1))), 0, 1)
```

Here `CD` is the mean off-diagonal macro-AUROC. The weights are a descriptive
benchmark convention; they do not identify how much of a performance drop was
caused by demographics, hardware, or labeling. Definitions and provenance are
in [results/shift_metadata/METHOD.md](results/shift_metadata/METHOD.md).

The repository also includes post-hoc binary endpoint, label-mapping, and
prevalence/calibration analyses. These reuse saved predictions. In particular,
source-prevalence-weighted average precision changes case weights while holding
scores fixed; it is neither target recalibration nor a causal shift estimate.
See the [analysis guide](analysis_outputs/README.md) for inputs and boundaries.

## Repository layout

```text
src/
  data/                 Dataset preparation, manifests, signal loading, and QC
  models/               Model definitions and foundation-model adapters
  training/             Source-dataset training and binary-ablation pipelines
  evaluation/           Transfer matrices, scores, and sensitivity audits
configs/                Training defaults and label-mapping variants
data/
  week2/                Frozen cohort manifests and available QC summaries
  label_mappings/       Source-label mapping tables
  shift_metadata/       Aggregate demographic inputs
analysis_outputs/       Saved analyses used for the current manuscript
results/shift_metadata/ Directed dataset-pair indicators and methodology
notebooks/              Colab runners, with older prototypes in archive/
paper_submission/       Current manuscript package, generators, and older drafts
paper_figures/          Earlier three-model figure snapshot and source exports
code15/                 CODE-15% download helper and candidate metadata
tests/                  Automated checks using small fixtures
docs/                   Data setup, reproduction, and sampler documentation
deliverables/           Historical editable workflow presentations
```

Raw waveforms, downloaded checkpoints, training runs, and per-record prediction
files are not bundled with the repository. Paths in a manifest are relative to
the waveform root you pass to a command. The [data guide](docs/data.md) shows
the expected directory structure and original data sources.

## Manuscript source and figures

Use [paper_submission/ai4biosig2026](paper_submission/ai4biosig2026) for the
maintained manuscript source. Its README explains compilation and the included
assets. For the published paper, use the [proceedings PDF](https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf).
Earlier drafts are retained under `paper_submission/archive/` because they
contain distinct writing and should not be mistaken for the current paper.

The current submission figures are built from the later four-model analysis
tables. `paper_figures/` is an earlier snapshot with three completed model
matrices and one retrained binary ablation; its completeness report is specific
to that snapshot. Use the submission guide when updating the current paper.

## Scope and remaining research limitations

The repository contains the code and saved results for the main comparison;
it does not contain every artifact needed to rerun training from scratch.
Waveform access, checkpoint access, and external model setup are still required.

ECG-FM's pretraining exposure overlaps benchmark sources. The repository has
code for a waveform-overlap audit and an ECGFounder comparison, but does not
include completed results establishing either a comprehensive overlap audit
or a second foundation-model comparison with verified disjoint pretraining.
Those are open research items, not completed experiments. The
[revision status](analysis_outputs/pi_revision/REVISION_STATUS.md) records the
distinction. This is research code, not a validated clinical system.

## Citation

If you use this benchmark in your research, please cite the published paper:

```bibtex
@inproceedings{vishwanath2026directional,
  title     = {A Directional Benchmark for Cross-Dataset Generalization in
               12-Lead {ECG} Classification: Label Harmonization and
               Descriptive Shift Indicators},
  author    = {Vishwanath, Siddharth and Appapogu, Tanush and Ma, Sydney
               and Chung, Leslie and Nijjer, Kiran},
  booktitle = {2026 IEEE International Conference on Bioinformatics and
               Biomedicine (BIBM)},
  year      = {2026},
  url       = {https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf}
}
```

For reproducibility, also record the repository commit and manuscript version
used. Cite the original datasets and pretrained models separately; their
attribution and access terms still apply.

## License and questions

The project's original code and its documentation are available under the
[MIT License](LICENSE). Dataset files and metadata, pretrained model weights,
and third-party templates retain their original terms; the code license does
not relicense those materials.

For a bug report, include the command, Python version, relevant package
versions, and the error message. A small synthetic example is more useful than
an ECG data upload. See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run
before proposing a change.
