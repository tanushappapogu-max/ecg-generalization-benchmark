<div align="center">

<h1>A Directional Benchmark for Cross-Dataset Generalization in 12-Lead ECG Classification</h1>

<p><strong>Label Harmonization and Descriptive Shift Indicators</strong></p>

<p><strong>IEEE BIBM 2026</strong></p>

<p>
  <a href="https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf"><img src="https://img.shields.io/badge/Paper-Proceedings_PDF-B31B1B" alt="Read the proceedings paper"></a>
  <a href="https://video.computer.org/BIBM26/3jK19aBOhQrWPWJHW6WT1y-S51224-vishwanath.mp4"><img src="https://img.shields.io/badge/Presentation-Watch_Video-2563EB" alt="Watch the presentation video"></a>
  <a href="docs/assets/ecg-research-poster.pdf"><img src="https://img.shields.io/badge/Poster-View_PDF-8C1515" alt="View the research poster"></a>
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
  <a href="#benchmark-definition"><img src="https://img.shields.io/badge/Datasets-5-053351?style=flat-square" alt="5 ECG datasets"></a>
  <a href="#results"><img src="https://img.shields.io/badge/Model_Families-4-664E82?style=flat-square" alt="4 model families"></a>
  <a href="#benchmark-pipeline"><img src="https://img.shields.io/badge/Train%E2%80%93Test_Evaluations-100-053351?style=flat-square" alt="100 train-test evaluations"></a>
</p>

<p>
  <a href="#paper-and-presentation">Paper &amp; video</a> ·
  <a href="#benchmark-pipeline">Pipeline</a> ·
  <a href="#research-poster">Poster</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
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
| Research poster | [View the full-resolution poster PDF](docs/assets/ecg-research-poster.pdf) |
| Official conference listing | [AI4BioSig program — paper S51224](https://www3.cs.stonybrook.edu/~bibm2026/BIBM2026_Workshop_Program_Full.html#ws51) |
| Paper PDF and original figures | [BIBM 2026 paper package](paper/README.md) |

The [local paper PDF](paper/bibm2026-paper.pdf) is the proceedings version.
The [paper package](paper/README.md) contains its four original figures.

## Research poster

**Decomposing Cross-Dataset Generalization Gaps in 12-Lead ECG Classification**

<p align="center">
  <a href="docs/assets/ecg-research-poster.pdf">
    <img src="docs/assets/ecg-research-poster.png" width="100%" alt="Research poster showing the benchmark workflow, four-model transfer heatmaps, cross-dataset AUROC summaries, endpoint sensitivity, limitations, and conclusions.">
  </a>
</p>

Click the poster to open the [full-resolution PDF](docs/assets/ecg-research-poster.pdf).

## Quick start

Inspect the paper's saved results without downloading ECGs or model weights:

```bash
git clone https://github.com/tanushappapogu-max/ecg-generalization-benchmark.git
cd ecg-generalization-benchmark
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis,test]'
python scripts/summarize_results.py
```

This validates all 100 baseline cells, prints the four-model summary, and writes
it and the four 5 × 5 matrices to `output/bibm2026/`. The
[analysis notebook](notebooks/bibm2026_results.ipynb) walks through the same saved
tables, including the matched-record endpoint analysis.

To calculate the optional descriptive composite score:

```bash
python -m src.evaluation.composite_score \
  --matrix output/bibm2026/inception_time_five_label_matrix.csv \
  --shift-table results/shift_metadata/shift_vectors.csv \
  --output output/bibm2026/inception_time_score.csv
```

For training, install `.[train,analysis,test]` and follow the
[reproduction guide](docs/reproducibility.md). The
[data guide](docs/data.md) covers access and waveform preparation.

## Benchmark definition

The five datasets are **PTB-XL, CPSC2018, Georgia, MIMIC-IV-ECG, and CODE-15%**.
Signals use the shared `(12, 5000)` representation: 12 leads, 10 seconds,
500 Hz, in millivolts. Lead order is
`I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`.
Model-specific normalization and ECG-FM windowing occur in the model pipeline.
See [the signal contract](src/data/signal_contract.py).

| Output | Benchmark label |
| --- | --- |
| `normal` | Source-specific normal/sinus-rhythm proxy |
| `af_afl` | Atrial fibrillation or flutter |
| `av_block_1` | First-degree atrioventricular block |
| `lbbb` | Left bundle branch block |
| `rbbb` | Right bundle branch block |

A recording can have multiple positive labels. Shared names do not make native
annotations clinically identical. The [mapping tables](data/label_mappings)
and [endpoint analysis](analysis_outputs/reviewer_posthoc_mapping/README.md)
document those differences.

### Frozen cohorts

These are the records in the committed manifests, rather than each dataset's
full release size.

| Dataset | Code identifier | Train | Validation | Test | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| PTB-XL | `ptbxl` | 17,418 | 2,183 | 2,198 | 21,799 |
| CPSC2018 | `cpsc2018` | 5,501 | 688 | 688 | 6,877 |
| Georgia | `georgia` | 8,275 | 1,035 | 1,034 | 10,344 |
| MIMIC-IV-ECG | `mimic_iv` | 40,000 | 5,000 | 5,000 | 50,000 |
| CODE-15% | `code_ii` | 40,000 | 5,000 | 5,000 | 50,000 |

`code_ii` is the historical code identifier for CODE-15%. The `week2` and `week3`
paths remain stable for compatibility with existing manifests and runs.
Patients stay within one split where patient IDs are available. CPSC2018 and
Georgia use recording-level surrogate IDs, which do not establish patient
independence. Reuse the frozen splits when reproducing the reference results.

## Results

| Model | Mean cross-dataset macro-AUROC |
| --- | ---: |
| ResNet1D | 0.9238 |
| InceptionTime | 0.9192 |
| ECG-FM | 0.8875 |
| Transformer | 0.8792 |

These values average each model's 20 ordered external transfers from the
`consensus_five_class` rows in the
[complete reference table](analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv).
They summarize the saved runs, without uncertainty across independent training
seeds. **The direct model comparison is between the three models trained from
scratch.** ECG-FM is a separate pretraining-exposure case study because its
pretraining included four benchmark datasets.

For source `i` and target `j`, the gap is `AUROC(i → i) − AUROC(i → j)`.
Negative gaps are retained. Normal-versus-abnormal and alternative-endpoint
analyses reuse fixed predictions; the paper's binary result does not come from
training a separate binary classifier.

Population, device, and label-schema indicators describe each transfer. The
optional weighted composite score is a sensitivity convention, without a causal
interpretation. Definitions are in [the shift methodology](results/shift_metadata/METHOD.md).
See the [analysis guide](analysis_outputs/README.md) for saved results,
prevalence checks, and input requirements.

## Repository guide

| Path | Contents |
| --- | --- |
| [paper/](paper/README.md) | Proceedings PDF, original figures, and provenance |
| [docs/assets/](docs/assets) | README figure preview and research poster |
| [src/](src) | Data preparation, four model families, training, evaluation, and the paper's sensitivity analyses |
| [data/](docs/data.md) | Frozen manifests, label mappings, and demographic metadata |
| [configs/ecg_fm/](configs/ecg_fm) | ECG-FM run defaults |
| [analysis_outputs/](analysis_outputs/README.md) | Complete four-model results and supporting audits |
| [results/shift_metadata/](results/shift_metadata/METHOD.md) | Directed shift indicators and definitions |
| [scripts/](scripts) | Summarize saved results and reproduce result plots |
| [notebooks/](notebooks/README.md) | Focused notebook for the BIBM result tables |
| [tests/](tests) | Synthetic-data checks for the retained benchmark code |
| [docs/](docs) | Data setup, reproduction instructions, and validation |
| [code15/](code15/README.md) | CODE-15% download helper |

Raw waveforms, pretrained weights, training checkpoints, and per-record
predictions are external artifacts. Obtain them through their original access
processes. The [paper package](paper/README.md) identifies the final publication;
plot reproductions write to `output/` and never replace its original figures.

## Scope and limitations

This repository supports the experiments reported in IEEE BIBM 2026. ECG-FM's
pretraining overlap, incomplete cross-dataset duplicate checks, source-specific
label definitions, and acquisition metadata remain limitations. No completed
second foundation-model comparison or causal shift decomposition is claimed.
This is research code, without clinical validation.

For test commands and their limits, see the [validation record](docs/validation.md).

## Citation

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
  pages     = {10545--10552},
  url       = {https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf}
}
```

Also record the repository commit used and cite the original datasets and
pretrained models separately.

## License and contributions

Original code and documentation use the [MIT License](LICENSE). The published
paper, third-party artwork, datasets, and pretrained models retain their own
terms. The code license does not relicense those materials.

See [Contributing](CONTRIBUTING.md) for changes and bug reports. Include the
command, Python version, relevant package versions, and a synthetic example.
