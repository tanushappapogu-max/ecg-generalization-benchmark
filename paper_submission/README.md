# Manuscript and submission files

The current manuscript is [ai4biosig2026/main.tex](ai4biosig2026/main.tex), an
anonymous IEEE conference paper titled *A Directional, Attribution-Based
Benchmark for Cross-Dataset Generalization in 12-Lead ECG Classification*.
Start there. The drafts in [archive](archive/README.md) record earlier writing
and results; they are not alternate submission entry points.

## Compile the paper

The `ai4biosig2026` directory is self-contained. Upload its contents to a blank
Overleaf project, select `main.tex`, and use pdfLaTeX. It needs the standard
`IEEEtran` class and the packages listed in the preamble; these are provided by
normal TeX Live installations and Overleaf. References are embedded in the
source, so there is no separate bibliography file or BibTeX step.

Locally, with TeX Live and `latexmk` installed:

```bash
cd paper_submission/ai4biosig2026
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Tectonic is another supported route, run from the repository root:

```bash
mkdir -p output/submission
tectonic --outdir output/submission paper_submission/ai4biosig2026/main.tex
```

Do not upload the whole repository to Overleaf. The analysis tables, notebooks,
historical drafts, and figure scripts are useful for reproduction but are not
part of the manuscript build.

## Create the upload ZIP

These commands need only Python's standard library. The first checks that every
referenced figure exists inside the current project; it does not compile LaTeX.
The second packages the manuscript, its README, and the four figures it uses.

```bash
python3 paper_submission/package_submission.py --check
python3 paper_submission/package_submission.py
```

The ZIP is written to `output/submission/ai4biosig2026-overleaf.zip`. Generated
packages and LaTeX build files should stay out of Git. The source files are the
record of what was submitted, so commit those when making a revision.

## Rebuild the figures

Install the repository's analysis dependencies first. From the repository root:

```bash
python3 paper_submission/generate_submission_figures.py
```

This writes the four PDFs directly into `ai4biosig2026/figures`. To try a styling
change without replacing the current figures, use `--output-dir
output/submission/figure-preview`; add `--png` for PNG previews of the result
plots. The methods diagram can also be rebuilt on its own:

```bash
python3 paper_submission/generate_methods_figure.py
```

| Figure | Source |
| --- | --- |
| `methodsfig.pdf` | A vector drawing of the documented workflow; see `generate_methods_figure.py`, `src/data/signal_contract.py`, and `src/models/ecg_fm.py` |
| `fig2_four_model_heatmaps.pdf` | `analysis_outputs/reviewer_posthoc_binary/posthoc_binary_matrix_long.csv`, using `max_abnormal` rows and five-label macro-AUROC |
| `fig3_generalization_summary.pdf` | The same 100-cell table; panel A compares the three models trained from scratch, and panel B pools external targets across all four families |
| `fig4_revision_sensitivity.pdf` | `analysis_outputs/reviewer_posthoc_binary/posthoc_binary_summary.csv` and `analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_model_summary.csv` |

These scripts redraw saved results. They do not train models, rerun predictions,
or complete additional experiments.

## What was checked

The current source compiled successfully with both the desktop LaTeX compiler
and Tectonic on October 24, 2026. The PDF pages were rendered for a visual check;
figure files resolve locally and there are no undefined references or missing
assets in that build. Recompile after editing the manuscript or figures.
The final Tectonic build is eight pages. Figures 3 and 4 span both columns so
their two-panel plots remain legible; their data and captions are unchanged.

The earlier source referenced an external `Figures/figures/methodsfig.pdf` that
was absent from the repository. The current project includes a new vector
diagram generated from the documented pipeline. Its caption and model paragraph
also now describe ECG-FM's implemented freeze policy accurately: the convolutional
feature extractor is frozen, while the context encoder and classification head
are fine-tuned. Numerical results were not changed during repository cleanup.

## Before uploading to the submission system

Confirm the venue's current page limit, template, and anonymity requirements
against its submission instructions. A successful local build does not confirm
those requirements, and this repository does not submit anything for you.

Review [the PI revision audit](../analysis_outputs/pi_revision/REVISION_STATUS.md)
alongside the manuscript. A complete cross-dataset waveform duplicate audit and
a second foundation model with disjoint pretraining data remain unfinished.
Endpoint rescoring and prevalence weighting are sensitivity analyses, not causal
decompositions or target recalibration. The PTB-XL dataset paragraph now reports
the 21,799 records in the frozen benchmark manifest rather than the 21,837
source-release count in the previous draft. Cohort sizes are documented in the
root README and can be checked directly against `data/week2/`.
