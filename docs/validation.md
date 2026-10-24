# Local validation record

Checked on October 24, 2026, during repository preparation. These are local
checks of the repository and saved artifacts, not a rerun of the full ECG
experiments or a report of a hosted CI run.

## Environment

Fresh virtual environment on macOS, Apple silicon, Python 3.11.15. Installed
with `pip install -e '.[train,analysis,parquet,test]'`; `pip check` reported no
broken requirements.

| Package | Version tested |
| --- | --- |
| NumPy | 2.4.6 |
| pandas | 3.1.0 |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.1 |
| PyTorch | 2.14.1 |
| h5py | 3.16.0 |
| WFDB | 4.3.1 |
| Matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| pytest | 9.1.1 |

These versions record a tested setup; they are not a cross-platform lockfile or
the original training environment.

## Checks completed

- `python -m pytest -q`: **99 passed**, no skips. Six upstream WFDB warnings
  concern pandas' deprecated `inplace` argument; no test failed.
- The README's composite-score example produced 20 off-diagonal rows and a
  score of approximately `0.909933` for the saved InceptionTime matrix.
- All five committed cohort manifests passed the existing schema, split, and
  label validator. Counts and README result means were checked against CSVs.
- Editable installation and wheel building succeeded. The wheel contains the
  `src` modules and MIT license metadata. Analysis utilities import without
  importing PyTorch; installed CLI help was checked outside the checkout.
- All six active notebooks' code cells parse, and all twelve notebooks have
  empty saved outputs and execution counts. Completion-audit regression tests
  distinguish smoke, partial, and full runs.
- Relative links in the current documentation resolve. No credential literals
  matched the targeted token/private-key scan of prospective text files.
- Submission figures regenerate from the committed tables. The current
  manuscript compiles with Tectonic to **eight pages**, with all four figures
  present. Rendered pages were inspected, including the enlarged two-panel
  result figures. The build has no missing figures or undefined references;
  LaTeX still emits underfull-box spacing warnings.
- The Overleaf ZIP contains only the current manuscript, its README, and its
  four referenced figures. Its figure paths resolve within the package.

## What these checks do not establish

No new full training, credentialed data download, external prediction audit,
Colab GPU run, complete waveform-overlap audit, or ECGFounder comparison was
performed. Saved analysis reports retain their original provenance. The new
GitHub Actions workflow has been added but has not been observed running on
GitHub as part of this local check. Confirm venue-specific page-limit,
anonymity, and submission requirements separately.
