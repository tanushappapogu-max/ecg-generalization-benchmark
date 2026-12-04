# Local validation record

Checked December 4, 2026 after narrowing the active repository to the IEEE BIBM
2026 publication. These checks do not rerun the full training experiments.

## Results

- **68 tests passed; 1 skipped** with Python 3.13. The skipped CODE-15% HDF5
  signal-loader test requires `h5py`, which is absent from this local environment.
  It remains in the training dependency set and is installed by CI.
- The training-resume fixture uses a single-process data loader so the resume
  assertions run without macOS sandbox restrictions on PyTorch shared memory.
  Production training settings are unchanged.
- `python scripts/summarize_results.py` validated exactly 100 unique baseline
  cells and reproduced cross-dataset means of 0.9238 (ResNet1D), 0.9192
  (InceptionTime), 0.8875 (ECG-FM), and 0.8792 (Transformer).
- The README composite-score command produced 20 external rows and score
  `0.9099327850330287` for InceptionTime.
- `python scripts/reproduce_figures.py --png` completed from the retained result
  tables. Output is separate from the original paper artwork.
- The focused notebook's code cells were executed against committed tables;
  saved outputs and execution counts remain empty.
- All local links in the maintained Markdown documentation resolve. The README
  heading, methods preview, poster preview, and resource links resolve locally.
- The bundled eight-page paper is byte-identical to the proceedings PDF used
  for extraction. Its four figure crops were rendered and inspected.
- The poster PDF no longer contains the removed branding text or logo object.
  Text comparison confirms every other word is unchanged. Pixel comparison at
  2400 px width confirms all changes are confined to the header; the result
  plots and methods artwork are pixel-identical to the original poster.
- Frozen cohort manifests, label mappings, and numerical reference CSVs are
  unchanged. Retired files and the original poster were preserved in an ignored
  local recovery snapshot before cleanup.

## Commands

```bash
python -m pytest -q
python scripts/summarize_results.py
python scripts/reproduce_figures.py --png
```

Full tests require the `train`, `analysis`, and `test` extras. The GitHub Actions
workflow installs those dependencies; this record describes local execution,
not an observed hosted CI run.

## Limits

No full GPU training, waveform download, external prediction reconstruction,
complete duplicate audit, or second foundation-model comparison was performed.
The [paper package](../paper/README.md) records existing differences between
publication text, original figures, and the earlier research poster. Cleanup
preserves those artifacts and does not silently revise their numerical claims.
