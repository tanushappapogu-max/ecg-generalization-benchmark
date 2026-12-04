# Contributing

Start with the [README](README.md) and keep changes small enough to review.
For a bug, include the command that failed, the traceback, your Python version,
and whether you were working with saved tables, waveforms, or a pretrained
model. Use synthetic data in examples and tests.

## Set up and test

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,analysis,test]'
python -m pytest -q
```

Run the tests closest to your change first. Before handing off a code change,
run the full suite and report any skips or unavailable external dependencies.
A passing test suite is not evidence that a full GPU experiment reproduced.

## Keep comparisons reproducible

- Preserve the frozen manifests, label order, and signal contract unless the
  change is explicitly a new experiment. Give new cohorts and mappings their
  own versions.
- Save the command, configuration, seed, source commit, and dataset/checkpoint
  versions with a new run. Keep its outputs separate from reference results.
- Report missing evaluation cells rather than dropping them from a mean.
- Distinguish training a new model from rescoring saved predictions. A binary
  score derived from five-label probabilities is not a separately trained
  binary classifier.
- Add a focused regression test when fixing numerical, split, resume, or
  completion-audit behavior. Documentation-only changes usually need a link
  and command check, not a new test.

## Files and notebooks

Use descriptive lowercase filenames with underscores for Python and notebooks.
Keep the stable dataset identifiers and run directory conventions documented in
the README. When renaming an entry point, update its references and tests.

Clear notebook outputs before committing. Do not commit access tokens, local
credentials, raw ECGs, downloaded weights, or complete training directories.
The ignore rules cover the standard local output folders; check
`git diff --cached --stat` before committing so an accidental large file is easy
to spot.

## Paper and results

Use [paper/README.md](paper/README.md) to identify the proceedings PDF and exact
published figures. Preserve those original assets. Run
`python scripts/reproduce_figures.py --png` to create separate plot reproductions
in `output/bibm2026/`. Describe any deliberate change to the result snapshot.

Keep additions tied to the published four-model benchmark. New experiments need
separate result provenance; do not present unfinished runs as paper results.
