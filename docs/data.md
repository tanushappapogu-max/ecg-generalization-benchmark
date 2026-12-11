# Preparing the data

The frozen manifests in `data/week2/` describe the benchmark cohorts. They
contain identifiers, paths, splits, and labels; they do not contain ECG signals.
Use the original sources below to obtain the corresponding waveform files.
You do not need any of these downloads for the README's quick-start analysis.

## Sources and local representation

| Dataset | Original source | Storage used by the committed manifest |
| --- | --- | --- |
| PTB-XL | [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) | Preprocessed NumPy arrays |
| CPSC2018 | [PhysioNet Challenge 2020](https://physionet.org/content/challenge-2020/1.0.2/) | Preprocessed NumPy arrays |
| Georgia | [PhysioNet Challenge 2020](https://physionet.org/content/challenge-2020/1.0.2/) | Preprocessed NumPy arrays |
| MIMIC-IV-ECG | [PhysioNet](https://physionet.org/content/mimic-iv-ecg/1.0/) | WFDB records |
| CODE-15% | [Zenodo record 4916206](https://zenodo.org/records/4916206) | HDF5 archives |

Follow each source's access and attribution terms. Access to MIMIC data and
related clinical metadata is governed by PhysioNet; this repository does not
provide credentials or replace that process. Record the release and checksums
you actually use. A source URL alone is not proof that a new download matches
an earlier experiment's files.

## Waveform roots

A manifest's `signal_path` is relative to the `--signal-root` supplied to the
training or evaluation command. For the committed manifests, a local layout
can look like this:

```text
data/raw/
├── ptbxl/signals/1.npy
├── cpsc2018/signals/A0001.npy
├── georgia/signals/E00002.npy
├── mimic_iv/files/p1230/p12309980/s40000449/40000449.hea
│                                                  └── matching waveform file
└── code15/
    ├── exams_part0.hdf5
    ├── exams_part1.hdf5
    └── exams_part2.hdf5
```

The paths are examples of records in the manifests, not a complete download
list. For MIMIC, supply the root above `files/`; a WFDB `signal_path` omits the
`.hea`/waveform extension. A CODE path such as `exams_part0.hdf5::1000010`
combines the HDF5 filename with an exam ID, not a row number. The reader locates
the ID in the archive.

`data/raw/`, `data/processed/`, `data/artifacts/`, and `data/checkpoints/` are
ignored by Git. Keep locally downloaded waveforms and weights there or outside
the checkout. Do not overwrite the frozen manifests to accommodate a different
directory layout.

## Using official WFDB files instead of the old NumPy exports

The repository includes an adapter that changes storage paths while preserving
the records, labels, subjects, and splits. This is useful when you have a fresh
official download rather than the team's original NumPy exports.

Create a separate set of local manifests:

```bash
mkdir -p data/artifacts/local_manifests
cp data/week2/*_week2.csv data/artifacts/local_manifests/

python -m src.data.prepare_wfdb_manifest \
  --manifest data/week2/ptbxl_week2.csv \
  --wfdb-root data/raw/ptbxl \
  --ptbxl-metadata data/raw/ptbxl/ptbxl_database.csv \
  --output data/artifacts/local_manifests/ptbxl_week2.csv \
  --qc-output data/artifacts/local_manifests/ptbxl_wfdb_qc.json

python -m src.data.prepare_wfdb_manifest \
  --manifest data/week2/cpsc2018_week2.csv \
  --wfdb-root data/raw/cpsc2018 \
  --output data/artifacts/local_manifests/cpsc2018_week2.csv \
  --qc-output data/artifacts/local_manifests/cpsc2018_wfdb_qc.json

python -m src.data.prepare_wfdb_manifest \
  --manifest data/week2/georgia_week2.csv \
  --wfdb-root data/raw/georgia \
  --output data/artifacts/local_manifests/georgia_week2.csv \
  --qc-output data/artifacts/local_manifests/georgia_wfdb_qc.json
```

The command checks headers and immutable manifest fields; it is not a full
waveform-quality audit. Confirm that the paired waveform files are present too.
Use `data/artifacts/local_manifests` as `--manifest-root` during evaluation and
the corresponding individual CSV during training. The waveform loader then
applies the shared signal contract when reading WFDB signals.

## CODE-15%

The included downloader fetches and verifies parts 0, 1, and 2:

```bash
python code15/download_code15_zips.py --output-dir data/raw/code15
```

Extract the archives into that directory. The helper checks the publisher's
MD5 values and ZIP structure and can resume an interrupted transfer. These
three archives support the benchmark subset; they are not the entire
CODE-15% release. See [code15/README.md](../code15/README.md).

`code15/exams_60k.csv` is candidate metadata used during selection.
`data/week2/code_ii_week2.csv` is the selected 50,000-record training index.
Use the latter for reproducing the benchmark. CODE's native rate is 400 Hz;
the loader resamples to the shared 500 Hz representation.

## MIMIC-IV-ECG

The committed `mimic_iv_week2.csv` is the downstream training manifest for the
50,000-record cohort. The earlier selection and QC process is described in
[data/manifests/README.md](../data/manifests/README.md) and
[mimic_subset_decision.md](../data/manifests/mimic_subset_decision.md). Some
intermediate CSVs mentioned there are local artifacts and are not included in
a clone.

For an authorized local download, inspect the manifest-based downloader:

```bash
python -m src.data.download_mimic_manifest --help
```

Use `src.data.sanity_check_mimic` for record-level waveform checks and
`src.data.build_mimic_labels` only when deliberately reconstructing the original
machine-report labeling pipeline. Rebuilding labels with a different report
mapping creates a different experiment.

## Validate the frozen metadata

With the training dependencies installed, this checks schema, labels, split
membership, and overlap of the available subject identifiers. It does not
open waveforms:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd
from src.data.week2_manifest import validate_canonical_manifest

for path in sorted(Path("data/week2").glob("*_week2.csv")):
    frame = validate_canonical_manifest(pd.read_csv(path))
    counts = frame["split"].value_counts().to_dict()
    print(path.name, len(frame), counts)
PY
```

The five manifests contain 21,799, 6,877, 10,344, 50,000, and 50,000 records
for PTB-XL, CPSC2018, Georgia, MIMIC, and CODE respectively. CPSC2018 and
Georgia use recording-level surrogate subject IDs, so a metadata check cannot
prove patient independence for those sources.

## Path completeness is a separate check

Run `python scripts/revision_preflight.py` with explicit signal-root overrides
to check every manifest record's array/container path or WFDB header and its
referenced waveform files. This is a metadata/path audit. A present HDF5 file
does not establish that all manifest exam IDs exist, and a present waveform
does not establish valid units, lead order, duration or finite values.

If official files are present but the frozen manifest names missing NumPy
exports, create the separate WFDB-adapted manifest described above. Do not mark
those missing exports as available merely because another waveform format is
on disk, and do not overwrite the frozen cohort to hide a storage mismatch.

For future subset experiments, retain patient-disjoint validation and test
cohorts, draw new training patients from the remaining eligible pool, and record
selection seed separately from model training seed. Report native-label
availability explicitly; an unobserved diagnosis is not a confirmed negative.

The [training handoff](training_handoff.md) records the current revision's local
path checks and unresolved data requirements. No new clinical approval or
consent is inferred from this path audit. Dataset access and any redistribution
remain subject to the original source terms and governance documentation.

To adapt the selection method to a new dataset, read
[reusable_patient_stratified_sampler.md](reusable_patient_stratified_sampler.md).
Save a new manifest and mapping version rather than changing the existing
benchmark cohorts.
