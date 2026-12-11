"""Audit frozen cohort metadata without opening waveforms or training models.

Counts describe the committed five-label annotations. They cannot establish
clinical annotation equivalence, cross-dataset patient independence or waveform
deduplication. No patient or recording identifiers are written to the outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.data.week2_manifest import LABEL_COLUMNS
from src.evaluation.common import DEFAULT_DATASETS


SURROGATE_SUBJECT_DATASETS = {"cpsc2018", "georgia"}
SPLITS = ("train", "validation", "test")


def audit_manifest(frame: pd.DataFrame, dataset: str) -> dict[str, object]:
    required = {
        "dataset", "record_id", "subject_id", "signal_path", "split",
        "mapping_version", "split_version", *LABEL_COLUMNS,
    }
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"{dataset}: missing columns {missing}")
    if frame.empty:
        raise ValueError(f"{dataset}: empty manifest")
    frame = frame.copy()
    for column in required - set(LABEL_COLUMNS):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{dataset}: missing {column}")
    if set(frame["dataset"].astype(str)) != {dataset}:
        raise ValueError(f"{dataset}: inconsistent dataset column")
    if set(frame["split"].astype(str)) != set(SPLITS):
        raise ValueError(f"{dataset}: expected train, validation and test splits")
    for label in LABEL_COLUMNS:
        values = pd.to_numeric(frame[label], errors="raise")
        if not values.isin((0, 1)).all():
            raise ValueError(f"{dataset}: {label} must be binary and nonmissing")
        frame[label] = values.astype(int)

    surrogate = dataset in SURROGATE_SUBJECT_DATASETS
    subject_overlap = int(frame.groupby("subject_id")["split"].nunique().gt(1).sum())
    record_overlap = int(frame.groupby("record_id")["split"].nunique().gt(1).sum())
    path_overlap = int(frame.groupby("signal_path")["split"].nunique().gt(1).sum())
    duplicate_records = int(frame["record_id"].duplicated().sum())
    failed = bool(subject_overlap or record_overlap or path_overlap or duplicate_records)
    abnormal_labels = [label for label in LABEL_COLUMNS if label != "normal"]
    cohort_rows, label_rows, endpoint_rows, cooccurrence_rows = [], [], [], []
    for split in SPLITS:
        subset = frame.loc[frame["split"].eq(split)]
        n = len(subset)
        abnormal = subset[abnormal_labels].any(axis=1)
        normal = subset["normal"].eq(1)
        eligible = subset[list(LABEL_COLUMNS)].any(axis=1)
        cohort_rows.append({
            "dataset": dataset, "split": split, "record_count": n,
            "subject_identifier_count": int(subset["subject_id"].nunique()),
            "subject_identifier_kind": "record_surrogate" if surrogate else "patient_identifier",
            "patient_independence_established_by_metadata": not surrogate and not subject_overlap,
        })
        endpoint_rows.append({
            "dataset": dataset, "split": split, "record_count": n,
            "all_zero_five_label_count": int((~eligible).sum()),
            "normal_and_benchmark_abnormal_count": int((normal & abnormal).sum()),
            "normal_only_count": int((normal & ~abnormal).sum()),
            "benchmark_abnormal_count": int(abnormal.sum()),
            "binary_eligible_count": int(eligible.sum()),
            "binary_positive_count": int(abnormal.sum()),
            "binary_negative_count": int((normal & ~abnormal).sum()),
            "binary_eligibility_fraction": float(eligible.mean()),
        })
        for label in LABEL_COLUMNS:
            positive = int(subset[label].sum())
            matched_positive = int(subset.loc[eligible, label].sum())
            label_rows.append({
                "dataset": dataset, "split": split, "label": label,
                "record_count": n, "positive_count": positive,
                "negative_count": n - positive, "prevalence": positive / n,
                "matched_record_count": int(eligible.sum()),
                "matched_positive_count": matched_positive,
                "matched_negative_count": int(eligible.sum()) - matched_positive,
            })
        for first, second in itertools.combinations(LABEL_COLUMNS, 2):
            cooccurrence_rows.append({
                "dataset": dataset, "split": split, "first_label": first,
                "second_label": second,
                "copositive_count": int((subset[first].eq(1) & subset[second].eq(1)).sum()),
            })
    return {
        "dataset": dataset, "status": "FAIL" if failed else "PASS_METADATA_ONLY",
        "record_count": len(frame), "duplicate_record_count": duplicate_records,
        "record_ids_across_splits": record_overlap,
        "subject_ids_across_splits": subject_overlap,
        "signal_paths_across_splits": path_overlap,
        "subject_identifier_kind": "record_surrogate" if surrogate else "patient_identifier",
        "mapping_versions": sorted(frame["mapping_version"].astype(str).unique().tolist()),
        "split_versions": sorted(frame["split_version"].astype(str).unique().tolist()),
        "cohorts": cohort_rows, "labels": label_rows, "endpoints": endpoint_rows,
        "cooccurrence": cooccurrence_rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-root", type=Path, default=Path("data/week2"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs/reviewer_revision"))
    args = parser.parse_args(argv)
    audits = []
    for dataset in DEFAULT_DATASETS:
        path = args.manifest_root / f"{dataset}_week2.csv"
        audit = audit_manifest(pd.read_csv(path, dtype=str), dataset)
        audit["manifest_name"] = path.name
        audit["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        audits.append(audit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for section in ("cohorts", "labels", "endpoints", "cooccurrence"):
        rows = [row for audit in audits for row in audit[section]]
        pd.DataFrame(rows).to_csv(args.output_dir / f"data_audit_{section}.csv", index=False)
    failed = any(audit["status"] == "FAIL" for audit in audits)
    report = {
        "status": "FAIL" if failed else "PASS_METADATA_ONLY",
        "datasets": [{k: v for k, v in audit.items() if k not in {"cohorts", "labels", "endpoints", "cooccurrence"}} for audit in audits],
        "limitations": [
            "Surrogate subject identifiers for CPSC2018 and Georgia do not establish patient independence.",
            "No waveform duplicate, cross-dataset identity, raw-signal availability or clinical label-equivalence audit was performed.",
            "Binary positive means any of four benchmark abnormalities; all-zero records are excluded and normal/abnormal coannotations are counted as positive.",
            "No AUROC/AP confidence intervals can be inferred from label counts alone.",
        ],
    }
    (args.output_dir / "data_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {len(audits)} frozen manifests; wrote aggregate-only cohort and endpoint audits")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
