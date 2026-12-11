#!/usr/bin/env python3
"""Regenerate revision metric reports without training or original predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.reviewer_metrics import canonical_model_summary, endpoint_reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis_outputs/reviewer_revision/metrics")
    args = parser.parse_args()
    paths = {
        "mapping": ROOT / "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv",
        "binary": ROOT / "analysis_outputs/reviewer_posthoc_binary/posthoc_binary_matrix_long.csv",
    }
    mapping, binary = (pd.read_csv(paths[name]) for name in ("mapping", "binary"))
    reports = {"model_summary": canonical_model_summary(mapping), **endpoint_reports(binary)}
    code_target = mapping.loc[
        mapping.mapping_variant.eq("consensus_five_class")
        & mapping.architecture.eq("ecg_fm")
        & mapping.target_dataset.eq("code_ii")
    ].copy()
    code_target["evaluation_role"] = code_target.source_dataset.map(
        lambda source: "source_diagonal" if source == "code_ii" else "external_transfer"
    )
    code_target["pretraining_exposure_note"] = (
        "CODE reported outside pretraining; exact checkpoint and record exposure audit required; source exposure persists"
    )
    reports["ecg_fm_code_target"] = code_target.sort_values("source_dataset")
    # Both tables claim to score the original five-label outputs. Refuse to
    # combine experiments with inconsistent reference scores or cohort counts.
    keys = ["architecture", "source_dataset", "target_dataset"]
    baseline = mapping.loc[mapping.mapping_variant.eq("consensus_five_class"), keys + ["macro_auroc", "record_count"]]
    paired = binary.merge(baseline, on=keys, how="left", validate="many_to_one")
    if not ((paired.macro_auroc - paired.five_label_macro_auroc_all_records).abs() < 1e-12).all():
        raise ValueError("Mapping and binary tables disagree on original five-label AUROC")
    if not paired.record_count.eq(paired.record_count_original).all():
        raise ValueError("Mapping and binary tables disagree on original cohort counts")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in reports.items():
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
    audit = {
        "status": "COMPLETE_FROM_SAVED_CELL_TABLES",
        "training_performed": False,
        "schema_version": 1,
        "primary_endpoint_aggregation": "max_abnormal",
        "primary_model_set": "from_scratch",
        "primary_comparator": "five_label_macro_auroc_binary_eligible_records",
        "relative_reduction_denominator": "positive matched five-label generalization gap",
        "negative_gap_policy": "retain absolute gaps; relative reduction undefined for nonpositive comparator gap",
        "aggregation": "equal weight per architecture and ordered external direction; no record-count weighting",
        "sources": {name: {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in paths.items()},
        "output_row_counts": {name: len(frame) for name, frame in reports.items()},
        "cross_table_checks": ["original five-label AUROC agrees to 1e-12", "original cohort record counts agree"],
        "limits": [
            "Saved tables describe single source fits; model order has no training-seed uncertainty.",
            "Intervals cannot be recovered from aggregate AUROC tables; source fits and target cohorts are shared.",
            "Binary endpoint is any of four benchmark abnormalities versus the retained normal proxy, not all clinical abnormalities.",
            "Normal-abnormal endpoint is collapsed from fixed scores; no binary classifier was trained.",
            "Endpoint changes alter the task and cannot quantify a causal fraction of shift removed by harmonization.",
            "Historical binary summary schema 1 uses unmatched all-record reductions; use explicit matched fields in these reports.",
        ],
    }
    (args.output_dir / "metrics_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(reports["endpoint_summary"].loc[lambda x: x.aggregation.eq("max_abnormal"), ["model_set", "matched_five_label_gap", "binary_gap", "matched_percent_gap_reduction"]].to_string(index=False))
    print(f"Wrote {len(reports)} tables and audit to {args.output_dir}")


if __name__ == "__main__":
    main()
