#!/usr/bin/env python3
"""Validate recovered historical source-run metadata without training or network IO."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = ("ecg_fm", "inception_time", "resnet1d", "transformer")
TEST_COUNTS = {"ptbxl": 2198, "cpsc2018": 688, "georgia": 1034, "mimic_iv": 5000, "code_ii": 5000}
REQUIRED_FILES = {"run_config.json", "parameter_policy.json", "test_metrics.json", "training_history.csv"}


def audit_runs(root: Path, reference: Path, catalog_path: Path) -> dict:
    catalog = json.loads(catalog_path.read_text())
    expected = {(a, d, f) for a in ARCHITECTURES for d in TEST_COUNTS for f in REQUIRED_FILES}
    records = catalog["records"]
    keys = [(r["architecture"], r["dataset"], r["name"]) for r in records]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Catalog must cover exactly four metadata files for each of 20 source runs")
    for record in records:
        path = root / record["architecture"] / record["dataset"] / record["name"]
        raw = path.read_bytes()
        if len(raw) != record["size_bytes"] or len(raw) != record["saved_bytes"]:
            raise ValueError(f"Artifact byte size differs from provider/catalog: {path}")
        if hashlib.sha256(raw).hexdigest() != record["saved_sha256"]:
            raise ValueError(f"Artifact digest differs from catalog: {path}")

    reference_rows = list(csv.DictReader(reference.open()))
    diagonals = {}
    for row in reference_rows:
        if row["mapping_variant"] == "consensus_five_class" and row["source_dataset"] == row["target_dataset"]:
            key = (row["architecture"], row["source_dataset"])
            if key in diagonals:
                raise ValueError(f"Duplicate canonical diagonal: {key}")
            diagonals[key] = float(row["macro_auroc"])
    if set(diagonals) != {(a, d) for a in ARCHITECTURES for d in TEST_COUNTS}:
        raise ValueError("Canonical reference must contain all 20 diagonals")

    rows = []
    for architecture in ARCHITECTURES:
        for dataset in TEST_COUNTS:
            path = root / architecture / dataset
            config = json.loads((path / "run_config.json").read_text())
            metric = json.loads((path / "test_metrics.json").read_text())
            policy = json.loads((path / "parameter_policy.json").read_text())
            history = list(csv.DictReader((path / "training_history.csv").open()))
            if config.get("dataset") != dataset or metric.get("dataset") != dataset:
                raise ValueError(f"Source identifier mismatch: {architecture}/{dataset}")
            if config.get("architecture", architecture) != architecture:
                raise ValueError(f"Architecture identifier mismatch: {architecture}/{dataset}")
            if config.get("seed") != 42 or metric.get("status") != "COMPLETE":
                raise ValueError(f"Expected original seed-42 COMPLETE run: {architecture}/{dataset}")
            if metric.get("test_record_count") != TEST_COUNTS[dataset]:
                raise ValueError(f"Frozen test count mismatch: {architecture}/{dataset}")
            if not history or len({r["epoch"] for r in history}) != len(history):
                raise ValueError(f"Empty or duplicated epoch history: {architecture}/{dataset}")
            if architecture == "ecg_fm":
                if policy.get("frozen_component") != "encoder.feature_extractor" or "encoder context Transformer" not in policy.get("trained_components", []):
                    raise ValueError(f"Unrecognized recorded ECG-FM adaptation policy: {dataset}")
            elif policy.get("policy") != "from_scratch_all_parameters_trainable":
                raise ValueError(f"Unrecognized recorded from-scratch policy: {architecture}/{dataset}")
            score = float(metric["test_macro_auroc"])
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid source-test score: {architecture}/{dataset}")
            rows.append({
                "architecture": architecture, "dataset": dataset, "seed": config["seed"],
                "device": config.get("device"), "learning_rate": config.get("learning_rate"),
                "batch_size": config.get("batch_size"),
                "gradient_accumulation_steps": config.get("gradient_accumulation_steps"),
                "max_epochs": config.get("max_epochs", config.get("epochs")),
                "patience": config.get("patience"), "completed_epochs": len(history),
                "status": metric["status"], "test_records": metric["test_record_count"],
                "source_test_macro_auroc": score,
                "canonical_diagonal_macro_auroc": diagonals[(architecture, dataset)],
                "metric_difference": score - diagonals[(architecture, dataset)],
                "parameter_policy": policy.get("policy"),
                "frozen_parameters": policy.get("frozen_parameter_count"),
                "trained_parameters": policy.get("trained_parameter_count"),
            })
    return {
        "training_executed": False, "original_source_run_count": len(rows),
        "verified_metadata_artifact_count": len(records),
        "maximum_absolute_diagonal_metric_difference": max(abs(r["metric_difference"]) for r in rows),
        "comparison_limit": "Original metrics.json and canonical rescored diagonal values are compared without forcing equality. This audit does not verify checkpoint tensors, predictions, training-seed variability, original tuning budget or runtime.",
        "runs": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "analysis_outputs/reviewer_revision/provenance_recovered")
    parser.add_argument("--catalog", type=Path, default=ROOT / "analysis_outputs/reviewer_revision/provenance_drive_catalog.json")
    parser.add_argument("--reference", type=Path, default=ROOT / "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis_outputs/reviewer_revision/provenance_run_summary.json")
    args = parser.parse_args()
    result = audit_runs(args.run_root, args.reference, args.catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['verified_metadata_artifact_count']} original metadata files across {result['original_source_run_count']} source runs; maximum diagonal difference {result['maximum_absolute_diagonal_metric_difference']:.8g}.")


if __name__ == "__main__":
    main()
