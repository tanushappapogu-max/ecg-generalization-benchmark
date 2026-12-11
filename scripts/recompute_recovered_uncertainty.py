#!/usr/bin/env python3
"""Validate recovered original predictions and compute focused patient intervals.

Raw prediction files remain in ignored output/. Only aggregate intervals and
provenance are written to analysis_outputs/. No training or inference occurs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.evaluation.prediction_uncertainty import attach_patients, bootstrap_metrics

LABELS = ("normal", "af_afl", "av_block_1", "lbbb", "rbbb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "output/reviewer_revision/original_predictions")
    parser.add_argument("--manifest-root", type=Path, default=ROOT / "data/week2")
    parser.add_argument("--reference", type=Path, default=ROOT / "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis_outputs/reviewer_revision")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    receipts = json.loads((args.input_root / "download_receipts.json").read_text())
    reference = pd.read_csv(args.reference)
    reference = reference.loc[reference.mapping_variant.eq("consensus_five_class")]
    results, audits = [], []
    for receipt in receipts:
        arch, cell = receipt["architecture"], receipt["cell"]
        source, target = cell.split("__to__")
        if target not in ("mimic_iv", "code_ii", "ptbxl"):
            raise ValueError("This focused audit requires documented genuine-patient targets")
        path = args.input_root / arch / cell / "test_predictions.csv"
        if path.stat().st_size != int(receipt["size"]):
            raise ValueError(f"Recovered byte count differs from provider metadata: {cell}")
        predictions = pd.read_csv(path, dtype={"record_id": str})
        manifest_path = args.manifest_root / f"{target}_week2.csv"
        manifest = pd.read_csv(manifest_path, dtype={"record_id": str, "subject_id": str})
        test = manifest.loc[manifest.split.eq("test")].set_index("record_id")
        if set(predictions.record_id) != set(test.index):
            raise ValueError(f"Recovered cohort differs from frozen test cohort: {cell}")
        test = test.loc[predictions.record_id]
        for label in LABELS:
            if not np.array_equal(predictions[f"target_{label}"].to_numpy(), test[label].to_numpy()):
                raise ValueError(f"Recovered labels differ from manifest: {cell}/{label}")
        point = reference.loc[reference.architecture.eq(arch) & reference.source_dataset.eq(source) & reference.target_dataset.eq(target)]
        if len(point) != 1:
            raise ValueError(f"Reference cell absent or ambiguous: {cell}")
        point = point.iloc[0]
        values = {f"auroc_{label}": float(roc_auc_score(predictions[f"target_{label}"], predictions[f"probability_{label}"])) for label in LABELS}
        values["macro_auroc"] = float(np.mean(list(values.values())))
        differences = {metric: value - float(point[metric]) for metric, value in values.items()}
        if max(abs(value) for value in differences.values()) > 1e-12:
            raise ValueError(f"Recovered prediction metrics differ from canonical reference: {cell}: {differences}")
        predictions = attach_patients(predictions, manifest).sort_values("record_id").reset_index(drop=True)
        rows = bootstrap_metrics(predictions, replicates=args.replicates,
                                 rng=np.random.default_rng(args.seed), cluster_column="subject_id")
        for row in rows:
            results.append({"architecture": arch, "source_dataset": source, "target_dataset": target,
                            "interval_origin": "recomputed_from_recovered_original_predictions", **row})
        audits.append({"architecture": arch, "source_dataset": source, "target_dataset": target,
                       "record_count": len(predictions), "patient_count": int(predictions.subject_id.nunique()),
                       "record_id_set_match": True, "all_five_target_labels_match": True,
                       "max_absolute_auroc_difference_vs_reference": max(abs(value) for value in differences.values()),
                       "metric_differences_vs_reference": differences,
                       "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "prediction_size_bytes": path.stat().st_size,
                       "provider_file_id": receipt["drive_file_id"], "provider_url": receipt["source_url"],
                       "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                       "raw_predictions_location": f"output/reviewer_revision/original_predictions/{arch}/{cell}/test_predictions.csv"})
        print(f"Completed {arch} {cell}: {len(predictions)} records, {predictions.subject_id.nunique()} patients", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output_dir / "uncertainty_recomputed_intervals.csv", index=False)
    audit = {"status": "PARTIAL_ORIGINAL_PREDICTION_INTERVALS_RECOMPUTED", "cells": audits,
             "bootstrap_replicates": args.replicates, "seed": args.seed,
             "uncertainty_scope": "patient_sampling_conditional_on_fixed_original_models",
             "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
             "cohort_draw_policy": "same_seed_and_sorted_record_cohort_reuse_patient_draws_across_source_models_on_same_target",
             "not_completed": ["all other matrix cells", "training-seed variance", "aggregate generalization-gap intervals", "independent verification of original checkpoint identity"],
             "data_handling": "Raw predictions remain in ignored output/; committed artifacts contain aggregate metrics and provenance only."}
    (args.output_dir / "uncertainty_recomputed_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
