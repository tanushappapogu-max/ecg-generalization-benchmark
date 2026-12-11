"""Restore archived interval summaries without pretending to recompute them."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = ("normal", "af_afl", "av_block_1", "lbbb", "rbbb")
LEGACY = {"normal": "NSR", "af_afl": "AFIB_AFL", "av_block_1": "IAVB", "lbbb": "LBBB", "rbbb": "RBBB"}
KEYS = ["source_dataset", "target_dataset"]


def restore(archive_root: Path, reference: Path, manifest_root: Path, output_dir: Path) -> dict:
    ref = pd.read_csv(reference)
    ref = ref.loc[ref.mapping_variant.eq("consensus_five_class")]
    rows = []
    sources = []
    available = []
    manifests = {}
    for target in sorted(ref.target_dataset.unique()):
        path = manifest_root / f"{target}_week2.csv"
        manifest = pd.read_csv(path)
        manifests[target] = manifest.loc[manifest.split.eq("test")]
        sources.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    for architecture in sorted(ref.architecture.unique()):
        interval_path = archive_root / f"{architecture}_bootstrap_ci.csv"
        if not interval_path.is_file():
            continue
        point_path = archive_root / f"{architecture}_five_label.csv"
        points = pd.read_csv(point_path).rename(columns={f"auroc_{old}": f"auroc_{label}" for label, old in LEGACY.items()})
        expected = ref.loc[ref.architecture.eq(architecture)].set_index(KEYS).sort_index()
        actual = points.set_index(KEYS).sort_index()
        point_columns = ["record_count", "macro_auroc"] + [f"auroc_{label}" for label in LABELS]
        if actual.index.has_duplicates or not actual.index.equals(expected.index):
            raise ValueError(f"{architecture}: archived point-result keys differ from reference")
        if not np.allclose(actual[point_columns], expected[point_columns], rtol=0, atol=1e-12):
            raise ValueError(f"{architecture}: archived point results differ from reference")
        intervals = pd.read_csv(interval_path)
        metrics = ["macro_auroc"] + [f"auroc_{label}" for label in LABELS]
        wanted = {(s, t, m) for s, t in expected.index for m in metrics}
        got = set(intervals[KEYS + ["metric"]].itertuples(index=False, name=None))
        if intervals.duplicated(KEYS + ["metric"]).any() or got != wanted:
            raise ValueError(f"{architecture}: incomplete or duplicate interval keys")
        if not intervals.architecture.eq(architecture).all():
            raise ValueError("Archived interval architecture mismatch")
        for item in intervals.to_dict("records"):
            source, target, metric = item["source_dataset"], item["target_dataset"], item["metric"]
            test = manifests[target]
            n = int(expected.loc[(source, target), "record_count"])
            if n != len(test):
                raise ValueError(f"{target}: manifest test count differs from archived predictions")
            lower, upper = float(item["ci_95_lower"]), float(item["ci_95_upper"])
            requested, valid = int(item["bootstrap_requested_replicates"]), int(item["bootstrap_valid_replicates"])
            if not (0 <= lower <= upper <= 1 and 0 < valid <= requested):
                raise ValueError("Invalid archived interval or replicate counts")
            label = metric.removeprefix("auroc_") if metric != "macro_auroc" else None
            pos = int(test[label].sum()) if label else None
            rows.append({**item, "point_estimate": float(expected.loc[(source, target), metric]),
                         "record_count": n, "positive_count": pos,
                         "negative_count": n - pos if pos is not None else None,
                         "prevalence": pos / n if pos is not None else None,
                         "interval_origin": "restored_historical_summary_not_recomputed",
                         "resampling_unit": "record",
                         "uncertainty_scope": "test_records_conditional_on_original_fixed_model;not_patient_or_training_seed_uncertainty",
                         "cohort_verification": "archived_point_metrics_and_record_counts_match;record_membership_not_verified_without_predictions",
                         "source_path": str(interval_path)})
        available.append(architecture)
        for path in (interval_path, point_path):
            sources.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    if not rows:
        raise ValueError("No archived intervals available")
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "uncertainty_historical_intervals.csv", index=False)
    status = {
        "status": "PARTIAL_HISTORICAL_INTERVALS_RESTORED",
        "restored_rows": len(rows), "architectures_with_historical_intervals": available,
        "architectures_without_historical_intervals": sorted(set(ref.architecture) - set(available)),
        "original_per_record_predictions": "not_inputs_to_historical_restoration;consult_separate_uncertainty_recomputed_audit.json",
        "not_recomputed": ["historical confidence intervals"],
        "not_recomputed_by_historical_restoration": ["patient-cluster intervals", "paired model differences", "AP intervals", "verification of historical bootstrap draws and record membership"],
        "requires_training": ["training-seed variance"],
        "warnings": ["Historical recording-level intervals are not patient-cluster intervals or training-seed uncertainty.",
                     "Counts come from frozen test manifests; matching archived metrics/counts does not prove identical record membership.",
                     "Missing-architecture intervals must not be inferred from other architectures."],
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(), "sources": sources,
    }
    (output_dir / "uncertainty_status.json").write_text(json.dumps(status, indent=2) + "\n")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv"))
    parser.add_argument("--manifest-root", type=Path, default=Path("data/week2"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs/reviewer_revision"))
    args = parser.parse_args()
    print(json.dumps(restore(args.archive_root, args.reference, args.manifest_root, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
