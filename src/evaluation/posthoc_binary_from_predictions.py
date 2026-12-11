#!/usr/bin/env python3
"""Compute a CPU-only normal-vs-abnormal analysis from saved five-label predictions.

This analysis does not retrain a binary classifier. It collapses the four
abnormal ground-truth labels with logical OR and combines their saved
probabilities using prespecified aggregation rules. The output labels the
result ``posthoc_label_collapse``; it is not a separately trained binary ablation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.week2_manifest import LABEL_COLUMNS
from src.evaluation.common import ARCHITECTURES, DEFAULT_DATASETS, parse_named_paths


ABNORMAL_LABELS = tuple(label for label in LABEL_COLUMNS if label != "normal")
AGGREGATIONS = ("max_abnormal", "noisy_or", "one_minus_normal")


def score_cell(frame: pd.DataFrame, aggregation: str) -> dict[str, float | int]:
    if frame.empty:
        raise ValueError("Prediction file is empty")
    if not frame.columns.is_unique:
        raise ValueError("Prediction file contains duplicate columns")
    required = {
        *[f"target_{label}" for label in LABEL_COLUMNS],
        *[f"probability_{label}" for label in LABEL_COLUMNS],
    }
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"Prediction file is missing columns: {missing}")
    # Validate before max/OR: pandas otherwise skips missing values and could
    # turn an unknown diagnosis into a negative or exclude an unknown record.
    frame = frame.copy()
    numeric = frame[sorted(required)].apply(pd.to_numeric, errors="raise")
    target_columns = [f"target_{label}" for label in LABEL_COLUMNS]
    probability_columns = [f"probability_{label}" for label in LABEL_COLUMNS]
    targets = numeric[target_columns].to_numpy(float)
    probabilities = numeric[probability_columns].to_numpy(float)
    if not np.isfinite(targets).all() or not np.isin(targets, [0, 1]).all():
        raise ValueError("Prediction targets must be finite binary values (0 or 1)")
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Prediction probabilities must be finite values in [0, 1]")
    frame[sorted(required)] = numeric
    target_abnormal = frame[[f"target_{label}" for label in ABNORMAL_LABELS]].max(axis=1)
    has_benchmark_label = frame[[f"target_{label}" for label in LABEL_COLUMNS]].max(axis=1).astype(bool)
    kept = frame.loc[has_benchmark_label].copy()
    y_true = target_abnormal.loc[has_benchmark_label].to_numpy(int)
    abnormal_probabilities = kept[
        [f"probability_{label}" for label in ABNORMAL_LABELS]
    ].to_numpy(float)
    if aggregation == "max_abnormal":
        y_score = abnormal_probabilities.max(axis=1)
    elif aggregation == "noisy_or":
        y_score = 1.0 - np.prod(1.0 - abnormal_probabilities, axis=1)
    elif aggregation == "one_minus_normal":
        y_score = 1.0 - kept["probability_normal"].to_numpy(float)
    else:
        raise ValueError(f"Unknown aggregation {aggregation!r}")
    if np.unique(y_true).size != 2:
        raise ValueError("Collapsed target does not contain both classes")

    per_class_all_records = []
    per_class_binary_eligible = []
    for label in LABEL_COLUMNS:
        target_all = frame[f"target_{label}"].to_numpy(int)
        probability_all = frame[f"probability_{label}"].to_numpy(float)
        if np.unique(target_all).size == 2:
            per_class_all_records.append(
                float(roc_auc_score(target_all, probability_all))
            )
        target_eligible = kept[f"target_{label}"].to_numpy(int)
        probability_eligible = kept[f"probability_{label}"].to_numpy(float)
        if np.unique(target_eligible).size == 2:
            per_class_binary_eligible.append(
                float(roc_auc_score(target_eligible, probability_eligible))
            )
    return {
        "record_count_original": int(len(frame)),
        "record_count_scored": int(len(kept)),
        "excluded_all_zero_count": int((~has_benchmark_label).sum()),
        "abnormal_prevalence": float(y_true.mean()),
        "binary_auroc": float(roc_auc_score(y_true, y_score)),
        "defined_label_count_all_records": len(per_class_all_records),
        "defined_label_count_binary_eligible_records": len(per_class_binary_eligible),
        "five_label_macro_auroc_all_records": float(
            np.mean(per_class_all_records)
        ) if len(per_class_all_records) == len(LABEL_COLUMNS) else math.nan,
        "five_label_macro_auroc_binary_eligible_records": float(
            np.mean(per_class_binary_eligible)
        ) if len(per_class_binary_eligible) == len(LABEL_COLUMNS) else math.nan,
    }


def _gap(frame: pd.DataFrame, metric: str) -> tuple[float, float, float]:
    if not np.isfinite(frame[metric].to_numpy(float)).all():
        raise ValueError(f"Cannot aggregate undefined AUROC in {metric}; report class support instead")
    diagonal = frame.loc[frame["source_dataset"].eq(frame["target_dataset"]), metric]
    cross = frame.loc[frame["source_dataset"].ne(frame["target_dataset"]), metric]
    return float(diagonal.mean()), float(cross.mean()), float(diagonal.mean() - cross.mean())


def summarize_binary_cells(
    long: pd.DataFrame, *, datasets: Sequence[str] | None = None
) -> pd.DataFrame:
    """Use the same eligible records on both sides of the primary comparison.

    Schema 2 replaces the ambiguous unqualified reduction columns. Archived
    schema-1 summaries used an all-record five-label comparator. They remain
    historical artifacts and must not be concatenated with these summaries.
    No cell bootstrap is emitted: cells share source fits and target cohorts.
    """
    keys = ["architecture", "aggregation", "source_dataset", "target_dataset"]
    metrics = ["five_label_macro_auroc_all_records", "five_label_macro_auroc_binary_eligible_records", "binary_auroc"]
    if missing := sorted(set(keys + metrics) - set(long.columns)):
        raise ValueError(f"Binary table is missing columns: {missing}")
    if long.empty or long[keys].isna().any().any():
        raise ValueError("Binary table must have nonempty, nonmissing group identifiers")
    if any(not isinstance(value, str) or not value.strip() for column in keys for value in long[column]):
        raise ValueError("Binary table group identifiers must be nonempty strings")
    selected = tuple(datasets) if datasets is not None else tuple(sorted(set(long.source_dataset) | set(long.target_dataset)))
    if len(selected) < 2 or len(set(selected)) != len(selected):
        raise ValueError("At least two distinct datasets are required for a generalization gap")
    expected = {(a, g, s, t) for a in ARCHITECTURES for g in AGGREGATIONS for s in selected for t in selected}
    observed = set(long[keys].itertuples(index=False, name=None))
    if long.duplicated(keys).any() or observed != expected:
        raise ValueError("Binary table requires one complete source-target square for every architecture and aggregation")
    long = long.copy()
    for metric in metrics:
        long[metric] = pd.to_numeric(long[metric], errors="raise")
        if not long[metric].between(0, 1).all():
            raise ValueError(f"Invalid or undefined AUROC in {metric}")
    summaries: list[dict[str, object]] = []
    for (architecture, aggregation), frame in long.groupby(
        ["architecture", "aggregation"], sort=False
    ):
        five_id, five_cross, five_gap = _gap(frame, "five_label_macro_auroc_all_records")
        eligible_id, eligible_cross, eligible_gap = _gap(
            frame, "five_label_macro_auroc_binary_eligible_records"
        )
        binary_id, binary_cross, binary_gap = _gap(frame, "binary_auroc")
        matched_reduction = eligible_gap - binary_gap
        unmatched_reduction = five_gap - binary_gap
        summaries.append({
            "summary_schema_version": 2,
            "analysis_type": "posthoc_label_collapse_no_retraining",
            "architecture": architecture,
            "aggregation": aggregation,
            "five_label_mean_in_distribution_auroc": five_id,
            "five_label_mean_cross_dataset_auroc": five_cross,
            "five_label_generalization_gap": five_gap,
            "five_label_binary_eligible_mean_in_distribution_auroc": eligible_id,
            "five_label_binary_eligible_mean_cross_dataset_auroc": eligible_cross,
            "five_label_binary_eligible_generalization_gap": eligible_gap,
            "binary_mean_in_distribution_auroc": binary_id,
            "binary_mean_cross_dataset_auroc": binary_cross,
            "binary_generalization_gap": binary_gap,
            "matched_absolute_gap_reduction": matched_reduction,
            "matched_percent_gap_reduction": (
                100.0 * matched_reduction / eligible_gap if eligible_gap > 0 else math.nan
            ),
            "unmatched_all_record_absolute_gap_reduction_sensitivity": unmatched_reduction,
            "unmatched_all_record_percent_gap_reduction_sensitivity": (
                100.0 * unmatched_reduction / five_gap if five_gap > 0 else math.nan
            ),
            "uncertainty_status": "not_estimated_from_dependent_cells",
        })
    summary = pd.DataFrame(summaries)
    summary["model_rank_by_binary_cross_dataset_auroc"] = summary.groupby(
        "aggregation"
    )["binary_mean_cross_dataset_auroc"].rank(method="min", ascending=False).astype(int)
    return summary


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    datasets = tuple(args.datasets)
    if len(datasets) < 2 or len(set(datasets)) != len(datasets):
        raise ValueError("--datasets requires at least two distinct datasets")
    roots = parse_named_paths(args.prediction_root)
    if missing := sorted(set(ARCHITECTURES) - set(roots)):
        raise ValueError(f"Missing prediction roots for: {missing}")
    rows: list[dict[str, object]] = []
    for architecture in ARCHITECTURES:
        for source in datasets:
            for target in datasets:
                path = roots[architecture] / f"{source}__to__{target}" / "test_predictions.csv"
                if not path.is_file():
                    raise FileNotFoundError(path)
                predictions = pd.read_csv(path, low_memory=False)
                for aggregation in AGGREGATIONS:
                    rows.append(
                        {
                            "analysis_type": "posthoc_label_collapse_no_retraining",
                            "architecture": architecture,
                            "source_dataset": source,
                            "target_dataset": target,
                            "aggregation": aggregation,
                            **score_cell(predictions, aggregation),
                        }
                    )
    long = pd.DataFrame(rows)
    summary = summarize_binary_cells(long, datasets=datasets)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(args.output_dir / "posthoc_binary_matrix_long.csv", index=False)
    summary.to_csv(args.output_dir / "posthoc_binary_summary.csv", index=False)
    audit = {
        "status": "COMPLETE",
        "analysis_type": "posthoc_label_collapse_no_retraining",
        "architectures": list(ARCHITECTURES),
        "datasets": list(datasets),
        "aggregations": list(AGGREGATIONS),
        "completed_cells_per_aggregation": len(ARCHITECTURES) * len(datasets) ** 2,
        "primary_aggregation": "max_abnormal",
        "summary_schema_version": 2,
        "primary_comparison": "binary versus five-label AUROC on the same eligible records",
        "warning": "This is not a retrained binary classifier experiment.",
        "uncertainty_status": "not estimated; source-target cells are dependent",
        "legacy_summary_notice": "Schema 1 unqualified reductions used unmatched all-record comparators; schema 2 uses explicit matched and unmatched names.",
    }
    (args.output_dir / "posthoc_binary_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    return long, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", action="append", default=[], metavar="ARCH=PATH")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _, summary = run(args)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
