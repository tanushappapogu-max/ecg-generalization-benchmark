"""Canonical, training-free reporting from the frozen cell-level tables.

All quantities are descriptive summaries of the saved runs. No uncertainty
over training runs, patients, or hospitals can be reconstructed from cell means.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.evaluation.common import ARCHITECTURES, DEFAULT_DATASETS


KEY = ["architecture", "source_dataset", "target_dataset"]
SETS = {
    **{architecture: (architecture,) for architecture in ARCHITECTURES},
    "from_scratch": tuple(a for a in ARCHITECTURES if a != "ecg_fm"),
    "all_four": ARCHITECTURES,
}


def validate_grid(frame: pd.DataFrame, *, metrics: tuple[str, ...]) -> None:
    """Reject incomplete/duplicate grids rather than changing averaging sets."""
    required = {*KEY, *metrics}
    if missing := sorted(required - set(frame)):
        raise ValueError(f"Missing columns: {missing}")
    expected = {(a, s, t) for a in ARCHITECTURES for s in DEFAULT_DATASETS for t in DEFAULT_DATASETS}
    observed = set(frame[KEY].itertuples(index=False, name=None))
    if frame.duplicated(KEY).any() or observed != expected:
        raise ValueError("Expected exactly 100 unique architecture/source/target cells")
    for metric in metrics:
        values = pd.to_numeric(frame[metric], errors="raise")
        if not values.between(0, 1).all():
            raise ValueError(f"Invalid or undefined AUROC values in {metric}")


def canonical_model_summary(mapping: pd.DataFrame) -> pd.DataFrame:
    baseline = mapping.loc[mapping["mapping_variant"].eq("consensus_five_class")].copy()
    validate_grid(baseline, metrics=("macro_auroc",))
    rows = []
    for name, architectures in SETS.items():
        subset = baseline.loc[baseline["architecture"].isin(architectures)]
        diagonal = subset["source_dataset"].eq(subset["target_dataset"])
        local = float(subset.loc[diagonal, "macro_auroc"].mean())
        external = float(subset.loc[~diagonal, "macro_auroc"].mean())
        rows.append({
            "model_set": name,
            "architecture_count": len(architectures),
            "diagonal_cell_count": int(diagonal.sum()),
            "external_cell_count": int((~diagonal).sum()),
            "mean_source_diagonal_macro_auroc": local,
            "mean_external_macro_auroc": external,
            "mean_generalization_gap": local - external,
            "aggregation": "equal_weight_external_directions_and_architectures",
            "training_seed_uncertainty": "unavailable_single_saved_run_per_source",
        })
    return pd.DataFrame(rows)


def endpoint_reports(binary: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Decompose endpoint changes without attributing them to biological shifts.

    reduction = (five source - binary source) + (binary target - five target).
    A positive source contribution can mean a worse source diagonal rather
    than better external performance; preserve both components and signs.
    """
    metrics = (
        "five_label_macro_auroc_all_records",
        "five_label_macro_auroc_binary_eligible_records",
        "binary_auroc",
    )
    summaries, decompositions, counts = [], [], []
    aggregations = set(binary["aggregation"])
    if aggregations != {"max_abnormal", "noisy_or", "one_minus_normal"}:
        raise ValueError("Expected all three prespecified score aggregations")
    for aggregation, frame in binary.groupby("aggregation", sort=True):
        validate_grid(frame, metrics=metrics)
        for count in ("record_count_original", "record_count_scored", "excluded_all_zero_count"):
            values = pd.to_numeric(frame[count], errors="raise")
            if not np.isfinite(values).all() or (values < 0).any() or not (values % 1 == 0).all():
                raise ValueError(f"Invalid counts in {count}")
        if not (frame["record_count_original"] == frame["record_count_scored"] + frame["excluded_all_zero_count"]).all():
            raise ValueError("Original count must equal scored plus excluded count")
        # Shared held-out cohorts must not vary across source fits/models.
        for target, records in frame.groupby("target_dataset"):
            fields = ["record_count_original", "record_count_scored", "excluded_all_zero_count"]
            if (records[fields].nunique() != 1).any():
                raise ValueError(f"Inconsistent endpoint record counts for target {target}")
            first = records.iloc[0]
            counts.append({"aggregation": aggregation, "target_dataset": target, **{f: int(first[f]) for f in fields}})
        diagonal = frame.loc[frame["source_dataset"].eq(frame["target_dataset"])].set_index(["architecture", "source_dataset"])
        for row in frame.loc[frame["source_dataset"].ne(frame["target_dataset"])].itertuples(index=False):
            source = diagonal.loc[(row.architecture, row.source_dataset)]
            five_source = float(source[metrics[1]])
            five_external = float(getattr(row, metrics[1]))
            binary_source = float(source[metrics[2]])
            binary_external = float(getattr(row, metrics[2]))
            source_change = five_source - binary_source
            external_change = binary_external - five_external
            decompositions.append({
                **{k: getattr(row, k) for k in KEY},
                "aggregation": aggregation,
                "matched_five_label_source_diagonal_auroc": five_source,
                "matched_five_label_external_auroc": five_external,
                "binary_source_diagonal_auroc": binary_source,
                "binary_external_auroc": binary_external,
                "matched_five_label_gap": five_source - five_external,
                "binary_gap": binary_source - binary_external,
                "source_diagonal_decrease_contribution": source_change,
                "external_auroc_increase_contribution": external_change,
                "matched_absolute_gap_reduction": source_change + external_change,
                "interpretation": "endpoint_comparison_not_causal_harmonization_effect",
            })
        for name, architectures in SETS.items():
            subset = frame.loc[frame["architecture"].isin(architectures)]
            is_diagonal = subset["source_dataset"].eq(subset["target_dataset"])
            means = {metric: (float(subset.loc[is_diagonal, metric].mean()), float(subset.loc[~is_diagonal, metric].mean())) for metric in metrics}
            all_source, all_external = means[metrics[0]]
            five_source, five_external = means[metrics[1]]
            binary_source, binary_external = means[metrics[2]]
            gap = five_source - five_external
            binary_gap = binary_source - binary_external
            unmatched_gap = all_source - all_external
            summaries.append({
                "model_set": name, "aggregation": aggregation,
                "architecture_count": len(architectures),
                "diagonal_cell_count": int(is_diagonal.sum()),
                "external_cell_count": int((~is_diagonal).sum()),
                "matched_five_label_source_diagonal_auroc": five_source,
                "matched_five_label_external_auroc": five_external,
                "matched_five_label_gap": gap,
                "binary_source_diagonal_auroc": binary_source,
                "binary_external_auroc": binary_external,
                "binary_gap": binary_gap,
                "matched_absolute_gap_reduction": gap - binary_gap,
                "matched_percent_gap_reduction": 100 * (gap - binary_gap) / gap if gap > 0 else math.nan,
                "source_diagonal_decrease_contribution": five_source - binary_source,
                "external_auroc_increase_contribution": binary_external - five_external,
                "unmatched_all_record_five_label_gap_sensitivity": unmatched_gap,
                "unmatched_all_record_absolute_gap_reduction_sensitivity": unmatched_gap - binary_gap,
                "uncertainty_status": "not_estimated_from_dependent_cells",
            })
    cells = pd.DataFrame(decompositions).sort_values(["aggregation", *KEY]).reset_index(drop=True)
    # Pooled source summaries stay descriptive; no SD is called a confidence interval.
    measures = ["matched_five_label_source_diagonal_auroc", "matched_five_label_external_auroc", "binary_source_diagonal_auroc", "binary_external_auroc", "matched_five_label_gap", "binary_gap", "source_diagonal_decrease_contribution", "external_auroc_increase_contribution", "matched_absolute_gap_reduction"]
    sources = []
    for name, architectures in SETS.items():
        subset = cells.loc[cells["architecture"].isin(architectures)]
        result = subset.groupby(["aggregation", "source_dataset"])[measures].mean().reset_index()
        result.insert(0, "model_set", name)
        sources.append(result)
    return {
        "endpoint_summary": pd.DataFrame(summaries),
        "endpoint_decomposition_cells": cells,
        "endpoint_decomposition_sources": pd.concat(sources, ignore_index=True),
        "endpoint_record_counts": pd.DataFrame(counts),
    }
