"""Audit shift-indicator estimability without fitting effects or rerunning models.

The output is a description of this fixed benchmark design. It does not estimate
causal effects, treat repeated architecture cells as independent datasets, or
reconstruct the publication's ANOVA from an unverified grouping procedure.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.evaluation.composite_score import (
    PAIR_COLUMNS,
    SHIFT_COLUMNS,
    canonicalize_pair_columns,
)


ROOT = Path(__file__).resolve().parents[2]


def validate_shifts(frame: pd.DataFrame) -> pd.DataFrame:
    """Require one binary indicator row for every external ordered pair."""
    required = {*PAIR_COLUMNS, *SHIFT_COLUMNS}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"Shift table is missing columns: {missing}")
    shifts = canonicalize_pair_columns(frame)
    if shifts[list(PAIR_COLUMNS)].isna().any().any():
        raise ValueError("Dataset names must not be missing")
    if shifts.duplicated(list(PAIR_COLUMNS)).any():
        raise ValueError("Shift table contains duplicate ordered pairs")
    names = sorted(set(shifts.source_dataset) | set(shifts.target_dataset))
    if len(names) < 3:
        raise ValueError("At least three datasets are needed for this design audit")
    expected = set(itertools.permutations(names, 2))
    if set(shifts[list(PAIR_COLUMNS)].itertuples(index=False, name=None)) != expected:
        raise ValueError("Shift table must contain every external ordered pair, with no diagonals")
    for column in SHIFT_COLUMNS:
        shifts[column] = pd.to_numeric(shifts[column], errors="raise")
        if not shifts[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only binary, nonmissing values")
    return shifts.sort_values(list(PAIR_COLUMNS)).reset_index(drop=True)


def design_audit(frame: pd.DataFrame) -> dict[str, object]:
    """Check whether each indicator adds rank after dataset fixed effects.

    Adding rank is only an algebraic estimability check. It does not establish
    causal identification, adequate power, or validity of a random-effects fit.
    """
    shifts = validate_shifts(frame)
    names = sorted(set(shifts.source_dataset) | set(shifts.target_dataset))
    base_columns = [np.ones(len(shifts))]
    for role in PAIR_COLUMNS:
        base_columns.extend((shifts[role].eq(name).to_numpy(float) for name in names[1:]))
    base = np.column_stack(base_columns)
    base_rank = int(np.linalg.matrix_rank(base))
    flags = shifts[list(SHIFT_COLUMNS)].to_numpy(float)
    raw_design = np.column_stack([np.ones(len(shifts)), flags])
    adjusted_design = np.column_stack([base, flags])
    indicators = {}
    for column in SHIFT_COLUMNS:
        rank = int(np.linalg.matrix_rank(np.column_stack([base, shifts[column]])))
        indicators[column] = {
            "values": sorted(int(value) for value in shifts[column].unique()),
            "constant": bool(shifts[column].nunique() == 1),
            "adds_rank_beyond_source_target": bool(rank > base_rank),
            "rank_with_indicator": rank,
        }
    code_involvement = shifts.source_dataset.eq("code_ii") | shifts.target_dataset.eq("code_ii")
    return {
        "dataset_count": len(names),
        "ordered_pair_count": len(shifts),
        "indicator_design_columns": int(raw_design.shape[1]),
        "indicator_design_rank": int(np.linalg.matrix_rank(raw_design)),
        "source_target_design_columns": int(base.shape[1]),
        "source_target_design_rank": base_rank,
        "source_target_plus_indicators_columns": int(adjusted_design.shape[1]),
        "source_target_plus_indicators_rank": int(np.linalg.matrix_rank(adjusted_design)),
        "indicators": indicators,
        "ds_exactly_code_involvement": bool(
            "code_ii" in names and np.array_equal(shifts.DS.to_numpy(), code_involvement.to_numpy(int))
        ),
        "interpretation": "Rank increments describe algebraic estimability only; no effects were fitted.",
    }


def attach_gaps(results: pd.DataFrame, shift_frame: pd.DataFrame) -> pd.DataFrame:
    """Join external AUROCs to their architecture/source diagonal and shift row."""
    shifts = validate_shifts(shift_frame)
    required = {"architecture", *PAIR_COLUMNS, "macro_auroc"}
    if missing := sorted(required - set(results.columns)):
        raise ValueError(f"Results are missing columns: {missing}")
    matrix = canonicalize_pair_columns(results)
    if "mapping_variant" in matrix:
        matrix = matrix.loc[matrix.mapping_variant.eq("consensus_five_class")].copy()
    keys = ["architecture", *PAIR_COLUMNS]
    if matrix[keys].isna().any().any() or matrix.duplicated(keys).any():
        raise ValueError("Results require nonmissing, unique architecture/source/target keys")
    matrix["macro_auroc"] = pd.to_numeric(matrix.macro_auroc, errors="raise")
    if matrix.empty or not matrix.macro_auroc.between(0, 1).all():
        raise ValueError("Results must contain finite AUROCs in [0, 1]")
    names = sorted(set(shifts.source_dataset) | set(shifts.target_dataset))
    expected = set(itertools.product(names, repeat=2))
    for architecture, group in matrix.groupby("architecture"):
        observed = set(group[list(PAIR_COLUMNS)].itertuples(index=False, name=None))
        if observed != expected:
            raise ValueError(f"Incomplete source-target matrix for {architecture}")
    diagonal = matrix.loc[matrix.source_dataset.eq(matrix.target_dataset),
                          ["architecture", "source_dataset", "macro_auroc"]].rename(
        columns={"macro_auroc": "source_diagonal_auroc"}
    )
    off = matrix.loc[matrix.source_dataset.ne(matrix.target_dataset), keys + ["macro_auroc"]]
    off = off.merge(diagonal, on=["architecture", "source_dataset"], validate="many_to_one")
    off = off.merge(shifts[[*PAIR_COLUMNS, *SHIFT_COLUMNS]], on=list(PAIR_COLUMNS), validate="many_to_one")
    off = off.rename(columns={"macro_auroc": "external_auroc"})
    off["gap"] = off.source_diagonal_auroc - off.external_auroc
    return off.sort_values(keys).reset_index(drop=True)


def descriptive_groups(cells: pd.DataFrame) -> pd.DataFrame:
    """Report group composition and observed spread, without inferential tests."""
    rows = []
    for scope, frame in [("all_four_models", cells), *list(cells.groupby("architecture", sort=True))]:
        for flags, group in frame.groupby(list(SHIFT_COLUMNS), sort=True):
            pairs = group[list(PAIR_COLUMNS)].drop_duplicates()
            rows.append({
                "scope": scope,
                **dict(zip(SHIFT_COLUMNS, flags)),
                "architecture_count": group.architecture.nunique(),
                "cell_count": len(group),
                "unique_ordered_pair_count": len(pairs),
                "unique_source_count": pairs.source_dataset.nunique(),
                "unique_target_count": pairs.target_dataset.nunique(),
                "mean_gap": group.gap.mean(),
                "sd_across_dependent_cells": group.gap.std(ddof=1),
                "mean_external_auroc": group.external_auroc.mean(),
                "ordered_pairs": ";".join(f"{s}->{t}" for s, t in pairs.itertuples(index=False, name=None)),
            })
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift-table", type=Path, default=ROOT / "results/shift_metadata/shift_vectors.csv")
    parser.add_argument("--results", type=Path, default=ROOT / "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis_outputs/reviewer_revision")
    args = parser.parse_args(argv)
    shifts = pd.read_csv(args.shift_table)
    audit = design_audit(shifts)
    cells = attach_gaps(pd.read_csv(args.results), shifts)
    audit["analysis_type"] = "saved_table_descriptive_design_audit_no_training"
    audit["external_model_cell_count"] = len(cells)
    audit["architecture_count"] = int(cells.architecture.nunique())
    audit["dependence"] = {
        "note": "Cells share trained source models, source diagonals, and target test cohorts. They are not independent dataset replications.",
        "external_targets_per_architecture_source": sorted(int(x) for x in cells.groupby(["architecture", "source_dataset"]).size().unique()),
        "source_models_per_target_per_architecture": sorted(int(x) for x in cells.groupby(["architecture", "target_dataset"]).size().unique()),
    }
    audit["anova"] = {
        "status": "not_recomputed",
        "reason": "The exact original ANOVA grouping/analysis inputs are not established by retained code. No unverified procedure or p-value is substituted.",
        "interpretation": "An ordinary cell-level one-way ANOVA would ignore the shared source/target structure; nonsignificance is not evidence of no effect.",
    }
    audit["limitations"] = [
        "LS is a raw annotation-schema difference flag, not a measurement of label-prevalence shift or label noise.",
        "MIMIC demographic counts represent a published full cohort rather than the selected benchmark cohort.",
        "Device metadata are incomplete; a DS value of zero is not proof of identical hardware.",
        "Only five datasets are included; algebraically estimable effects would remain observational and highly design-dependent.",
        "The composite score uses declared weights and does not estimate causal shares of the generalization gap.",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.output_dir / "shift_dependent_cells.csv", index=False)
    descriptive_groups(cells).to_csv(args.output_dir / "shift_descriptive_groups.csv", index=False)
    (args.output_dir / "shift_estimability.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
