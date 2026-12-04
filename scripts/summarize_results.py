#!/usr/bin/env python3
"""Summarize the complete four-model reference used by the BIBM paper."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.common import ARCHITECTURES, DEFAULT_DATASETS


REFERENCE = ROOT / "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv"


def summarize_reference(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = frame.loc[frame["mapping_variant"].eq("consensus_five_class")].copy()
    keys = ["architecture", "source_dataset", "target_dataset"]
    expected = {
        (architecture, source, target)
        for architecture in ARCHITECTURES
        for source in DEFAULT_DATASETS
        for target in DEFAULT_DATASETS
    }
    observed = set(baseline[keys].itertuples(index=False, name=None))
    if baseline.duplicated(keys).any() or observed != expected:
        raise ValueError("Reference must contain exactly 25 unique cells for each of four models")
    baseline["macro_auroc"] = pd.to_numeric(baseline["macro_auroc"], errors="raise")
    if not baseline["macro_auroc"].between(0, 1).all():
        raise ValueError("Reference contains missing or invalid AUROC values")
    diagonal = baseline["source_dataset"].eq(baseline["target_dataset"])
    local = baseline.loc[diagonal].groupby("architecture")["macro_auroc"].mean()
    external = baseline.loc[~diagonal].groupby("architecture")["macro_auroc"].mean()
    summary = pd.DataFrame({"diagonal_macro_auroc": local, "cross_dataset_macro_auroc": external})
    summary["generalization_gap"] = local - external
    summary = summary.sort_values("cross_dataset_macro_auroc", ascending=False).reset_index()
    return baseline, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/bibm2026")
    args = parser.parse_args()
    baseline, summary = summarize_reference(pd.read_csv(REFERENCE))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "model_summary.csv", index=False)
    for architecture, rows in baseline.groupby("architecture"):
        rows.to_csv(args.output_dir / f"{architecture}_five_label_matrix.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nValidated {len(baseline)} cells; wrote summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
