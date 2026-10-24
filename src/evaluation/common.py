"""Shared matrix metadata and table helpers without model dependencies.

Offline analysis of saved results should not require PyTorch or pretrained
model libraries. Training/evaluation modules re-export these helpers so existing
imports remain valid.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import pandas as pd


DEFAULT_DATASETS = ("ptbxl", "cpsc2018", "georgia", "mimic_iv", "code_ii")
ARCHITECTURES = ("ecg_fm", "inception_time", "resnet1d", "transformer")


def parse_named_paths(values: Sequence[str]) -> dict[str, Path]:
    """Parse repeatable ``DATASET=PATH`` command-line values."""

    result: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name.strip() or not path.strip():
            raise ValueError(f"Expected DATASET=PATH, got {value!r}")
        key = name.strip()
        if key in result:
            raise ValueError(f"Duplicate path for dataset {key!r}")
        result[key] = Path(path).expanduser()
    return result


def generalization_gap(rows: pd.DataFrame, metric: str) -> dict[str, float | int]:
    """Summarize diagonal and off-diagonal AUROC from completed cells only."""

    required = {"source_dataset", "target_dataset", "status", metric}
    missing = sorted(required - set(rows.columns))
    if missing:
        raise ValueError(f"Matrix rows are missing columns: {missing}")
    complete = rows.loc[rows["status"].eq("COMPLETE")].copy()
    complete[metric] = pd.to_numeric(complete[metric], errors="coerce")
    complete = complete.loc[complete[metric].notna()]
    diagonal = complete.loc[
        complete["source_dataset"].eq(complete["target_dataset"]), metric
    ]
    cross = complete.loc[
        complete["source_dataset"].ne(complete["target_dataset"]), metric
    ]
    diagonal_mean = float(diagonal.mean()) if len(diagonal) else math.nan
    cross_mean = float(cross.mean()) if len(cross) else math.nan
    gap = (
        diagonal_mean - cross_mean
        if math.isfinite(diagonal_mean) and math.isfinite(cross_mean)
        else math.nan
    )
    return {
        "completed_in_domain_cells": int(len(diagonal)),
        "completed_cross_dataset_cells": int(len(cross)),
        "mean_in_domain_auroc": diagonal_mean,
        "mean_cross_dataset_auroc": cross_mean,
        "generalization_gap": gap,
    }


def compare_gaps(five_label_gap: float, binary_gap: float) -> dict[str, float]:
    absolute = five_label_gap - binary_gap
    percentage = (
        100.0 * absolute / five_label_gap
        if math.isfinite(five_label_gap) and five_label_gap != 0
        else math.nan
    )
    return {
        "absolute_gap_disappearance": absolute,
        "percent_gap_disappearance": percentage,
    }
