#!/usr/bin/env python3
"""Audit prevalence-sensitive precision and calibration from fixed ECG predictions.

The counterfactual AP calculation changes *only* the positive/negative case
weights on each target test set so that its weighted prevalence equals the
source training prevalence. It does not change records, scores, or AUROC and
must not be interpreted as a causal estimate of population shift.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURES = ("resnet1d", "inception_time", "transformer", "ecg_fm")
DATASETS = ("ptbxl", "cpsc2018", "georgia", "mimic_iv", "code_ii")
LABELS = ("normal", "af_afl", "av_block_1", "lbbb", "rbbb")


def prevalence_weights(y: np.ndarray, reference_prevalence: float) -> np.ndarray:
    """Return case weights summing to one at the chosen binary prevalence."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both classes are required for prevalence standardization")
    if not 0 < reference_prevalence < 1:
        raise ValueError("Reference prevalence must be strictly between zero and one")
    return np.where(
        y == 1,
        reference_prevalence / n_pos,
        (1 - reference_prevalence) / n_neg,
    )


def score_label(
    y: np.ndarray, probability: np.ndarray, source_train_prevalence: float
) -> dict[str, float | int]:
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if y.ndim != 1 or probability.shape != y.shape or len(y) == 0:
        raise ValueError("Targets and probabilities must be nonempty aligned vectors")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Targets must be binary")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    positives = int(y.sum())
    negatives = len(y) - positives
    prevalence = positives / len(y)
    result: dict[str, float | int] = {
        "record_count": len(y),
        "positive_count": positives,
        "negative_count": negatives,
        "source_train_prevalence": source_train_prevalence,
        "target_test_prevalence": prevalence,
        "mean_predicted_probability": float(probability.mean()),
        "calibration_in_the_large_error": float(probability.mean() - prevalence),
        "brier_score": float(brier_score_loss(y, probability)),
        "auroc": math.nan,
        "average_precision_observed": math.nan,
        "average_precision_source_prevalence": math.nan,
        "ap_change_due_to_prevalence_standardization": math.nan,
    }
    if positives and negatives:
        weights = prevalence_weights(y, source_train_prevalence)
        observed = float(average_precision_score(y, probability))
        standardized = float(average_precision_score(y, probability, sample_weight=weights))
        result.update(
            auroc=float(roc_auc_score(y, probability)),
            average_precision_observed=observed,
            average_precision_source_prevalence=standardized,
            ap_change_due_to_prevalence_standardization=standardized - observed,
        )
    return result


def _read_predictions(path: Path) -> pd.DataFrame:
    required = ["record_id"] + [
        column for label in LABELS for column in (f"target_{label}", f"probability_{label}")
    ]
    frame = pd.read_csv(path, dtype={"record_id": str}, usecols=required)
    if frame["record_id"].isna().any() or frame["record_id"].duplicated().any():
        raise ValueError(f"Missing or duplicate record IDs: {path}")
    if frame[required].isna().any().any():
        raise ValueError(f"Missing targets or scores: {path}")
    return frame


def _check_manifest(frame: pd.DataFrame, path: Path, target: str, manifest_root: Path) -> None:
    manifest = pd.read_csv(
        manifest_root / f"{target}_week2.csv",
        dtype={"record_id": str},
        usecols=["record_id", "split", *LABELS],
    )
    test = manifest.loc[manifest["split"].eq("test"), ["record_id", *LABELS]]
    joined = frame.merge(test, on="record_id", how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Predictions contain records outside {target} test split: {path}")
    for label in LABELS:
        if not joined[f"target_{label}"].eq(joined[label]).all():
            raise ValueError(f"Prediction/manifest target mismatch for {label}: {path}")


def run(
    prediction_root: Path,
    output_dir: Path,
    prevalence_path: Path,
    reference_path: Path,
    manifest_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prevalence = pd.read_csv(prevalence_path).set_index("dataset")
    reference = pd.read_csv(reference_path)
    reference = reference.loc[reference["mapping_variant"].eq("consensus_five_class")]
    reference = reference.set_index(["architecture", "source_dataset", "target_dataset"])
    rows: list[dict[str, object]] = []
    seen_target: dict[str, pd.DataFrame] = {}
    max_auc_error = 0.0

    for architecture in ARCHITECTURES:
        for source in DATASETS:
            for target in DATASETS:
                path = prediction_root / architecture / f"{source}__to__{target}" / "test_predictions.csv"
                if not path.is_file():
                    raise FileNotFoundError(path)
                frame = _read_predictions(path)
                _check_manifest(frame, path, target, manifest_root)
                target_view = frame[["record_id", *[f"target_{label}" for label in LABELS]]]
                if target not in seen_target:
                    seen_target[target] = target_view.sort_values("record_id").reset_index(drop=True)
                elif not seen_target[target].equals(
                    target_view.sort_values("record_id").reset_index(drop=True)
                ):
                    raise ValueError(f"Record IDs or targets differ across predictions for {target}: {path}")
                key = (architecture, source, target)
                expected = reference.loc[key]
                class_aucs: list[float] = []
                for label in LABELS:
                    metrics = score_label(
                        frame[f"target_{label}"].to_numpy(int),
                        frame[f"probability_{label}"].to_numpy(float),
                        float(prevalence.loc[source, f"train_prevalence_{label}"]),
                    )
                    observed_auc = metrics["auroc"]
                    published_auc = float(expected[f"auroc_{label}"])
                    if math.isfinite(observed_auc) and math.isfinite(published_auc):
                        error = abs(observed_auc - published_auc)
                        max_auc_error = max(max_auc_error, error)
                        if error > 1e-6:
                            raise ValueError(f"AUROC does not reproduce reference for {key}, {label}: {error}")
                    class_aucs.append(observed_auc)
                    rows.append(
                        {
                            "architecture": architecture,
                            "source_dataset": source,
                            "target_dataset": target,
                            "is_diagonal": source == target,
                            "label": label,
                            **metrics,
                        }
                    )
                macro = float(np.nanmean(class_aucs))
                macro_error = abs(macro - float(expected["macro_auroc"]))
                max_auc_error = max(max_auc_error, macro_error)
                if macro_error > 1e-6:
                    raise ValueError(f"Macro AUROC does not reproduce reference for {key}: {macro_error}")

    cells = pd.DataFrame(rows)
    diagonals = cells.loc[cells["is_diagonal"], [
        "architecture", "source_dataset", "label",
        "average_precision_observed", "average_precision_source_prevalence",
    ]].rename(columns={
        "average_precision_observed": "source_diagonal_ap_observed",
        "average_precision_source_prevalence": "source_diagonal_ap_source_prevalence",
    })
    external = cells.loc[~cells["is_diagonal"]].merge(
        diagonals, on=["architecture", "source_dataset", "label"], validate="many_to_one"
    )
    external["observed_ap_gap"] = (
        external["source_diagonal_ap_observed"] - external["average_precision_observed"]
    )
    external["prevalence_standardized_ap_gap"] = (
        external["source_diagonal_ap_source_prevalence"]
        - external["average_precision_source_prevalence"]
    )
    external["gap_change_after_prevalence_standardization"] = (
        external["prevalence_standardized_ap_gap"] - external["observed_ap_gap"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(output_dir / "prevalence_calibration_cells.csv", index=False)
    external.to_csv(output_dir / "prevalence_calibration_external_gaps.csv", index=False)
    audit = {
        "status": "COMPLETE_PREVALENCE_CALIBRATION_AUDIT",
        "prediction_cells": int(cells[["architecture", "source_dataset", "target_dataset"]].drop_duplicates().shape[0]),
        "label_cells": int(len(cells)),
        "external_label_cells": int(len(external)),
        "max_absolute_reproduced_auroc_error": max_auc_error,
        "methods": {
            "average_precision_observed": "Unweighted average precision on target test records.",
            "average_precision_source_prevalence": (
                "Target-test positive and negative cases are weighted to the source TRAIN class prevalence; "
                "scores and target-conditional score distributions are fixed."
            ),
            "calibration_in_the_large_error": "Mean predicted probability minus observed target-test prevalence.",
            "brier_score": "Mean squared error of probability versus binary target; not a pure calibration metric.",
            "gap_change_after_prevalence_standardization": (
                "Standardized source-diagonal-minus-external AP gap minus observed AP gap; "
                "positive means the standardized gap is larger."
            ),
        },
        "limitations": [
            "This is a reweighting analysis, not a causal estimate of population shift.",
            "Calibration was evaluated without target-data recalibration.",
            "Only the five harmonized labels are evaluated; omitted native diagnoses are not recovered.",
            "Rare-class results should be interpreted with the reported positive counts.",
        ],
    }
    (output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return cells, external


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis_outputs" / "prevalence_calibration")
    parser.add_argument("--prevalence-csv", type=Path, default=ROOT / "analysis_outputs" / "pi_revision" / "label_prevalence_by_split.csv")
    parser.add_argument("--reference-csv", type=Path, default=ROOT / "analysis_outputs" / "reviewer_posthoc_mapping" / "posthoc_mapping_matrix_long.csv")
    parser.add_argument("--manifest-root", type=Path, default=ROOT / "data" / "week2")
    args = parser.parse_args()
    cells, external = run(args.prediction_root, args.output_dir, args.prevalence_csv, args.reference_csv, args.manifest_root)
    print(f"Verified {len(cells) // len(LABELS)} prediction cells; wrote {len(external)} external label-cell analyses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
