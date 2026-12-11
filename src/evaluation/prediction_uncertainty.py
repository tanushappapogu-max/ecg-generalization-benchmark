"""Conditional test-cohort uncertainty from fixed, identified predictions.

Patient clustering is opt-in: a column named subject_id alone is not proof that
identifiers represent patients. Callers must establish identifier provenance.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def validate_predictions(frame: pd.DataFrame) -> list[str]:
    labels = sorted(c.removeprefix("target_") for c in frame if c.startswith("target_"))
    if not labels or frame.empty:
        raise ValueError("Predictions must contain records and target_* columns")
    missing = [f"probability_{label}" for label in labels if f"probability_{label}" not in frame]
    if missing:
        raise ValueError(f"Prediction probabilities missing: {missing}")
    for label in labels:
        truth = frame[f"target_{label}"].to_numpy(dtype=float)
        scores = frame[f"probability_{label}"].to_numpy(dtype=float)
        if not np.isfinite(truth).all() or not np.isin(truth, [0, 1]).all():
            raise ValueError(f"{label}: targets must be observed binary values; mask missing labels explicitly")
        if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError(f"{label}: probabilities must be finite and between zero and one")
    return labels


def _cluster_groups(frame: pd.DataFrame, cluster_column: str | None) -> list[np.ndarray] | None:
    if cluster_column is None:
        return None
    if cluster_column not in frame or frame[cluster_column].isna().any():
        raise ValueError("Patient identifiers must be present for every prediction")
    if frame[cluster_column].astype(str).str.strip().eq("").any():
        raise ValueError("Patient identifiers cannot be blank")
    return [np.asarray(index, dtype=int) for index in frame.reset_index(drop=True).groupby(cluster_column, sort=False).indices.values()]


def _draw(n: int, groups: list[np.ndarray] | None, rng: np.random.Generator) -> np.ndarray:
    if groups is None:
        return rng.integers(0, n, size=n)
    # A sampled patient contributes all recordings, including repeated draws.
    return np.concatenate([groups[i] for i in rng.integers(0, len(groups), size=len(groups))])


def _values(frame: pd.DataFrame, labels: list[str], index: np.ndarray) -> dict[str, float]:
    values: dict[str, float] = {}
    for metric, scorer in (("auroc", roc_auc_score), ("ap", average_precision_score)):
        per_class = []
        for label in labels:
            truth = frame[f"target_{label}"].to_numpy()[index]
            score = frame[f"probability_{label}"].to_numpy()[index]
            # Both outcomes are required for both metrics by declared policy.
            value = float(scorer(truth, score)) if np.unique(truth).size == 2 else np.nan
            values[f"{metric}_{label}"] = value
            per_class.append(value)
        # Never change the endpoint set when a bootstrap draw loses a class.
        values[f"macro_{metric}"] = float(np.mean(per_class))
    return values


def bootstrap_metrics(
    frame: pd.DataFrame, *, replicates: int, rng: np.random.Generator,
    cluster_column: str | None = None, paired: pd.DataFrame | None = None,
) -> list[dict[str, object]]:
    """Percentile intervals or paired left-minus-right metric differences.

    With paired predictions, record_id is mandatory and exact cohort, targets,
    and patient memberships must match. Resampled indices are shared.
    """
    if replicates <= 0:
        raise ValueError("replicates must be positive")
    frame = frame.reset_index(drop=True)
    labels = validate_predictions(frame)
    groups = _cluster_groups(frame, cluster_column)
    if paired is not None:
        for candidate in (frame, paired):
            if "record_id" not in candidate or candidate.record_id.isna().any() or candidate.record_id.duplicated().any():
                raise ValueError("Paired comparison requires unique nonmissing record_id values")
        if set(frame.record_id) != set(paired.record_id):
            raise ValueError("Paired comparison requires identical record cohorts")
        paired = paired.set_index("record_id").loc[frame.record_id].reset_index()
        if validate_predictions(paired) != labels:
            raise ValueError("Paired endpoint sets differ")
        for column in [f"target_{label}" for label in labels] + ([cluster_column] if cluster_column else []):
            if not frame[column].equals(paired[column]):
                raise ValueError(f"Paired data disagree in {column}")
    point = _values(frame, labels, np.arange(len(frame)))
    samples: dict[str, list[float]] = {key: [] for key in point}
    if paired is not None:
        other = _values(paired, labels, np.arange(len(frame)))
        point = {key: value - other[key] for key, value in point.items()}
    for _ in range(replicates):
        index = _draw(len(frame), groups, rng)
        values = _values(frame, labels, index)
        if paired is not None:
            other = _values(paired, labels, index)
            values = {key: value - other[key] for key, value in values.items()}
        for key, value in values.items():
            if np.isfinite(value):
                samples[key].append(value)
    rows = []
    for metric, values in samples.items():
        label = next((label for label in labels if metric in (f"auroc_{label}", f"ap_{label}")), None)
        positives = int(frame[f"target_{label}"].sum()) if label else None
        rows.append({
            "metric": metric, "point_estimate": point[metric],
            "comparison": "left_minus_right" if paired is not None else "single_model",
            "record_count": len(frame), "positive_count": positives,
            "negative_count": len(frame) - positives if positives is not None else None,
            "prevalence": positives / len(frame) if positives is not None else None,
            "resampling_unit": "patient" if groups is not None else "record",
            "resampling_unit_count": len(groups) if groups is not None else len(frame),
            "bootstrap_requested_replicates": replicates,
            "bootstrap_valid_replicates": len(values),
            "bootstrap_invalid_replicates": replicates - len(values),
            "ci_95_lower": float(np.quantile(values, .025)) if values else np.nan,
            "ci_95_upper": float(np.quantile(values, .975)) if values else np.nan,
            "uncertainty_scope": "test_cohort_conditional_on_fixed_trained_models",
            "missing_class_policy": "undefined_if_either_outcome_absent;fixed_endpoint_macro",
            "dependence_note": "patient_ids_asserted_genuine_by_caller" if groups is not None else "within_patient_dependence_unresolved",
        })
    return rows


def attach_patients(predictions: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Join explicitly verified patient IDs to held-out prediction record IDs."""
    required = {"record_id", "subject_id", "split"}
    if not required.issubset(manifest):
        raise ValueError("Patient manifest requires record_id, subject_id, and split")
    if "record_id" not in predictions or predictions.record_id.duplicated().any():
        raise ValueError("Predictions require unique record_id values")
    if manifest.groupby("subject_id")["split"].nunique().gt(1).any():
        raise ValueError("Patient manifest contains patients spanning multiple splits")
    test = manifest.loc[manifest.split.eq("test"), ["record_id", "subject_id"]]
    if test.record_id.duplicated().any():
        raise ValueError("Patient manifest has duplicate test record IDs")
    if "subject_id" in predictions:
        original = predictions["subject_id"].reset_index(drop=True)
        joined = predictions.drop(columns="subject_id").merge(test, on="record_id", how="left", validate="one_to_one", sort=False)
        if not original.equals(joined.subject_id):
            raise ValueError("Prediction patient IDs disagree with verified manifest")
    else:
        joined = predictions.merge(test, on="record_id", how="left", validate="one_to_one", sort=False)
    _cluster_groups(joined, "subject_id")
    return joined


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--paired-predictions", type=Path)
    parser.add_argument("--patient-manifest", type=Path, help="Caller has verified genuine patient IDs; surrogate IDs are not valid")
    parser.add_argument("--allow-record-bootstrap", action="store_true")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.patient_manifest and not args.allow_record_bootstrap:
        parser.error("Supply a verified --patient-manifest or explicitly allow recording-level bootstrap")
    frame = pd.read_csv(args.predictions, dtype={"record_id": str, "subject_id": str})
    paired = pd.read_csv(args.paired_predictions, dtype={"record_id": str, "subject_id": str}) if args.paired_predictions else None
    if args.patient_manifest:
        manifest = pd.read_csv(args.patient_manifest, dtype={"record_id": str, "subject_id": str})
        frame = attach_patients(frame, manifest)
        if paired is not None:
            paired = attach_patients(paired, manifest)
    rows = bootstrap_metrics(frame, paired=paired, cluster_column="subject_id" if args.patient_manifest else None,
                             replicates=args.replicates, rng=np.random.default_rng(args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
