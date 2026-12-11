from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.revision_data_audit import audit_manifest


def manifest(dataset="ptbxl"):
    return pd.DataFrame({
        "dataset": [dataset] * 6, "record_id": list("abcdef"),
        "subject_id": list("123456"), "signal_path": list("abcdef"),
        "split": ["train", "train", "validation", "validation", "test", "test"],
        "normal": [1, 0, 1, 0, 0, 1], "af_afl": [0, 0, 1, 1, 0, 0],
        "av_block_1": [0] * 6, "lbbb": [0] * 6, "rbbb": [0] * 6,
        "mapping_version": ["v1"] * 6, "split_version": ["v1"] * 6,
    })


def test_binary_eligibility_counts_conflicts_as_abnormal_and_excludes_all_zero():
    audit = audit_manifest(manifest(), "ptbxl")
    validation = next(row for row in audit["endpoints"] if row["split"] == "validation")
    assert validation["normal_and_benchmark_abnormal_count"] == 1
    assert validation["binary_positive_count"] == 2
    assert validation["binary_negative_count"] == 0
    test = next(row for row in audit["endpoints"] if row["split"] == "test")
    assert test["all_zero_five_label_count"] == 1
    assert test["binary_eligible_count"] == 1
    assert test["binary_negative_count"] == 1


def test_surrogate_unique_ids_do_not_prove_patient_independence():
    audit = audit_manifest(manifest("georgia"), "georgia")
    assert audit["status"] == "PASS_METADATA_ONLY"
    assert not any(row["patient_independence_established_by_metadata"] for row in audit["cohorts"])


@pytest.mark.parametrize("field", ["record_id", "subject_id", "signal_path"])
def test_split_overlap_fails_metadata_audit(field):
    frame = manifest()
    frame.loc[4, field] = frame.loc[0, field]
    assert audit_manifest(frame, "ptbxl")["status"] == "FAIL"


@pytest.mark.parametrize("value", [None, 0.5, -1, 2])
def test_unknown_labels_are_not_assumed_negative(value):
    frame = manifest()
    frame["lbbb"] = frame["lbbb"].astype(object)
    frame.loc[0, "lbbb"] = value
    with pytest.raises(ValueError, match="binary"):
        audit_manifest(frame, "ptbxl")


def test_missing_subject_is_not_silently_excluded_from_overlap_check():
    frame = manifest()
    frame.loc[0, "subject_id"] = None
    with pytest.raises(ValueError, match="missing subject_id"):
        audit_manifest(frame, "ptbxl")
