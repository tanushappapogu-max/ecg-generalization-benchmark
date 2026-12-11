import numpy as np
import pandas as pd
import pytest

from src.evaluation.prediction_uncertainty import (
    _cluster_groups, _draw, attach_patients, bootstrap_metrics,
)


def predictions():
    return pd.DataFrame({
        "record_id": ["a", "b", "c", "d"],
        "subject_id": ["p1", "p1", "p2", "p3"],
        "target_normal": [1, 1, 0, 0],
        "probability_normal": [.9, .8, .4, .2],
        "target_rare": [0, 0, 0, 1],
        "probability_rare": [.1, .2, .3, .9],
    })


def test_cluster_sampling_keeps_all_records_and_repeats_whole_patient():
    frame = predictions()
    groups = _cluster_groups(frame, "subject_id")
    rng = np.random.default_rng(19)
    variable_lengths = set()
    for _ in range(25):
        index = _draw(len(frame), groups, rng)
        variable_lengths.add(len(index))
        assert np.count_nonzero(index == 0) == np.count_nonzero(index == 1)
    assert len(variable_lengths) > 1  # patient resampling need not preserve record count


def test_rare_class_lost_draws_never_reduce_macro_endpoint_set():
    rows = {r["metric"]: r for r in bootstrap_metrics(
        predictions(), replicates=100, rng=np.random.default_rng(2), cluster_column="subject_id")}
    assert 0 < rows["auroc_rare"]["bootstrap_invalid_replicates"] < 100
    assert rows["macro_auroc"]["bootstrap_valid_replicates"] <= rows["auroc_rare"]["bootstrap_valid_replicates"]
    assert rows["auroc_rare"]["positive_count"] == 1
    assert rows["ap_rare"]["prevalence"] == .25
    assert rows["macro_auroc"]["resampling_unit"] == "patient"


def test_paired_identical_models_have_zero_difference_despite_row_order():
    frame = predictions()
    rows = bootstrap_metrics(frame, paired=frame.iloc[::-1], replicates=60,
                             rng=np.random.default_rng(8), cluster_column="subject_id")
    assert all(r["point_estimate"] == 0 for r in rows)
    assert all(r["ci_95_lower"] == r["ci_95_upper"] == 0 for r in rows)


def test_paired_targets_or_patient_memberships_must_match():
    frame = predictions()
    other = frame.copy()
    other.loc[0, "target_normal"] = 0
    with pytest.raises(ValueError, match="disagree"):
        bootstrap_metrics(frame, paired=other, replicates=10, rng=np.random.default_rng(1))
    other = frame.copy()
    other.loc[0, "subject_id"] = "p4"
    with pytest.raises(ValueError, match="disagree"):
        bootstrap_metrics(frame, paired=other, cluster_column="subject_id", replicates=10, rng=np.random.default_rng(1))


def test_absent_endpoint_is_undefined_instead_of_dropped():
    frame = predictions()
    frame["target_rare"] = 0
    rows = {r["metric"]: r for r in bootstrap_metrics(frame, replicates=10, rng=np.random.default_rng(3))}
    assert np.isnan(rows["macro_auroc"]["point_estimate"])
    assert rows["macro_auroc"]["bootstrap_valid_replicates"] == 0
    assert np.isnan(rows["macro_ap"]["ci_95_upper"])
    assert rows["auroc_normal"]["bootstrap_valid_replicates"] > 0


def test_manifest_join_rejects_unmatched_predictions_and_patient_leakage():
    frame = predictions().drop(columns="subject_id")
    manifest = predictions()[["record_id", "subject_id"]].assign(split="test")
    joined = attach_patients(frame, manifest)
    assert joined.subject_id.tolist() == ["p1", "p1", "p2", "p3"]
    with pytest.raises(ValueError, match="present"):
        attach_patients(frame, manifest.iloc[1:])
    leaked = pd.concat([manifest, pd.DataFrame({"record_id": ["e"], "subject_id": ["p1"], "split": ["train"]})])
    with pytest.raises(ValueError, match="multiple splits"):
        attach_patients(frame, leaked)
