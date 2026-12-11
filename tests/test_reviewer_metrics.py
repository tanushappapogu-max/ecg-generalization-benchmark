"""Checks for reporting mistakes that would change reviewer-facing conclusions."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.common import ARCHITECTURES, DEFAULT_DATASETS
from src.evaluation.posthoc_binary_from_predictions import score_cell, summarize_binary_cells
from src.evaluation.reviewer_metrics import canonical_model_summary, endpoint_reports


@pytest.fixture
def binary_cells():
    rows = []
    for architecture in ARCHITECTURES:
        for source in DEFAULT_DATASETS:
            for target in DEFAULT_DATASETS:
                diagonal = source == target
                for aggregation in ("max_abnormal", "noisy_or", "one_minus_normal"):
                    rows.append({
                        "architecture": architecture, "source_dataset": source,
                        "target_dataset": target, "aggregation": aggregation,
                        "five_label_macro_auroc_all_records": 0.98 if diagonal else 0.78,
                        "five_label_macro_auroc_binary_eligible_records": 0.95 if diagonal else 0.85,
                        "binary_auroc": 0.90 if diagonal else 0.86,
                        "record_count_original": 110, "record_count_scored": 100,
                        "excluded_all_zero_count": 10,
                    })
    return pd.DataFrame(rows)


def test_primary_reduction_uses_matched_records_and_distinct_sensitivity(binary_cells):
    summary = summarize_binary_cells(binary_cells)
    # Matched gap .10 to .04 gives 60%; unmatched gap .20 gives 80%.
    assert np.allclose(summary.matched_percent_gap_reduction, 60)
    assert np.allclose(summary.unmatched_all_record_percent_gap_reduction_sensitivity, 80)
    assert "percent_gap_reduction" not in summary
    assert not any("bootstrap" in name for name in summary)
    assert summary.summary_schema_version.eq(2).all()


def test_decomposition_exposes_source_diagonal_drop(binary_cells):
    reports = endpoint_reports(binary_cells)
    summary = reports["endpoint_summary"]
    assert np.allclose(summary.source_diagonal_decrease_contribution, 0.05)
    assert np.allclose(summary.external_auroc_increase_contribution, 0.01)
    assert np.allclose(summary.matched_absolute_gap_reduction, 0.06)
    cells = reports["endpoint_decomposition_cells"]
    assert len(cells) == 240
    assert np.allclose(cells.matched_absolute_gap_reduction,
                       cells.matched_five_label_gap - cells.binary_gap)
    assert summary.loc[summary.model_set.eq("from_scratch"), "external_cell_count"].eq(60).all()
    assert summary.loc[summary.model_set.eq("all_four"), "external_cell_count"].eq(80).all()


@pytest.mark.parametrize("corrupt", ["missing", "duplicate", "nan"])
def test_rejects_changed_averaging_set(binary_cells, corrupt):
    if corrupt == "missing":
        binary_cells = binary_cells.iloc[1:]
    elif corrupt == "duplicate":
        binary_cells = pd.concat([binary_cells, binary_cells.iloc[[0]]])
    else:
        binary_cells.loc[0, "binary_auroc"] = np.nan
    with pytest.raises(ValueError):
        endpoint_reports(binary_cells)


def test_rejects_mismatched_eligible_cohorts(binary_cells):
    binary_cells.loc[0, "record_count_scored"] = 99
    binary_cells.loc[0, "excluded_all_zero_count"] = 11
    with pytest.raises(ValueError, match="Inconsistent endpoint record counts"):
        endpoint_reports(binary_cells)


def test_negative_gap_is_retained_without_relative_reduction(binary_cells):
    diagonal = binary_cells.source_dataset.eq(binary_cells.target_dataset)
    binary_cells.loc[diagonal, "five_label_macro_auroc_binary_eligible_records"] = 0.8
    summaries = endpoint_reports(binary_cells)["endpoint_summary"]
    assert np.allclose(summaries.matched_five_label_gap, -0.05)
    assert summaries.matched_percent_gap_reduction.isna().all()
    assert np.allclose(summaries.matched_absolute_gap_reduction, -0.09)


def test_model_pooling_is_labeled_and_keeps_ecg_fm_separate(binary_cells):
    mapping = binary_cells.loc[binary_cells.aggregation.eq("max_abnormal"), ["architecture", "source_dataset", "target_dataset"]].copy()
    mapping["mapping_variant"] = "consensus_five_class"
    mapping["macro_auroc"] = np.where(mapping.architecture.eq("ecg_fm"), 0.7, 0.9)
    summary = canonical_model_summary(mapping).set_index("model_set")
    assert summary.loc["from_scratch", "mean_external_macro_auroc"] == pytest.approx(0.9)
    assert summary.loc["all_four", "mean_external_macro_auroc"] == pytest.approx(0.85)
    assert summary.loc["ecg_fm", "mean_external_macro_auroc"] == pytest.approx(0.7)


def test_missing_class_does_not_silently_change_five_label_macro():
    frame = pd.DataFrame({
        "target_normal": [1, 0, 0],
        "target_af_afl": [0, 1, 0],
        "target_av_block_1": [0, 0, 0],
        "target_lbbb": [0, 0, 1],
        "target_rbbb": [0, 1, 0],
    })
    for label in ("normal", "af_afl", "av_block_1", "lbbb", "rbbb"):
        frame[f"probability_{label}"] = [0.2, 0.3, 0.4]
    scored = score_cell(frame, "max_abnormal")
    assert scored["defined_label_count_all_records"] == 4
    assert np.isnan(scored["five_label_macro_auroc_all_records"])
    assert np.isnan(scored["five_label_macro_auroc_binary_eligible_records"])


@pytest.fixture
def prediction_cell():
    frame = pd.DataFrame()
    labels = ("normal", "af_afl", "av_block_1", "lbbb", "rbbb")
    for index, label in enumerate(labels):
        frame[f"target_{label}"] = [float(index == row) for row in range(6)]
        frame[f"probability_{label}"] = [0.7 if index == row else 0.2 for row in range(6)]
    return frame


@pytest.mark.parametrize("value", [np.nan, np.inf, -1, 0.5, 2])
def test_score_cell_rejects_unknown_or_nonbinary_diagnosis(prediction_cell, value):
    prediction_cell.loc[0, "target_av_block_1"] = value
    with pytest.raises(ValueError, match="finite binary"):
        score_cell(prediction_cell, "max_abnormal")


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1])
def test_score_cell_rejects_invalid_probability_before_aggregation(prediction_cell, value):
    # This record would otherwise be excluded for having no labels; validation
    # still protects the original five-class comparator from corrupt inputs.
    prediction_cell.loc[5, "probability_normal"] = value
    with pytest.raises(ValueError, match="finite values"):
        score_cell(prediction_cell, "max_abnormal")


@pytest.mark.parametrize("corrupt", ["diagonal", "external", "group", "duplicate", "null", "out_of_range"])
def test_binary_summary_rejects_incomplete_or_invalid_groups(binary_cells, corrupt):
    if corrupt == "diagonal":
        binary_cells = binary_cells.drop(binary_cells.index[0])
    elif corrupt == "external":
        binary_cells = binary_cells.drop(binary_cells.index[3])
    elif corrupt == "group":
        binary_cells = binary_cells.loc[~(binary_cells.architecture.eq("resnet1d") & binary_cells.aggregation.eq("max_abnormal"))]
    elif corrupt == "duplicate":
        binary_cells = pd.concat([binary_cells, binary_cells.iloc[[0]]])
    elif corrupt == "null":
        binary_cells.loc[0, "architecture"] = None
    else:
        binary_cells.loc[0, "binary_auroc"] = 1.1
    with pytest.raises(ValueError):
        summarize_binary_cells(binary_cells)


def test_binary_summary_allows_complete_two_dataset_subset(binary_cells):
    selected = DEFAULT_DATASETS[:2]
    subset = binary_cells.loc[binary_cells.source_dataset.isin(selected) & binary_cells.target_dataset.isin(selected)]
    summary = summarize_binary_cells(subset, datasets=selected)
    assert len(summary) == 12
    assert np.allclose(summary.matched_percent_gap_reduction, 60)
    assert len(summarize_binary_cells(subset)) == 12
    with pytest.raises(ValueError, match="complete source-target square"):
        summarize_binary_cells(subset, datasets=DEFAULT_DATASETS)


def test_binary_summary_cannot_estimate_external_gap_from_one_dataset(binary_cells):
    subset = binary_cells.loc[binary_cells.source_dataset.eq("ptbxl") & binary_cells.target_dataset.eq("ptbxl")]
    with pytest.raises(ValueError, match="At least two distinct"):
        summarize_binary_cells(subset)
