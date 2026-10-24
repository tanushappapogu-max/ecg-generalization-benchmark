from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.prevalence_calibration_audit import prevalence_weights, score_label


def test_prevalence_weights_match_reference() -> None:
    y = np.array([1, 0, 0, 0, 0], dtype=int)
    weights = prevalence_weights(y, 0.5)
    assert weights.sum() == pytest.approx(1.0)
    assert weights[y == 1].sum() == pytest.approx(0.5)
    assert weights[y == 0].sum() == pytest.approx(0.5)


def test_standardized_ap_changes_but_auc_does_not() -> None:
    y = np.array([1, 0, 0, 0, 1, 0], dtype=int)
    probability = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    result = score_label(y, probability, 0.8)
    assert result["target_test_prevalence"] == pytest.approx(1 / 3)
    assert result["average_precision_source_prevalence"] > result["average_precision_observed"]
    assert 0 <= result["auroc"] <= 1
    assert result["calibration_in_the_large_error"] == pytest.approx(probability.mean() - y.mean())
    assert result["brier_score"] == pytest.approx(np.mean((probability - y) ** 2))


def test_invalid_scores_are_rejected() -> None:
    with pytest.raises(ValueError, match="Probabilities"):
        score_label(np.array([0, 1]), np.array([0.2, 1.2]), 0.5)


def test_single_class_has_no_ap_or_auc() -> None:
    result = score_label(np.array([0, 0]), np.array([0.1, 0.2]), 0.2)
    assert np.isnan(result["auroc"])
    assert np.isnan(result["average_precision_observed"])
    assert np.isfinite(result["brier_score"])
