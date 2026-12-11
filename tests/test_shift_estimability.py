from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.shift_estimability import (
    attach_gaps,
    descriptive_groups,
    design_audit,
    validate_shifts,
)


ROOT = Path(__file__).resolve().parents[1]


def reference_shifts():
    return pd.read_csv(ROOT / "results/shift_metadata/shift_vectors.csv")


def reference_results():
    return pd.read_csv(ROOT / "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv")


def test_constant_ls_and_code_confounded_ds_do_not_add_adjusted_rank():
    audit = design_audit(reference_shifts())
    assert audit["ordered_pair_count"] == 20
    assert audit["indicator_design_rank"] == 3
    assert audit["source_target_design_rank"] == 9
    assert audit["source_target_plus_indicators_rank"] == 10
    assert audit["indicators"]["LS"]["constant"]
    assert not audit["indicators"]["LS"]["adds_rank_beyond_source_target"]
    assert not audit["indicators"]["DS"]["adds_rank_beyond_source_target"]
    assert audit["indicators"]["PS"]["adds_rank_beyond_source_target"]
    assert audit["ds_exactly_code_involvement"]


def test_ds_is_not_assumed_confounded_for_every_input():
    shifts = reference_shifts()
    shifts.loc[0, "DS"] = 1 - shifts.loc[0, "DS"]
    audit = design_audit(shifts)
    assert not audit["ds_exactly_code_involvement"]
    assert audit["indicators"]["DS"]["adds_rank_beyond_source_target"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "nonbinary", "diagonal"])
def test_malformed_design_is_rejected(mutation):
    shifts = reference_shifts()
    if mutation == "missing":
        shifts = shifts.iloc[:-1]
    elif mutation == "duplicate":
        shifts = pd.concat([shifts, shifts.iloc[[0]]])
    elif mutation == "nonbinary":
        shifts.loc[0, "PS"] = 2
    else:
        shifts.loc[0, "target_dataset"] = shifts.loc[0, "source_dataset"]
    with pytest.raises(ValueError):
        validate_shifts(shifts)


def test_groups_expose_unique_pairs_and_keep_negative_gaps():
    cells = attach_gaps(reference_results(), reference_shifts())
    assert len(cells) == 80
    assert (cells.gap < 0).any()
    assert cells.groupby(["architecture", "source_dataset"]).size().eq(4).all()
    groups = descriptive_groups(cells)
    pooled = groups[groups.scope.eq("all_four_models")]
    assert sorted(pooled.cell_count) == [12, 20, 48]
    assert sorted(pooled.unique_ordered_pair_count) == [3, 5, 12]
    assert (pooled.cell_count == pooled.unique_ordered_pair_count * 4).all()


def test_missing_diagonal_cannot_silently_drop_external_cells():
    results = reference_results()
    results = results.drop(results.index[0])
    with pytest.raises(ValueError, match="Incomplete"):
        attach_gaps(results, reference_shifts())
