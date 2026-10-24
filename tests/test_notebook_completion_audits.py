"""Exercise notebook completion reporting without Colab, data, or model downloads."""

import json
from pathlib import Path

import pandas as pd
import pytest


NOTEBOOK_ROOT = Path(__file__).resolve().parents[1] / "notebooks"
RUN_NOTEBOOKS = {
    "run_benchmark.ipynb": (["inception_time", "resnet1d"], "ALL_REQUIRED_ARTIFACTS_COMPLETE"),
    "run_inception_time.ipynb": (["inception_time"], "INCEPTION_TIME_PIPELINE_COMPLETE"),
    "run_resnet1d.ipynb": (["resnet1d"], "RESNET1D_PIPELINE_COMPLETE"),
    "run_transformer.ipynb": (["transformer"], "TRANSFORMER_PIPELINE_COMPLETE"),
    "run_ecg_fm.ipynb": (["ecg_fm"], "ECG_FM_PIPELINE_COMPLETE"),
}


def _final_cell(name: str) -> str:
    notebook = json.loads((NOTEBOOK_ROOT / name).read_text())
    return "".join(notebook["cells"][-1]["source"])


def _run_audit(name, tmp_path, *, mode="full", binary_complete=True):
    architectures, _ = RUN_NOTEBOOKS[name]
    datasets = ["ptbxl", "cpsc2018", "georgia", "mimic_iv", "code_ii"]

    def read_json(path):
        if path.name == "binary_matrix_summary.json":
            return {
                "completed_cells": len(architectures) * len(datasets) ** 2
                if binary_complete else 0,
                "blocked_cells": 0 if binary_complete else 1,
            }
        return {"status": "COMPLETE"}

    context = {
        "MODE": mode,
        "ARCHITECTURES": architectures,
        "BINARY_ARCHITECTURES": architectures,
        "DATASETS": datasets,
        "RUN_DATASETS": datasets,
        "FIVE_CLASS_RUNS": tmp_path / "runs",
        "FIVE_CLASS_MATRICES": tmp_path / "matrices",
        "WEEK3_ANALYSIS": tmp_path / "analysis",
        "BINARY_MATRICES": tmp_path / "binary",
        "MASTER_RUN_ROOT": tmp_path,
        "training_complete": lambda _: True,
        "matrix_complete": lambda *_: True,
        "read_json": read_json,
        "display": lambda _: None,
        "pd": pd,
    }
    exec(compile(_final_cell(name), str(NOTEBOOK_ROOT / name), "exec"), context)
    return context["audit_frame"]


@pytest.mark.parametrize("name", RUN_NOTEBOOKS)
def test_run_audit_requires_binary_results(name, tmp_path, capsys):
    audit = _run_audit(name, tmp_path, binary_complete=False)
    binary = audit.loc[audit["stage"].eq("week3_binary_ablation")].iloc[0]
    assert not binary["complete"]
    assert binary["architecture"] == "+".join(RUN_NOTEBOOKS[name][0])
    output = capsys.readouterr().out
    assert "NOT COMPLETE" in output
    assert RUN_NOTEBOOKS[name][1] not in output


@pytest.mark.parametrize("name", RUN_NOTEBOOKS)
def test_run_smoke_audit_does_not_claim_full_completion(name, tmp_path, capsys):
    _run_audit(name, tmp_path, mode="smoke")
    output = capsys.readouterr().out
    assert "SMOKE_AUDIT_COMPLETE" in output
    assert RUN_NOTEBOOKS[name][1] not in output


@pytest.mark.parametrize("name", RUN_NOTEBOOKS)
def test_full_run_audit_reports_completion_when_all_artifacts_pass(name, tmp_path, capsys):
    audit = _run_audit(name, tmp_path)
    assert audit["complete"].all()
    assert RUN_NOTEBOOKS[name][1] in capsys.readouterr().out


@pytest.mark.parametrize(
    ("mode", "ready_count", "expected"),
    [
        ("smoke", 5, "SMOKE_AUDIT_COMPLETE"),
        ("full", 2, "CURRENT_PARTIAL_RUN_COMPLETE"),
        ("full", 5, "OVERLAP_AND_ECGFOUNDER_COMPLETE"),
    ],
)
def test_overlap_and_founder_completion_distinguishes_smoke_and_partial_runs(
    tmp_path, capsys, mode, ready_count, expected
):
    datasets = ["ptbxl", "cpsc2018", "georgia", "mimic_iv", "code_ii"]
    duplicate_root = tmp_path / "duplicates"
    duplicate_root.mkdir()
    pd.DataFrame({"source": range(ready_count * (ready_count - 1))}).to_csv(
        duplicate_root / "source_target_removal_summary.csv", index=False
    )
    matrix_path = tmp_path / "matrix.csv"
    pd.DataFrame({"status": ["COMPLETE"] * ready_count ** 2}).to_csv(
        matrix_path, index=False
    )
    context = {
        "MODE": mode,
        "DATASETS": datasets,
        "READY_DATASETS": datasets[:ready_count],
        "DUPLICATE_ROOT": duplicate_root,
        "ECGFOUNDER_RUNS": tmp_path / "runs",
        "ECGFOUNDER_MATRIX": tmp_path / "matrix",
        "FINAL_ROOT": tmp_path,
        "matrix_path": matrix_path,
        "completed_training": lambda _: True,
        "display": lambda _: None,
        "pd": pd,
    }
    exec(_final_cell("overlap_audit_and_ecg_founder.ipynb"), context)
    output = capsys.readouterr().out
    assert expected in output
    if expected != "OVERLAP_AND_ECGFOUNDER_COMPLETE":
        assert "OVERLAP_AND_ECGFOUNDER_COMPLETE" not in output
