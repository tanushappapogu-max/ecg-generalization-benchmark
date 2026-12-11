import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("revision_preflight", Path(__file__).parents[1] / "scripts/revision_preflight.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_wfdb_header_is_not_enough(tmp_path):
    (tmp_path / "record.hea").write_text("record 1 500 5000\nrecord.dat 16 1000/mV 16 0 0 0 0 I\n")
    assert module.signal_availability(tmp_path, "record", "wfdb") == "missing_wfdb_signal_file"
    (tmp_path / "record.dat").write_bytes(b"not decoded")
    assert module.signal_availability(tmp_path, "record", "wfdb") == "wfdb_paths_present_quality_unverified"


def test_hdf5_presence_does_not_certify_membership(tmp_path):
    (tmp_path / "part.hdf5").write_bytes(b"not decoded")
    assert module.signal_availability(tmp_path, "part.hdf5::42", "hdf5") == "hdf5_container_present_membership_unverified"


def test_smoke_checkpoint_never_classified_as_publication(tmp_path):
    run = tmp_path / "georgia_smoke"
    run.mkdir()
    (run / "run_config.json").write_text(json.dumps({"dataset": "georgia", "seed": 42}))
    (run / "best_checkpoint.pt").write_bytes(b"not loaded")
    assert module.inventory_runs(tmp_path)[0]["classification"] == "smoke_not_benchmark"


def test_schedule_has_45_unique_source_fits_without_execution():
    plan = json.loads((Path(__file__).parents[1] / "configs/revision/seed_sweep.json").read_text())
    runs = module.planned_runs(plan)
    assert len(runs) == 45
    assert len({row["output_directory"] for row in runs}) == 45
    assert sum(len(row["evaluation_targets"]) for row in runs) == 225
    assert {row["status"] for row in runs} == {"PLANNED_NOT_RUN"}
    plan["training_seeds"].append(42)
    with pytest.raises(ValueError, match="duplicates"):
        module.planned_runs(plan)


def test_manifest_reports_path_failures_without_signal_loading(tmp_path):
    manifest = tmp_path / "cohort.csv"
    manifest.write_text("signal_path,split,storage\nmissing.npy,train,npy\n")
    report = module.audit_manifest(manifest, tmp_path)
    assert report["missing_or_invalid_path_records"] == 1
    assert report["status"] == "paths_incomplete"
    assert report["sha256"] == module.sha256(manifest)


def test_proposed_configs_preserve_recovered_settings_and_provenance():
    root = Path(__file__).parents[1]
    for architecture in ("resnet1d", "inception_time", "transformer"):
        candidate = json.loads((root / "configs/revision" / f"{architecture}.json").read_text())
        assert candidate["status"] == "PROPOSED_FROM_RECOVERED_RUNS_NOT_LAUNCH_READY"
        assert len(candidate["source_configs"]) == 5
        for source in candidate["source_configs"]:
            path = root / source["path"]
            assert module.sha256(path) == source["sha256"]
            original = json.loads(path.read_text())
            recorded = {**original, **original["model_config"]}
            for key, value in candidate["training_arguments"].items():
                assert recorded[key] == value
