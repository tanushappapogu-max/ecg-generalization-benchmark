#!/usr/bin/env python3
"""Inventory revision inputs and write a prospective seed schedule; never train.

Only standard-library dependencies are used. Waveform checks verify paths and
WFDB header references, not signal contents or HDF5 exam membership.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def signal_availability(signal_root: Path, signal_path: str, storage: str) -> str:
    """Classify without decoding data. A present HDF5 file needs an ID audit."""
    if "::" in signal_path:
        container, _exam_id = signal_path.split("::", 1)
        path = signal_root / container
        if not path.is_file():
            return "missing_hdf5_container"
        return "hdf5_container_present_membership_unverified"
    path = signal_root / signal_path
    if storage.lower() in {"wfdb", "wfdb_record"} or not Path(signal_path).suffix:
        header = Path(str(path) + ".hea")
        if not header.is_file():
            return "missing_wfdb_header"
        try:
            lines = [line.strip() for line in header.read_text().splitlines()
                     if line.strip() and not line.startswith("#")]
            first = lines[0].split()
            # Multi-segment headers require the WFDB reader, not this path check.
            if "/" in first[0]:
                return "wfdb_multisegment_unverified"
            signal_count = int(first[1])
            if signal_count <= 0 or len(lines) < signal_count + 1:
                return "invalid_wfdb_header"
            references = {line.split()[0] for line in lines[1:signal_count + 1]}
            if any(name == "~" for name in references):
                return "wfdb_empty_signal_unverified"
            if any(not (header.parent / name).is_file() for name in references):
                return "missing_wfdb_signal_file"
            return "wfdb_paths_present_quality_unverified"
        except (OSError, ValueError, IndexError, UnicodeDecodeError):
            return "invalid_wfdb_header"
    return "array_path_present_quality_unverified" if path.is_file() else "missing_array_file"


def audit_manifest(path: Path, signal_root: Path) -> dict:
    if not path.is_file():
        return {"manifest": str(path), "status": "missing_manifest"}
    counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    storage_counts: Counter[str] = Counter()
    # The same HDF5 container may occur tens of thousands of times.
    availability_cache: dict[tuple[str, str], str] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"signal_path", "split", "storage"}
        if not required.issubset(reader.fieldnames or []):
            return {"manifest": str(path), "status": "invalid_manifest_schema",
                    "missing_columns": sorted(required - set(reader.fieldnames or []))}
        for row in reader:
            signal = row["signal_path"]
            storage = row["storage"]
            cache_path = signal.split("::", 1)[0] if "::" in signal else signal
            key = (storage, cache_path)
            if key not in availability_cache:
                availability_cache[key] = signal_availability(signal_root, signal, storage)
            counts[availability_cache[key]] += 1
            split_counts[row["split"]] += 1
            storage_counts[storage] += 1
    missing = sum(n for status, n in counts.items() if status.startswith(("missing_", "invalid_")))
    return {"manifest": str(path), "sha256": sha256(path), "signal_root": str(signal_root),
            "record_count": sum(counts.values()), "split_counts": dict(split_counts),
            "storage_counts": dict(storage_counts), "waveform_path_status_counts": dict(counts),
            "missing_or_invalid_path_records": missing,
            "status": "paths_incomplete" if missing else "paths_present_quality_unverified",
            "scope": "Existence/header-reference checks only; no waveform decoding or HDF5 exam-ID checks."}


def inventory_runs(run_root: Path) -> list[dict]:
    records = []
    for config_path in sorted(run_root.rglob("run_config.json")) if run_root.exists() else []:
        directory = config_path.parent
        try:
            config = json.loads(config_path.read_text())
            metrics_path = directory / "test_metrics.json"
            metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
            status = str(metrics.get("status", "UNKNOWN"))
            smoke = "smoke" in directory.name.lower() or status.startswith("SMOKE") or bool(config.get("smoke_test"))
            classification = "smoke_not_benchmark" if smoke else "unverified_run_not_publication_provenance"
            records.append({"directory": str(directory), "classification": classification,
                            "config_sha256": sha256(config_path), "dataset": config.get("dataset"),
                            "architecture": config.get("architecture", "not_recorded"),
                            "seed": config.get("seed"), "recorded_status": status,
                            "best_checkpoint_present": (directory / "best_checkpoint.pt").is_file(),
                            "test_predictions_present": (directory / "test_predictions.csv").is_file()})
        except (OSError, ValueError):
            records.append({"directory": str(directory), "classification": "unreadable_run_metadata"})
    return records


def planned_runs(plan: dict) -> list[dict]:
    dimensions = (plan["architectures"], plan["datasets"], plan["training_seeds"])
    if any(len(values) != len(set(values)) for values in dimensions):
        raise ValueError("Run dimensions must not contain duplicates")
    if not all(dimensions):
        raise ValueError("Architectures, datasets and training seeds must be nonempty")
    return [{"architecture": architecture, "source_dataset": source, "seed": seed,
             "manifest": f"{plan['manifest_root']}/{source}_week2.csv",
             "signal_root": plan["signal_roots"][source],
             "hyperparameter_config": plan["hyperparameter_config_by_architecture"].get(architecture),
             "output_directory": f"{plan['output_root']}/{architecture}/seed_{seed}/{source}",
             "evaluation_targets": list(plan["datasets"]), "status": "PLANNED_NOT_RUN"}
            for architecture, source, seed in itertools.product(*dimensions)]


def build_report(root: Path, plan_path: Path, signal_overrides: dict[str, str] | None = None,
                 manifest_root: str | None = None) -> dict:
    plan = json.loads(plan_path.read_text())
    if manifest_root is not None:
        plan["manifest_root"] = manifest_root
    roots = {**plan["signal_roots"], **(signal_overrides or {})}
    plan["signal_roots"] = roots
    unknown = set(roots) - set(plan["datasets"])
    if unknown:
        raise ValueError(f"Unknown signal-root datasets: {sorted(unknown)}")
    cohorts = {name: audit_manifest(resolve(root, f"{plan['manifest_root']}/{name}_week2.csv"),
                                   resolve(root, roots[name])) for name in plan["datasets"]}
    blockers = []
    for name, cohort in cohorts.items():
        if cohort["status"] != "paths_present_quality_unverified":
            blockers.append(f"{name}: {cohort['status']}")
    configs = {}
    for name in plan["architectures"]:
        value = plan["hyperparameter_config_by_architecture"].get(name)
        path = resolve(root, value) if value else None
        if path is None or not path.is_file():
            blockers.append(f"{name}: frozen hyperparameter configuration missing")
        else:
            config_data = json.loads(path.read_text())
            configs[name] = {"path": str(path), "sha256": sha256(path),
                             "declared_status": config_data.get("status", "UNSPECIFIED")}
    for name, complete in plan["readiness_declarations"].items():
        if complete is not True:
            blockers.append(f"Unresolved declaration: {name}")
    if plan.get("status") != "READY_FOR_REVIEW":
        blockers.append(f"Plan status is {plan.get('status', 'UNSPECIFIED')}")
    packages = {}
    for name in ("torch", "numpy", "pandas", "scipy", "scikit-learn", "h5py", "wfdb"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed"
            blockers.append(f"Training environment dependency missing: {name}")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    source_files = ("src/data/signal_contract.py", "src/data/week2_manifest.py",
                    "src/training/baseline_pipeline.py", "src/training/ecg_fm_pipeline.py")
    runs = planned_runs(plan)
    return {"schema_version": 1, "training_executed": False,
            "status": "BLOCKED" if blockers else "READY_FOR_REVIEW_NOT_LAUNCHED",
            "blockers": blockers, "git_commit": commit, "plan_sha256": sha256(plan_path),
            "source_sha256": {name: sha256(root / name) for name in source_files if (root / name).is_file()},
            "environment": {"python": sys.version.split()[0], "platform": platform.platform(), "packages": packages,
                            "note": "Package presence is not GPU availability or a validated training environment."},
            "cohorts": cohorts, "hyperparameter_configs": configs,
            "local_runs": inventory_runs(root / "data/week2/runs"),
            "source_fit_count": len(runs), "evaluation_cell_count": sum(len(r['evaluation_targets']) for r in runs),
            "planned_runs": runs,
            "limits": ["No training, inference, downloads or signal-quality checks were executed.",
                       "No locally discovered run is automatically certified as the publication run.",
                       "Readiness declarations require supporting audit evidence; changing booleans is not a validation."]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--plan", type=Path, default=Path("configs/revision/seed_sweep.json"))
    parser.add_argument("--manifest-root", help="Separate adapted manifests; frozen cohort files are never changed")
    parser.add_argument("--signal-root", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--output", type=Path, default=Path("output/reviewer_revision/preflight.json"))
    parser.add_argument("--fail-on-blocked", action="store_true")
    args = parser.parse_args()
    overrides = {}
    for entry in args.signal_root:
        if "=" not in entry:
            parser.error("--signal-root must be DATASET=PATH")
        name, value = entry.split("=", 1)
        if name in overrides or not value:
            parser.error("Signal roots must be unique and nonempty")
        overrides[name] = value
    report = build_report(args.root, resolve(args.root, str(args.plan)), overrides, args.manifest_root)
    output = resolve(args.root, str(args.output))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"{report['status']}: {report['source_fit_count']} planned source fits, "
          f"{report['evaluation_cell_count']} evaluation cells; training executed: false")
    print(f"Blockers: {len(report['blockers'])}; report: {output}")
    return 2 if args.fail_on_blocked and report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
