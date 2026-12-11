#!/usr/bin/env python3
"""Reproduce saved-artifact reviewer reports without training or inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis_outputs/reviewer_revision")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    commands = [
        ("metrics", ["scripts/reviewer_metrics.py", "--output-dir", str(out / "metrics")]),
        ("cohort_metadata", ["-m", "src.evaluation.revision_data_audit", "--output-dir", str(out)]),
        ("shift_design", ["-m", "src.evaluation.shift_estimability", "--output-dir", str(out)]),
        ("historical_intervals", ["-m", "src.evaluation.restore_historical_uncertainty", "--archive-root", "analysis_outputs/reviewer_revision/uncertainty_sources", "--output-dir", str(out)]),
        ("figures", ["scripts/reviewer_figures.py", "--output-dir", str(out / "figures")]),
    ]
    completed = []
    for name, arguments in commands:
        result = subprocess.run([sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            print(result.stdout, file=sys.stderr)
            print(result.stderr, file=sys.stderr)
            print(f"Failed: {name}; earlier outputs may have been written", file=sys.stderr)
            return result.returncode
        completed.append(name)
        print(f"Completed {name}", flush=True)
    receipt = {
        "status": "SAVED_ARTIFACT_REPORTS_REPRODUCED",
        "training_executed": False,
        "inference_executed": False,
        "completed": completed,
        "limits": [
            "Historical intervals were restored and cross-checked, not recomputed from original predictions.",
            "No training-seed variance, waveform deduplication or new clinical label validation was performed.",
            "Run scripts/revision_preflight.py separately in the intended training environment for local readiness.",
        ],
    }
    (out / "reproduction_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("All saved-artifact reports reproduced. Training and inference executed: false.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
