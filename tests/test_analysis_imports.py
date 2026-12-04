"""Keep analysis of saved results usable without model dependencies."""

import subprocess
import sys


def test_offline_analysis_does_not_import_torch():
    # Use a fresh interpreter: other tests legitimately import PyTorch.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import sys

for module in (
    "common",
    "week3_analysis",
    "posthoc_binary_from_predictions",
    "posthoc_mapping_sensitivity",
    "prevalence_calibration_audit",
):
    importlib.import_module("src.evaluation." + module)

assert "torch" not in sys.modules, "Offline analysis must not import PyTorch"
""",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
