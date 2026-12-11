#!/usr/bin/env python3
"""Create revision-only descriptive plots from the frozen result tables."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.summarize_results import summarize_reference


DATASETS = ("ptbxl", "cpsc2018", "georgia", "mimic_iv", "code_ii")
DISPLAY = ("PTB-XL", "CPSC2018", "Georgia", "MIMIC", "CODE")
MODELS = {"resnet1d": "ResNet1D", "inception_time": "InceptionTime", "transformer": "Transformer", "ecg_fm": "ECG-FM"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis_outputs/reviewer_revision/figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _, summary = summarize_reference(pd.read_csv(ROOT / "analysis_outputs/reviewer_posthoc_mapping/posthoc_mapping_matrix_long.csv"))
    summary = summary.set_index("architecture")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [3, 1.6]}, sharex=True)
    for ax, architectures, title in zip(axes, [("resnet1d", "inception_time", "transformer"), ("ecg_fm",)], ["From-scratch models", "Pretraining-exposure case study"]):
        for y, architecture in enumerate(architectures):
            row = summary.loc[architecture]
            diagonal, external = row.diagonal_macro_auroc, row.cross_dataset_macro_auroc
            ax.plot([external, diagonal], [y, y], color="0.65", lw=2, zorder=1)
            ax.scatter(diagonal, y, color="#a0a0a0", label="Source diagonal" if y == 0 else None, zorder=2)
            ax.scatter(external, y, color="#1763a6", label="External" if y == 0 else None, zorder=3)
            ax.annotate(f"{external:.4f}", (external, y), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9)
        ax.set_yticks(range(len(architectures)), [MODELS[x] for x in architectures])
        ax.set_ylim(len(architectures) - .5, -.65)
        ax.set_xlim(.86, 1.0)
        ax.set_xlabel("Mean macro-AUROC")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Descriptive results from the saved runs", fontsize=13)
    fig.text(.5, .015, "No uncertainty across training seeds is available; the small ResNet–InceptionTime difference is unresolved.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .94))
    for suffix in ("pdf", "png"):
        fig.savefig(args.output_dir / f"model_summary.{suffix}", dpi=180)
    plt.close(fig)

    cells = pd.read_csv(ROOT / "analysis_outputs/pi_revision/normal_abnormal_cell_gap_changes.csv")
    matrices = []
    for frame in (cells.loc[cells.architecture.ne("ecg_fm")], cells):
        matrix = frame.groupby(["source_dataset", "target_dataset"])["absolute_gap_reduction"].mean().unstack().reindex(index=DATASETS, columns=DATASETS) * 100
        if matrix.notna().sum().sum() != 20:
            raise ValueError("Expected all 20 external directions")
        matrices.append(matrix)
    bound = max(float(np.nanmax(np.abs(x.to_numpy()))) for x in matrices)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    for ax, matrix, title in zip(axes, matrices, ["Three from-scratch models", "All four models (historical pooled result)"]):
        cmap = plt.get_cmap("RdBu").copy()
        cmap.set_bad("#eeeeee")
        im = ax.imshow(matrix.to_numpy(), cmap=cmap, vmin=-bound, vmax=bound)
        for i in range(5):
            for j in range(5):
                value = matrix.iloc[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=9, color="white" if abs(value) > bound * .60 else "black")
        ax.set_xticks(range(5), DISPLAY, rotation=35, ha="right")
        ax.set_yticks(range(5), DISPLAY)
        ax.set_xlabel("Evaluation target")
        ax.set_ylabel("Training source")
        ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=axes, shrink=.7, label="Matched five-label gap − binary gap (percentage points)")
    fig.suptitle("Endpoint changes differ by transfer direction\nPositive values indicate a smaller gap; they need not indicate better external AUROC.", fontsize=12)
    for suffix in ("pdf", "png"):
        fig.savefig(args.output_dir / f"endpoint_directions.{suffix}", dpi=180)
    plt.close(fig)
    print(f"Wrote two descriptive revision figures (PDF and PNG) to {args.output_dir}")


if __name__ == "__main__":
    main()
