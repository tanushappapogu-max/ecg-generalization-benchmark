#!/usr/bin/env python3
"""Draw the manuscript workflow as a portable vector PDF.

The diagram describes the benchmark; it does not calculate experimental results.
See src/data/signal_contract.py, src/models/ecg_fm.py, and the manuscript caption
for the signal contract and model policy. No patient counts or causal estimates
are inferred by this drawing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "ai4biosig2026/figures/methodsfig.pdf"


def create_methods_figure(output: Path) -> None:
    navy, slate, purple, rose = "#053351", "#4D6076", "#664E82", "#BB7E8C"
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 13.2), ylim=(0, 6.4))
    ax.axis("off")

    def card(x: float, y: float, letter: str, title: str, lines: list[str], color: str) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y), 4.08, 2.42, boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor="#F8F8FA", edgecolor="#CBD0D9", linewidth=0.9,
        ))
        ax.text(x + 0.17, y + 2.1, letter, fontsize=13, fontweight="bold", color=color)
        ax.text(x + 0.49, y + 2.1, title, fontsize=12.7, fontweight="bold", color=navy)
        ax.plot([x + 0.17, x + 3.91], [y + 1.94, y + 1.94], color=color, linewidth=1.8)
        for i, line in enumerate(lines):
            ax.text(x + 0.18, y + 1.65 - i * 0.30, line, fontsize=11, color=slate, va="center")

    xs = [0.12, 4.56, 9.0]
    top, bottom = 3.45, 0.36
    card(xs[0], top, "A", "Five ECG datasets", [
        "PTB-XL · CPSC2018 · Georgia",
        "MIMIC-IV-ECG · CODE-15%",
        "Distinct populations, acquisition",
        "conditions, and native label schemas",
    ], navy)
    card(xs[1], top, "B", "Harmonize inputs", [
        "12 leads · 500 Hz · 10-second storage",
        "Canonical lead order and scaling",
        "Patient grouping where IDs permit",
        "Normal · AF/AFL · 1° AVB · LBBB · RBBB",
        "Explicit source-to-endpoint mappings",
    ], purple)
    card(xs[2], top, "C", "Train source models", [
        "From scratch: InceptionTime,",
        "ResNet1D, and Transformer",
        "ECG-FM: pretrained; separate analysis",
        "Five source checkpoints per family",
        "Selected by validation AUROC",
    ], navy)
    card(xs[0], bottom, "D", "Evaluate every direction", [
        "5 training sources × 5 test targets",
        "25 cells per model family; 100 total",
        "Diagonal: same-source evaluation",
        "Off-diagonal: external transfer",
        "ECG-FM has pretraining overlap",
    ], purple)
    card(xs[1], bottom, "E", "Describe shift and test labels", [
        "Population · acquisition · label schema",
        "Descriptive indicators; no causal split",
        "Matched-record normal vs. abnormal",
        "Alternative endpoint definitions",
        "Rescore saved predictions",
    ], rose)
    card(xs[2], bottom, "F", "Report performance", [
        "Macro- and per-class AUROC",
        "Directional generalization gaps",
        "Prediction-level bootstrap intervals",
        "Composite-score sensitivity",
        "Prevalence and calibration checks",
    ], purple)

    for y in [top + 1.2, bottom + 1.2]:
        for left, right in zip(xs, xs[1:]):
            ax.add_patch(FancyArrowPatch((left + 4.12, y), (right - 0.04, y),
                                        arrowstyle="-|>", mutation_scale=14,
                                        linewidth=1.4, color=slate))
    # Continue the reading order from C to D without crossing a card.
    ax.plot([11.04, 11.04, 2.16], [top - 0.04, 3.12, 3.12], color=slate, linewidth=1.4)
    ax.add_patch(FancyArrowPatch((2.16, 3.12), (2.16, bottom + 2.48),
                                arrowstyle="-|>", mutation_scale=14,
                                linewidth=1.4, color=slate))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    create_methods_figure(args.output)
    print(f"Wrote methods figure to {args.output}")


if __name__ == "__main__":
    main()
