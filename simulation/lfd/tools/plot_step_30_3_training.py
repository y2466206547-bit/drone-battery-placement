#!/usr/bin/env python3
"""Plot paper-ready Step-30.3 training and pre-registered gate diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "results/step_30_3_lfd_ensemble/training_history.json"
PROTOCOL = ROOT / "results/step_30_3_training_protocol.json"
EVALUATION = ROOT / "results/step_30_3_evaluation.json"
OUTPUT = ROOT / "results/step_30_3_lfd_training_diagnostics.png"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.3 diagnostic figure")
    histories = json.loads(HISTORY.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    evaluation = json.loads(EVALUATION.read_text(encoding="utf-8"))
    gates = protocol["offline_acceptance_gates"]
    metrics = evaluation["metrics"]

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    colors = plt.cm.tab10(np.arange(5))
    for member_index in range(5):
        rows = histories[f"member_{member_index}"]
        epochs = [row["epoch"] for row in rows]
        scores = [row["selection_score"] for row in rows]
        axes[0].plot(
            epochs, scores, color=colors[member_index], linewidth=1.2,
            label=f"member {member_index}",
        )
        best = int(np.argmin(scores))
        axes[0].scatter(
            [epochs[best]], [scores[best]], color=colors[member_index], s=18, zorder=3
        )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation selection score")
    axes[0].set_title("Five condition-bootstrap LfD members")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(frameon=False, ncol=2, fontsize=8)

    labels = ["overall\nMAE", "rare\nMAE", "P95 abs.\nerror", "P95 ensemble\nstd."]
    values = np.asarray([
        metrics["normalized_mae"],
        metrics["rare_normalized_mae"],
        metrics["normalized_p95_absolute_error"],
        metrics["p95_normalized_ensemble_std"],
    ])
    thresholds = np.asarray([
        gates["ensemble_validation_normalized_mae_max"],
        gates["validation_rare_normalized_mae_max"],
        gates["ensemble_validation_normalized_p95_absolute_error_max"],
        gates["ensemble_validation_p95_normalized_std_max"],
    ])
    ratios = values / thresholds
    bars = axes[1].bar(labels, ratios, color="#2b7bba", width=0.65)
    axes[1].axhline(1.0, color="#b22222", linestyle="--", linewidth=1.2, label="frozen gate")
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Observed / acceptance limit")
    axes[1].set_title("Unopened-sealed-set offline acceptance")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(frameon=False, loc="upper right")
    for bar, value in zip(bars, values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.025,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    figure.suptitle(
        "Step 30.3 generalized LfD: train/validation only; sealed test unopened",
        fontsize=11,
    )
    figure.savefig(OUTPUT, dpi=220)
    plt.close(figure)
    print(f"STEP_30_3_PLOT: PASS ({OUTPUT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
