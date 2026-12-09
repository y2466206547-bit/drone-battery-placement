#!/usr/bin/env python3
"""Plot Step-30.5 five-seed development learning curves."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "results/step_30_5_training_v3.json"
OUTPUT = ROOT / "results/step_30_5_scratch_sac_learning_curves.png"


def main() -> int:
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), constrained_layout=True)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
    for color, member in zip(colors, training["members"]):
        history = member["evaluation_history"]
        steps = [row["environment_steps"] / 1000.0 for row in history]
        successes = [row["success_count"] for row in history]
        authority = [100.0 * row["learned_authority_fraction"] for row in history]
        label = str(member["seed"])
        axes[0].plot(steps, successes, marker="o", markersize=3, color=color, label=label)
        axes[1].plot(steps, authority, marker="o", markersize=3, color=color, label=label)
        qualified = member["steps_to_80_percent_development_success"]
        if qualified is not None:
            row = next(item for item in history if item["environment_steps"] == qualified)
            axes[0].scatter([qualified / 1000.0], [row["success_count"]], color=color, edgecolor="black", s=55, zorder=5)
            axes[1].scatter([qualified / 1000.0], [100.0 * row["learned_authority_fraction"]], color=color, edgecolor="black", s=55, zorder=5)
    axes[0].axhline(26, color="#B22222", linestyle="--", linewidth=1.2, label="80% success gate")
    axes[0].set_xlabel("Environment steps (thousands)")
    axes[0].set_ylabel("Safe successes / 32")
    axes[0].set_ylim(24, 33)
    axes[0].set_title("System success with safety fallback")
    axes[1].axhline(80.0, color="#B22222", linestyle="--", linewidth=1.2, label="80% authority gate")
    axes[1].set_xlabel("Environment steps (thousands)")
    axes[1].set_ylabel("Learned authority (%)")
    axes[1].set_ylim(40, 102)
    axes[1].set_title("Actual scratch-SAC control authority")
    axes[1].legend(
        title="Seed / gate",
        ncol=2,
        frameon=True,
        framealpha=0.9,
        loc="upper right",
    )
    fig.suptitle("Step 30.5: scratch safe-residual SAC (formal v3)", fontweight="bold")
    fig.savefig(OUTPUT, dpi=220)
    plt.close(fig)
    print(f"STEP_30_5_PLOT: PASS ({OUTPUT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
