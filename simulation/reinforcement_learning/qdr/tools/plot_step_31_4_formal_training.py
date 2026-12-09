#!/usr/bin/env python3
"""Create the Step31.4 five-seed training dynamics figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRAINING = RESULTS / "step_31_4_formal_training.json"
OUTPUT = RESULTS / "step_31_4_formal_dynamics.png"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 formal dynamics figure already exists")
    training = json.loads(TRAINING.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), constrained_layout=True)
    colors = plt.cm.viridis([0.05, 0.27, 0.49, 0.71, 0.93])
    for color, run in zip(colors, sorted(training["runs"], key=lambda row: row["seed"])):
        history = run["evaluation_history"]
        steps = [row["environment_steps"] / 1000 for row in history]
        success = [row["success_count"] for row in history]
        reduction = [100 * row["paired_decision_reduction_fraction"] for row in history]
        authority = [100 * row["learned_authority_fraction"] for row in history]
        label = str(run["seed"])[-2:]
        axes[0].plot(steps, success, marker="o", markersize=3, color=color, label=f"seed …{label}")
        axes[1].plot(steps, reduction, marker="o", markersize=3, color=color)
        axes[2].plot(steps, authority, marker="o", markersize=3, color=color)
        index = steps.index(run["selected_environment_steps"] / 1000)
        for axis, values in zip(axes, [success, reduction, authority]):
            axis.scatter([steps[index]], [values[index]], s=78, facecolors="none", edgecolors=color, linewidths=2.0, zorder=5)
    axes[0].axhline(31, color="#9b2226", linestyle="--", linewidth=1.2, label="eligibility 31/32")
    axes[1].axhline(10, color="#9b2226", linestyle="--", linewidth=1.2, label="readiness median 10%")
    axes[2].axhline(95, color="#9b2226", linestyle="--", linewidth=1.2, label="authority 95%")
    axes[0].set(title="Development reliability", xlabel="Environment steps (k)", ylabel="Successes / 32", ylim=(24.5, 32.5))
    axes[1].set(title="Paired decision reduction", xlabel="Environment steps (k)", ylabel="Teacher − QDR-SAC (%)")
    axes[2].set(title="Learned authority", xlabel="Environment steps (k)", ylabel="Authority (%)", ylim=(92, 100.3))
    axes[0].legend(fontsize=8, ncol=2, loc="lower right")
    axes[1].legend(fontsize=8, loc="lower right")
    axes[2].legend(fontsize=8, loc="lower right")
    for axis in axes:
        axis.grid(alpha=0.22)
    fig.suptitle("Step31.4 formal five-seed QDR-SAC training (open circles: frozen selections)", fontsize=12)
    fig.savefig(OUTPUT, dpi=220)
    plt.close(fig)
    print(f"STEP_31_4_FORMAL_PLOT: WRITTEN ({OUTPUT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
