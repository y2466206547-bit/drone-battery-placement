#!/usr/bin/env python3
"""Plot matched full-QDR and Step31.4-A selected checkpoint evidence."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FULL = RESULTS / "step_31_4_formal_analysis.json"
ABLATIONS = RESULTS / "step_31_4a_ablation_analysis.json"
OUTPUT = RESULTS / "step_31_4a_matched_ablation.png"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A plot already exists")
    full = json.loads(FULL.read_text())
    ablations = json.loads(ABLATIONS.read_text())
    rows = {"Full QDR-SAC": full["seed_rows"]}
    mapping = {"without_q_filter": "Without Q-filter", "without_demo_critic_replay": "Without demo critic/replay"}
    for arm in ablations["arm_results"]:
        rows[mapping[arm["candidate_id"]]] = arm["seed_rows"]
    labels = ["…00", "…01", "…02", "…03", "…04"]
    x = np.arange(5)
    width = 0.25
    colors = ["#0077b6", "#f4a261", "#9b2226"]
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 4.4), constrained_layout=True)
    for index, ((name, arm_rows), color) in enumerate(zip(rows.items(), colors)):
        offset = (index - 1) * width
        axes[0].bar(x + offset, [row["success_count"] for row in arm_rows], width, label=name, color=color)
        axes[1].bar(x + offset, [100 * row["paired_decision_reduction_fraction"] for row in arm_rows], width, color=color)
        axes[2].bar(x + offset, [row["selected_environment_steps"] / 1000 for row in arm_rows], width, color=color)
    axes[0].axhline(31, color="black", linestyle="--", linewidth=1, label="eligibility 31/32")
    axes[1].axhline(10, color="black", linestyle="--", linewidth=1, label="10% target")
    axes[0].set(title="Selected reliability", ylabel="Successes / 32", ylim=(29.5, 32.5))
    axes[1].set(title="Selected efficiency", ylabel="Teacher − policy decisions (%)")
    axes[2].set(title="Steps to selected checkpoint", ylabel="Environment steps (k)")
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.set_xlabel("Matched formal seed")
        axis.grid(axis="y", alpha=0.22)
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Step31.4-A matched causal ablations before one-shot sealed evaluation", fontsize=12)
    fig.savefig(OUTPUT, dpi=220)
    plt.close(fig)
    print(f"STEP_31_4A_ABLATION_PLOT: WRITTEN ({OUTPUT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
