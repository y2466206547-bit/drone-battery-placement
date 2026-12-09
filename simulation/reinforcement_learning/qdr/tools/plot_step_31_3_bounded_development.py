#!/usr/bin/env python3
"""Create the frozen Step31.3 development dynamics figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRAINING = RESULTS / "step_31_3_bounded_training.json"
ANALYSIS = RESULTS / "step_31_3_bounded_analysis.json"
OUTPUT = RESULTS / "step_31_3_bounded_dynamics.png"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 plot already exists")
    training = json.loads(TRAINING.read_text())
    analysis = json.loads(ANALYSIS.read_text())
    colors = {"demo_fraction_025": "#4477AA", "demo_fraction_050": "#CC6677"}
    labels = {"demo_fraction_025": "demo replay 25%", "demo_fraction_050": "demo replay 50%"}
    styles = {31_100_000: "-", 31_100_001: "--"}
    figure, axes = plt.subplots(3, 1, figsize=(9.2, 10.0), sharex=True)
    for row in training["runs"]:
        candidate_id = row["candidate_id"]
        seed = int(row["seed"])
        history = row["evaluation_history"]
        steps = [item["environment_steps"] for item in history]
        success = [item["success_count"] for item in history]
        reductions = [100.0 * item["paired_decision_reduction_fraction"] for item in history]
        authority = [100.0 * item["learned_authority_fraction"] for item in history]
        line_label = f"{labels[candidate_id]}, seed {seed}"
        common = dict(
            color=colors[candidate_id],
            linestyle=styles[seed],
            marker="o",
            linewidth=1.8,
            markersize=4,
            label=line_label,
        )
        axes[0].plot(steps, success, **common)
        axes[1].plot(steps, reductions, **common)
        axes[2].plot(steps, authority, **common)
        selected_step = int(row["selected_environment_steps"])
        selected_index = steps.index(selected_step)
        for axis, values in zip(axes, [success, reductions, authority]):
            axis.scatter(
                [selected_step],
                [values[selected_index]],
                s=75,
                facecolors="none",
                edgecolors=colors[candidate_id],
                linewidths=2.0,
                zorder=5,
            )
    axes[0].axhline(31, color="#555555", linestyle=":", linewidth=1.3, label="31/32 reliability gate")
    axes[1].axhline(5.0, color="#555555", linestyle=":", linewidth=1.3, label="5% directional gate")
    axes[1].axhline(10.0, color="#999999", linestyle="-.", linewidth=1.1, label="10% formal target")
    axes[2].axhline(95.0, color="#555555", linestyle=":", linewidth=1.3, label="95% authority gate")
    axes[0].set_ylabel("Development successes / 32")
    axes[1].set_ylabel("Paired decision reduction (%)")
    axes[2].set_ylabel("Learned authority (%)")
    axes[2].set_xlabel("Online environment steps")
    axes[0].set_ylim(24.5, 32.5)
    axes[1].set_ylim(0.0, 17.0)
    axes[2].set_ylim(92.0, 100.2)
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best", fontsize=8)
    figure.suptitle(
        "Step31.3 bounded QDR-SAC development\n"
        f"Selected: {analysis['selected_candidate_id']} (open circles are selected checkpoints)",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)
    print(f"STEP_31_3_PLOT: {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
