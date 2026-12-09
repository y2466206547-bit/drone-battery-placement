#!/usr/bin/env python3
"""Plot the pre/post tuning Step-30.5 scratch SAC comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "results/step_30_5_training_v3.json"
V4 = ROOT / "results/step_30_5_training_v4.json"
OUTPUT = ROOT / "results/step_30_5_v3_v4_comparison.png"


def matrix(payload: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    histories = [member["evaluation_history"] for member in payload["members"]]
    steps = np.asarray([row["environment_steps"] for row in histories[0]]) / 1000.0
    values = np.asarray([[row[key] for row in history] for history in histories], dtype=float)
    return steps, values


def main() -> int:
    v3 = json.loads(V3.read_text(encoding="utf-8"))
    v4 = json.loads(V4.read_text(encoding="utf-8"))
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
    colors = {"Pre-tuning v3": "#7f8c8d", "Tuned v4": "#1764ab"}
    for label, payload in (("Pre-tuning v3", v3), ("Tuned v4", v4)):
        steps, success = matrix(payload, "success_rate")
        _, authority = matrix(payload, "learned_authority_fraction")
        for ax, values in ((axes[0], success), (axes[1], authority)):
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            ax.plot(steps, mean, marker="o", linewidth=2.1, markersize=4, label=label, color=colors[label])
            ax.fill_between(steps, np.maximum(0, mean - std), np.minimum(1, mean + std), color=colors[label], alpha=0.16)
    axes[0].axhline(0.8, color="#b03a2e", linestyle="--", linewidth=1.2, label="80% success gate")
    axes[1].axhline(0.8, color="#b03a2e", linestyle="--", linewidth=1.2, label="80% authority gate")
    axes[0].set(title="(a) Development success", xlabel="Environment steps (k)", ylabel="Success rate", ylim=(0, 1.04))
    axes[1].set(title="(b) Learned control authority", xlabel="Environment steps (k)", ylabel="Authority fraction", ylim=(0.4, 1.02))
    axes[0].legend(loc="lower right", fontsize=8, frameon=True)
    axes[1].legend(loc="lower right", fontsize=8, frameon=True)

    seeds = [str(member["seed"])[-3:] for member in v4["members"]]
    v3_steps = [member["steps_to_80_percent_development_success"] for member in v3["members"]]
    v4_steps = [member["steps_to_80_percent_development_success"] for member in v4["members"]]
    x = np.arange(len(seeds))
    width = 0.36
    v3_display = [value / 1000.0 if value is not None else 80.0 for value in v3_steps]
    axes[2].bar(x - width / 2, v3_display, width, color=colors["Pre-tuning v3"], label="Pre-tuning v3")
    axes[2].bar(x + width / 2, np.asarray(v4_steps) / 1000.0, width, color=colors["Tuned v4"], label="Tuned v4")
    for index, value in enumerate(v3_steps):
        if value is None:
            axes[2].text(index - width / 2, 81.5, ">80", ha="center", va="bottom", fontsize=8, color="#922b21")
    axes[2].set(title="(c) Steps to joint qualification", xlabel="Seed suffix", ylabel="Environment steps (k)", xticks=x, xticklabels=seeds, ylim=(0, 91))
    axes[2].legend(loc="upper left", fontsize=8, frameon=True)
    fig.suptitle("Scratch safe-residual SAC: bounded tuning improves stability and sample efficiency", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    print(f"STEP_30_5_V3_V4_PLOT: PASS ({OUTPUT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
