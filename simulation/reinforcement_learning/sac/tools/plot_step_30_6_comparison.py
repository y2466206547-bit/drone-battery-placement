#!/usr/bin/env python3
"""Plot scratch, naive LfD initialization and final LfD-rehearsal SAC."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_6_three_arm_comparison.png"


def load(name): return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main() -> int:
    arms = [
        ("Scratch SAC", load("results/step_30_5_training_v4.json"), "#7f8c8d"),
        ("Naive LfD-init", load("results/step_30_6_training.json"), "#d68910"),
        ("LfD-rehearsal SAC", load("results/step_30_6_rehearsal_training.json"), "#1764ab"),
    ]
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
    for label, payload, color in arms:
        histories = [m["evaluation_history"] for m in payload["members"]]
        steps = np.asarray([r["environment_steps"] for r in histories[0]]) / 1000
        success = np.asarray([[r["success_rate"] for r in h] for h in histories])
        mean = success.mean(axis=0); std = success.std(axis=0)
        axes[0].plot(steps, mean, marker="o", linewidth=2, markersize=3.5, label=label, color=color)
        axes[0].fill_between(steps, np.maximum(0, mean-std), np.minimum(1, mean+std), color=color, alpha=.12)
    axes[0].axhline(.8, color="#b03a2e", linestyle="--", linewidth=1.1)
    axes[0].set(title="(a) Learning and retention", xlabel="Environment steps (k)", ylabel="Development success rate", ylim=(0,1.04))
    axes[0].legend(loc="lower right", fontsize=8)
    seeds = np.arange(5); width=.25
    for offset, (label, payload, color) in zip((-width,0,width), arms):
        medians = [m["selected_development"]["summary"]["median_success_decisions"] for m in payload["members"]]
        axes[1].bar(seeds+offset, medians, width, label=label, color=color)
    axes[1].set(title="(b) Selected-policy insertion time", xlabel="Seed index", ylabel="Median decisions", xticks=seeds)
    labels = ["Scratch\nSAC", "LfD init", "LfD+RL\nfinal"]
    successes = [sum(m["selected_development"]["summary"]["success_count"] for m in p[1]["members"]) for p in arms]
    authority = [np.mean([m["selected_development"]["summary"]["learned_authority_fraction"] for m in p[1]["members"]])*100 for p in arms]
    x=np.arange(3)
    bars=axes[2].bar(x, successes, color=[p[2] for p in arms], width=.62)
    axes[2].set(title="(c) Aggregate reliability", ylabel="Successes out of 160", xticks=x, xticklabels=labels, ylim=(150,161))
    for bar, value, auth in zip(bars, successes, authority):
        axes[2].text(bar.get_x()+bar.get_width()/2, value+.15, f"{value}/160\n{auth:.1f}% auth.", ha="center", va="bottom", fontsize=8)
    fig.suptitle("LfD initialization gives immediate competence; rehearsal SAC preserves success and improves efficiency", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    print("STEP_30_6_COMPARISON_PLOT: PASS")
    return 0


if __name__ == "__main__": raise SystemExit(main())
