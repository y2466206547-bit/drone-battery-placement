#!/usr/bin/env python3
"""Plot the frozen Step-30.6 shared-sealed comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/step_30_6_shared_sealed_evaluation.json"
ANALYSIS = ROOT / "results/step_30_6_shared_sealed_analysis.json"
OUTPUT = ROOT / "results/step_30_6_shared_sealed_comparison.png"


def main() -> int:
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    seeds = [str(row["seed"]) for row in raw["members"]]
    scratch_success = [row["reference_summary"]["success_count"] for row in raw["members"]]
    method_success = [row["method_summary"]["success_count"] for row in raw["members"]]
    scratch_decisions = [row["reference_summary"]["median_success_decisions"] for row in raw["members"]]
    method_decisions = [row["method_summary"]["median_success_decisions"] for row in raw["members"]]
    scratch_authority = [100 * row["reference_summary"]["learned_authority_fraction"] for row in raw["members"]]
    method_authority = [100 * row["method_summary"]["learned_authority_fraction"] for row in raw["members"]]
    x = np.arange(5); width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    colors = ("#4C78A8", "#E45756")
    axes[0].bar(x - width / 2, scratch_success, width, label="Scratch SAC", color=colors[0])
    axes[0].bar(x + width / 2, method_success, width, label="LfD + rehearsal SAC", color=colors[1])
    axes[0].set_ylim(0, 42); axes[0].axhline(40, color="0.5", lw=1, ls="--")
    axes[0].set_ylabel("Successes / 40"); axes[0].set_title("Shared-sealed reliability")
    axes[1].bar(x - width / 2, scratch_decisions, width, color=colors[0])
    axes[1].bar(x + width / 2, method_decisions, width, color=colors[1])
    axes[1].set_ylabel("Median decisions (successful)"); axes[1].set_title("Insertion decision count")
    axes[2].bar(x - width / 2, scratch_authority, width, color=colors[0])
    axes[2].bar(x + width / 2, method_authority, width, color=colors[1])
    axes[2].set_ylim(0, 105); axes[2].set_ylabel("Learned authority (%)"); axes[2].set_title("Policy authority")
    for ax in axes:
        ax.set_xticks(x, seeds, rotation=25); ax.set_xlabel("Training seed"); ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="lower left")
    success = analysis["success"]
    decision = analysis["decision_efficiency"]
    fig.suptitle(
        f"One-shot paired shared sealed: success {success['reference_successes']}/200 vs "
        f"{success['method_successes']}/200; decision-savings CI {decision['hierarchical_bootstrap_reference_minus_method_median_ci95']}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUTPUT, dpi=180)
    plt.close(fig)
    print(f"STEP_30_6_SHARED_SEALED_PLOT: PASS ({OUTPUT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
