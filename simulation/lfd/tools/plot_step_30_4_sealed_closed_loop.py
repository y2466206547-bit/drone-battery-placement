#!/usr/bin/env python3
"""Create the paper-facing Step-30.4 sealed closed-loop comparison figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/step_30_4_sealed_closed_loop.json"
OUTPUT = ROOT / "results/step_30_4_sealed_closed_loop_comparison.png"


def main() -> int:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    analytic = result["arms"]["frozen_analytic_expert"]
    lfd = result["arms"]["step_30_3_lfd_ensemble"]
    analytic_decisions = np.asarray([row["decision_count"] for row in analytic])
    lfd_decisions = np.asarray([row["decision_count"] for row in lfd])

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), constrained_layout=True)

    labels = ["Analytic expert", "LfD ensemble"]
    successes = [sum(row["success"] for row in analytic), sum(row["success"] for row in lfd)]
    axes[0].bar(labels, successes, color=["#4C78A8", "#F58518"], width=0.58)
    axes[0].axhline(36, color="#B22222", linestyle="--", linewidth=1.2, label="LfD gate: 36/40")
    for index, value in enumerate(successes):
        axes[0].text(index, value + 0.5, f"{value}/40", ha="center", fontweight="bold")
    axes[0].set_ylim(0, 43)
    axes[0].set_ylabel("Safe seated successes")
    axes[0].set_title("One-shot sealed success")
    axes[0].legend(loc="lower left", frameon=False)

    paired_delta = lfd_decisions - analytic_decisions
    colors = np.where(np.asarray([row["success"] for row in lfd]), "#F58518", "#B22222")
    axes[1].scatter(np.arange(1, 41), paired_delta, c=colors, s=27, alpha=0.9)
    axes[1].axhline(0, color="black", linewidth=1.0)
    axes[1].axhline(np.median(paired_delta), color="#4C78A8", linestyle="--", linewidth=1.2)
    axes[1].text(1.0, np.median(paired_delta) + 5, f"median = +{np.median(paired_delta):.0f}", color="#4C78A8")
    axes[1].set_xlabel("Paired sealed condition")
    axes[1].set_ylabel("LfD − analytic decisions")
    axes[1].set_title("Paired completion-time proxy")

    fig.suptitle("Step 30.4: frozen LfD closed-loop confirmation", fontweight="bold")
    fig.savefig(OUTPUT, dpi=220)
    plt.close(fig)
    print(f"STEP_30_4_PLOT: PASS ({OUTPUT.relative_to(ROOT)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
