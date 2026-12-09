#!/usr/bin/env python3
"""Create the two publication figures for Step31.7 from its read-only analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ANALYSIS = RESULTS / "step_31_7_paper_evidence_analysis.json"
TRADEOFF = RESULTS / "step_31_7_reliability_efficiency.png"
EVOLUTION = RESULTS / "step_31_7_method_evolution.png"


def main() -> int:
    if TRADEOFF.exists() or EVOLUTION.exists():
        raise FileExistsError("Step31.7 publication figure already exists")
    data = json.loads(ANALYSIS.read_text())
    rows = {row["arm_id"]: row for row in data["main_comparison_rows"]}
    plot_arms = [
        "frozen_analytic_expert",
        "generalized_lfd_ensemble",
        "scratch_safe_residual_sac",
        "step30_actor_only_rehearsal_sac",
        "matched_zero_step_lfd_teacher",
        "qdr_sac_full",
        "qdr_sac_without_q_filter",
        "qdr_sac_without_demo_critic_replay",
    ]
    colors = {
        "frozen_analytic_expert": "#444444",
        "generalized_lfd_ensemble": "#4c78a8",
        "scratch_safe_residual_sac": "#9ecae9",
        "step30_actor_only_rehearsal_sac": "#f58518",
        "matched_zero_step_lfd_teacher": "#54a24b",
        "qdr_sac_full": "#e45756",
        "qdr_sac_without_q_filter": "#b279a2",
        "qdr_sac_without_demo_critic_replay": "#ffbf79",
    }
    short = {
        "frozen_analytic_expert": "Analytic",
        "generalized_lfd_ensemble": "LfD",
        "scratch_safe_residual_sac": "Scratch RL",
        "step30_actor_only_rehearsal_sac": "Step30 actor-only",
        "matched_zero_step_lfd_teacher": "0-step teacher",
        "qdr_sac_full": "Full method",
        "qdr_sac_without_q_filter": "w/o Q-filter",
        "qdr_sac_without_demo_critic_replay": "w/o demo replay",
    }
    fig, ax = plt.subplots(figsize=(9.2, 5.8), constrained_layout=True)
    offsets = {
        "frozen_analytic_expert": (12, -25), "generalized_lfd_ensemble": (-42, -18),
        "scratch_safe_residual_sac": (7, 7), "step30_actor_only_rehearsal_sac": (-88, -20),
        "matched_zero_step_lfd_teacher": (7, 9), "qdr_sac_full": (8, 10),
        "qdr_sac_without_q_filter": (7, -18), "qdr_sac_without_demo_critic_replay": (7, 6),
    }
    for arm in plot_arms:
        row = rows[arm]
        size = 115 if arm in {"qdr_sac_full", "matched_zero_step_lfd_teacher"} else 70
        marker = "*" if arm == "qdr_sac_full" else "o"
        ax.scatter(row["median_member_success_decisions"], 100 * row["success_rate"], s=size,
                   marker=marker, color=colors[arm], edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(short[arm], (row["median_member_success_decisions"], 100 * row["success_rate"]),
                    xytext=offsets[arm], textcoords="offset points", fontsize=8.5)
    teacher = rows["matched_zero_step_lfd_teacher"]
    full = rows["qdr_sac_full"]
    ax.annotate("14.33% fewer decisions\n-1.67 pp success",
                xy=(full["median_member_success_decisions"], 100 * full["success_rate"]),
                xytext=(teacher["median_member_success_decisions"] - 10, 96.2),
                arrowprops={"arrowstyle": "->", "color": "#555555"}, fontsize=9, ha="center")
    ax.set_xlabel("Median successful decisions across policy members (lower is better)")
    ax.set_ylabel("Sealed success rate (%)")
    ax.set_title("Reliability-efficiency trade-off on the frozen one-shot sealed matrix")
    ax.grid(alpha=0.22)
    ax.set_xlim(255, 334)
    ax.set_ylim(87.0, 100.8)
    fig.savefig(TRADEOFF, dpi=220)
    plt.close(fig)

    stages = data["method_evolution"]
    fig, ax = plt.subplots(figsize=(13.5, 6.2), constrained_layout=True)
    ax.axis("off")
    x_values = list(range(len(stages)))
    ax.plot([0.05, 0.95], [0.66, 0.66], color="#7a7a7a", linewidth=2, transform=ax.transAxes)
    statuses = ["failure found", "contract + backend", "directional pass", "5-seed pass", "causal ablations", "mixed sealed"]
    colors2 = ["#e45756", "#4c78a8", "#54a24b", "#54a24b", "#f2cf5b", "#e45756"]
    findings = [
        "Actor-only RL update\ndegrades reliability",
        "Question, hypotheses,\nisolation and backend",
        "2 demo ratios x 2 seeds;\ndirectional gate passed",
        "Five formal seeds pass;\ntraining is non-monotonic",
        "Demo replay supported;\nQ-filter unsupported",
        "Efficiency gain with\nreliability cost",
    ]
    evidence = [
        "Teacher 99.38%\nActor-only 87.71%",
        "Contract 64/64\nSynthetic tests 64/64",
        "160k environment steps\n4/4 selected; unsafe 0",
        "400k environment steps\n5 models 32/32",
        "800k environment steps\n10 ablation models",
        "6656 sealed episodes\nH31-B/D/E pass; A fails",
    ]
    for index, (stage, status, color) in enumerate(zip(stages, statuses, colors2)):
        x = 0.05 + 0.90 * index / (len(stages) - 1)
        ax.scatter([x], [0.66], s=210, color=color, edgecolor="white", linewidth=1.2,
                   transform=ax.transAxes, zorder=3)
        ax.text(x, 0.84, stage["stage"], ha="center", va="bottom", fontsize=11, weight="bold", transform=ax.transAxes)
        ax.text(x, 0.74, status, ha="center", va="bottom", fontsize=9, transform=ax.transAxes)
        ax.text(x, 0.54, findings[index], ha="center", va="top", fontsize=8.5,
                transform=ax.transAxes, bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#cccccc"})
        ax.text(x, 0.21, evidence[index], ha="center", va="top", fontsize=8, color="#444444",
                transform=ax.transAxes)
    ax.set_title("Step30-31 evidence evolution: negative results retained at decision gates", fontsize=13, pad=12)
    fig.savefig(EVOLUTION, dpi=220)
    plt.close(fig)
    print("STEP_31_7_PAPER_FIGURES: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
