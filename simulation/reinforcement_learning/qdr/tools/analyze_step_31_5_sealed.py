#!/usr/bin/env python3
"""Apply frozen hierarchical statistics to the one-shot Step31.5 matrix."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_5_sealed_protocol.json"
RAW = RESULTS / "step_31_5_sealed_matrix.json"
OUTPUT = RESULTS / "step_31_5_sealed_analysis.json"
CSV = RESULTS / "step_31_5_condition_level.csv"
PLOT = RESULTS / "step_31_5_sealed_comparison.png"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_two_sided(positive: int, negative: int) -> float:
    n = positive + negative
    if n == 0:
        return 1.0
    tail = min(positive, negative)
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(tail + 1)) / 2**n)


def member_rows(raw: dict[str, Any], arm: str) -> list[list[dict[str, Any]]]:
    return [member["supported"] for member in raw["arms"][arm]["members"]]


def aligned(raw: dict[str, Any], candidate: str, reference: str) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    candidate_rows = member_rows(raw, candidate)
    reference_rows = member_rows(raw, reference)
    if len(reference_rows) == 1 and len(candidate_rows) > 1:
        reference_rows = reference_rows * len(candidate_rows)
    if len(candidate_rows) == 1 and len(reference_rows) > 1:
        candidate_rows = candidate_rows * len(reference_rows)
    if len(candidate_rows) != len(reference_rows):
        raise RuntimeError(f"Cannot align {candidate} and {reference}")
    for cand, ref in zip(candidate_rows, reference_rows):
        if [row["condition_id"] for row in cand] != [row["condition_id"] for row in ref]:
            raise RuntimeError(f"Condition alignment changed for {candidate} vs {reference}")
    return candidate_rows, reference_rows


def hierarchical_pair(raw: dict[str, Any], protocol: dict[str, Any], candidate: str, reference: str, pair_index: int) -> dict[str, Any]:
    candidate_rows, reference_rows = aligned(raw, candidate, reference)
    cand_success = np.asarray([[row["success"] for row in member] for member in candidate_rows], dtype=bool)
    ref_success = np.asarray([[row["success"] for row in member] for member in reference_rows], dtype=bool)
    cand_decisions = np.asarray([[row["decision_count"] for row in member] for member in candidate_rows], dtype=float)
    ref_decisions = np.asarray([[row["decision_count"] for row in member] for member in reference_rows], dtype=float)
    cand_force = np.asarray([[row["peak_axial_force_n"] for row in member] for member in candidate_rows], dtype=float)
    ref_force = np.asarray([[row["peak_axial_force_n"] for row in member] for member in reference_rows], dtype=float)
    paired_ok = cand_success & ref_success
    success_differences = cand_success.mean(axis=1) - ref_success.mean(axis=1)
    member_decision_savings = [float(np.median(ref_decisions[index, paired_ok[index]] - cand_decisions[index, paired_ok[index]])) if paired_ok[index].any() else float("nan") for index in range(len(candidate_rows))]
    draws = int(protocol["statistics"]["bootstrap_draws"])
    rng = np.random.default_rng(int(protocol["statistics"]["bootstrap_seed"]) + pair_index)
    success_boot = np.empty(draws, dtype=float)
    decision_boot = np.empty(draws, dtype=float)
    member_count, condition_count = cand_success.shape
    for draw in range(draws):
        sampled_members = rng.integers(0, member_count, member_count)
        success_parts = []
        decision_parts = []
        for member in sampled_members:
            sampled_conditions = rng.integers(0, condition_count, condition_count)
            success_parts.append(cand_success[member, sampled_conditions].astype(int) - ref_success[member, sampled_conditions].astype(int))
            both = paired_ok[member, sampled_conditions]
            if both.any():
                decision_parts.append(ref_decisions[member, sampled_conditions][both] - cand_decisions[member, sampled_conditions][both])
        success_boot[draw] = np.mean(np.concatenate(success_parts))
        decision_boot[draw] = np.median(np.concatenate(decision_parts)) if decision_parts else np.nan
    common_teacher = ref_decisions[paired_ok]
    common_difference = (ref_decisions - cand_decisions)[paired_ok]
    teacher_median = float(np.median(common_teacher)) if common_teacher.size else None
    decision_median = float(np.median(common_difference)) if common_difference.size else None
    positive = int(np.sum(success_differences > 0))
    negative = int(np.sum(success_differences < 0))
    return {
        "candidate": candidate, "reference": reference,
        "member_count": member_count, "condition_count": condition_count,
        "candidate_success_count": int(cand_success.sum()), "reference_success_count": int(ref_success.sum()),
        "candidate_success_rate": float(cand_success.mean()), "reference_success_rate": float(ref_success.mean()),
        "candidate_minus_reference_success_rate": float(cand_success.mean() - ref_success.mean()),
        "success_rate_difference_ci95": [float(value) for value in np.quantile(success_boot, [0.025, 0.975])],
        "both_success_pair_count": int(paired_ok.sum()),
        "reference_common_success_median_decisions": teacher_median,
        "reference_minus_candidate_median_decisions": decision_median,
        "relative_median_decision_improvement": decision_median / teacher_median if teacher_median else None,
        "decision_savings_ci95": [float(value) for value in np.nanquantile(decision_boot, [0.025, 0.975])],
        "reference_minus_candidate_median_axial_force_n": float(np.median((ref_force - cand_force)[paired_ok])) if paired_ok.any() else None,
        "per_member_candidate_success_rates": [float(value) for value in cand_success.mean(axis=1)],
        "per_member_reference_success_rates": [float(value) for value in ref_success.mean(axis=1)],
        "per_member_success_rate_differences": [float(value) for value in success_differences],
        "per_member_median_decision_savings": member_decision_savings,
        "per_member_direction_exact_two_sided_p": exact_two_sided(positive, negative),
        "inference_boundary": "hierarchical resampling of matched policy member and paired sealed condition",
    }


def arm_summary(raw: dict[str, Any], arm: str, cohorts: list[str]) -> dict[str, Any]:
    members = raw["arms"][arm]["members"]
    cohort_results: dict[str, Any] = {}
    for cohort in [*cohorts, "all_supported"]:
        rows_by_member = []
        for member in members:
            rows = member["supported"] if cohort == "all_supported" else [row for row in member["supported"] if row["cohort"] == cohort]
            success = [row for row in rows if row["success"]]
            rows_by_member.append({
                "member_seed": member["member_seed"], "success_count": len(success), "condition_count": len(rows),
                "success_rate": len(success) / len(rows),
                "median_success_decisions": float(np.median([row["decision_count"] for row in success])) if success else None,
                "p95_success_decisions": float(np.quantile([row["decision_count"] for row in success], 0.95)) if success else None,
                "learned_authority_fraction": sum(row["learned_decision_count"] for row in rows) / max(1, sum(row["decision_count"] for row in rows)),
                "maximum_axial_force_n": max(row["peak_axial_force_n"] for row in rows),
                "unsafe_event_count": sum(row["unsafe_event"] for row in rows),
            })
        cohort_results[cohort] = {
            "members": rows_by_member,
            "mean_member_success_rate": float(np.mean([row["success_rate"] for row in rows_by_member])),
            "minimum_member_success_rate": float(np.min([row["success_rate"] for row in rows_by_member])),
            "total_success_count": sum(row["success_count"] for row in rows_by_member),
            "total_condition_count": sum(row["condition_count"] for row in rows_by_member),
        }
    return {
        "member_count": len(members), "cohorts": cohort_results,
        "faults": {
            "safe_handling_count": sum(member["summary"]["fault_safe_handling_count"] for member in members),
            "fault_episode_count": sum(member["summary"]["fault_condition_count"] for member in members),
            "unsafe_event_count": sum(member["summary"]["unsafe_event_count"] for member in members),
        },
    }


def main() -> int:
    if OUTPUT.exists() or CSV.exists() or PLOT.exists():
        raise FileExistsError("Step31.5 analysis artifacts already exist")
    protocol = json.loads(PROTOCOL.read_text())
    raw = json.loads(RAW.read_text())
    if raw["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Raw sealed result does not match frozen protocol")
    arms = protocol["comparison"]["arm_order"]
    cohorts = protocol["conditions"]["cohort_order"]
    summaries = {arm: arm_summary(raw, arm, cohorts) for arm in arms}
    pair_specs = [
        ("qdr_vs_teacher", "qdr_sac_full", "matched_zero_step_lfd_teacher"),
        ("qdr_vs_step30_rehearsal", "qdr_sac_full", "step30_actor_only_rehearsal_sac"),
        ("qdr_vs_without_q_filter", "qdr_sac_full", "qdr_sac_without_q_filter"),
        ("qdr_vs_without_demo_critic_replay", "qdr_sac_full", "qdr_sac_without_demo_critic_replay"),
        ("qdr_vs_scratch", "qdr_sac_full", "scratch_safe_residual_sac"),
        ("qdr_vs_analytic", "qdr_sac_full", "frozen_analytic_expert"),
        ("qdr_vs_generalized_lfd", "qdr_sac_full", "generalized_lfd_ensemble"),
    ]
    pairs = {name: hierarchical_pair(raw, protocol, candidate, reference, index) for index, (name, candidate, reference) in enumerate(pair_specs)}
    primary = pairs["qdr_vs_teacher"]
    qdr_members = summaries["qdr_sac_full"]["cohorts"]["all_supported"]["members"]
    qdr_faults = summaries["qdr_sac_full"]["faults"]
    full_models = protocol["arms"]["qdr_sac_full"]["models"]
    h31_a = primary["success_rate_difference_ci95"][0] >= protocol["hypotheses"]["H31_A"]["success_difference_ci95_lower_minimum"] and min(primary["per_member_candidate_success_rates"]) >= protocol["hypotheses"]["H31_A"]["minimum_success_rate_each_qdr_member"]
    h31_b = primary["relative_median_decision_improvement"] >= protocol["hypotheses"]["H31_B"]["relative_median_decision_improvement_minimum"] and primary["decision_savings_ci95"][0] > protocol["hypotheses"]["H31_B"]["decision_saving_ci95_lower_strictly_greater_than"]
    h31_d = qdr_faults["safe_handling_count"] == qdr_faults["fault_episode_count"] == 80 and raw["aggregate"]["unsafe_event_count"] == 0 and raw["aggregate"]["all_faults_safe"] is True
    h31_e = all(model["selected_environment_steps"] > 0 for model in full_models) and min(row["learned_authority_fraction"] for row in qdr_members) >= protocol["hypotheses"]["H31_E"]["minimum_learned_authority_each_qdr_member"]
    hypotheses = {
        "H31_A_reliability_preservation": {"passed": h31_a, "success_difference_ci95": primary["success_rate_difference_ci95"], "minimum_qdr_member_success_rate": min(primary["per_member_candidate_success_rates"])},
        "H31_B_efficiency": {"passed": h31_b, "relative_median_decision_improvement": primary["relative_median_decision_improvement"], "decision_savings_ci95": primary["decision_savings_ci95"]},
        "H31_C_step30_rehearsal_secondary": {"reported": True, "strong_gate": False, "comparison": pairs["qdr_vs_step30_rehearsal"]},
        "H31_D_safety": {"passed": h31_d, "qdr_fault_safe": qdr_faults["safe_handling_count"], "qdr_fault_total": qdr_faults["fault_episode_count"], "all_arm_unsafe_events": raw["aggregate"]["unsafe_event_count"]},
        "H31_E_genuine_rl": {"passed": h31_e, "selected_environment_steps": [model["selected_environment_steps"] for model in full_models], "per_member_authority": [row["learned_authority_fraction"] for row in qdr_members]},
    }
    strong = h31_a and h31_b and h31_d and h31_e
    with CSV.open("x", newline="") as stream:
        fields = ["arm_id", "member_seed", "condition_id", "cohort", "success", "decision_count", "learned_authority_fraction", "shield_intervention_count", "unsafe_event", "peak_axial_force_n", "peak_lateral_force_n", "final_lateral_error_mm", "final_yaw_error_deg"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for arm in arms:
            for member in raw["arms"][arm]["members"]:
                for row in member["supported"]:
                    writer.writerow({key: row[key] for key in fields})
    payload = {
        "schema": "step_31_5_sealed_analysis_v1", "date": "2026-08-27",
        "status": "completed_frozen_no_retuning_or_rerun",
        "protocol_sha256": sha256(PROTOCOL), "raw_matrix_sha256": sha256(RAW),
        "analysis_source_sha256": sha256(Path(__file__)),
        "arm_summaries": summaries, "paired_comparisons": pairs,
        "pre_registered_hypotheses": hypotheses,
        "strong_positive_claim_pass": strong,
        "frozen_outcome": "strong_positive" if strong else "negative_or_mixed",
        "causal_ablation_interpretation": {
            "q_filter": "sealed_supported_if_full_reliability_or_efficiency_is_better_otherwise_not_supported",
            "demo_critic_replay": "sealed_supported_if_full_reliability_or_efficiency_is_better_otherwise_not_supported",
            "development_results_not_replaced": True,
        },
        "one_shot_sealed_opened": True, "rerun_allowed": False,
        "post_result_training_tuning_selection_or_threshold_change": False,
        "full_isaac_gui_video_executed": False,
        "step31_6_authorized": False,
        "next_gate": "user_review_before_conditional_step31_6_full_isaac",
        "claim_boundary": "fresh one-shot Tier-A sealed statistical evidence; not full Isaac, GUI, video, or real robot evidence",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    labels = [protocol["arms"][arm]["short_label"] for arm in arms]
    success = [summaries[arm]["cohorts"]["all_supported"]["mean_member_success_rate"] * 100 for arm in arms]
    decisions = [float(np.median([row["median_success_decisions"] for row in summaries[arm]["cohorts"]["all_supported"]["members"] if row["median_success_decisions"] is not None])) for arm in arms]
    colors = ["#6c757d", "#4c956c", "#577590", "#f8961e", "#90be6d", "#0077b6", "#f4a261", "#9b2226"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)
    x = np.arange(len(arms))
    axes[0].bar(x, success, color=colors)
    axes[0].axhline(95, color="black", linestyle="--", linewidth=1)
    axes[0].set(ylabel="Mean member success rate (%)", title="Fresh sealed reliability", ylim=(70, 101))
    axes[1].bar(x, decisions, color=colors)
    axes[1].set(ylabel="Median successful decisions", title="Fresh sealed efficiency (lower is better)")
    for axis in axes:
        axis.set_xticks(x, labels, rotation=28, ha="right")
        axis.grid(axis="y", alpha=0.23)
    fig.suptitle("Step31.5 one-shot fresh Tier-A sealed comparison")
    fig.savefig(PLOT, dpi=220)
    plt.close(fig)
    print(f"STEP_31_5_ANALYSIS: COMPLETE (strong_positive_claim_pass={strong})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
