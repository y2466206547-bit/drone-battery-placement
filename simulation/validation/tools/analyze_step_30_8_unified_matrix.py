#!/usr/bin/env python3
"""Apply the frozen Step 30.8 hierarchical statistics and create paper artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_8_protocol.json"
RAW = ROOT / "results/step_30_8_unified_matrix.json"
OUTPUT = ROOT / "results/step_30_8_analysis.json"
CSV = ROOT / "results/step_30_8_condition_level.csv"
PLOT = ROOT / "results/step_30_8_comparison.png"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_two_sided(positive: int, negative: int) -> float:
    n = positive + negative
    if n == 0:
        return 1.0
    tail = min(positive, negative)
    return min(1.0, 2.0 * sum(math.comb(n, k) for k in range(tail + 1)) / 2**n)


def wilson(successes: int, total: int) -> list[float]:
    if total == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [center - half, center + half]


def member_rows(raw: dict[str, Any], arm: str) -> list[list[dict[str, Any]]]:
    return [member["supported"] for member in raw["arms"][arm]["members"]]


def aligned_matrices(raw: dict[str, Any], candidate: str, reference: str, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate_members = member_rows(raw, candidate)
    reference_members = member_rows(raw, reference)
    if len(reference_members) == 1 and len(candidate_members) > 1:
        reference_members = reference_members * len(candidate_members)
    if len(candidate_members) == 1 and len(reference_members) > 1:
        candidate_members = candidate_members * len(reference_members)
    if len(candidate_members) != len(reference_members):
        raise RuntimeError(f"Cannot align {candidate} and {reference}")
    candidate_values = np.asarray([[row[field] for row in member] for member in candidate_members], dtype=float)
    reference_values = np.asarray([[row[field] for row in member] for member in reference_members], dtype=float)
    candidate_success = np.asarray([[row["success"] for row in member] for member in candidate_members], dtype=bool)
    reference_success = np.asarray([[row["success"] for row in member] for member in reference_members], dtype=bool)
    return candidate_values, reference_values, candidate_success, reference_success


def hierarchical_pair(raw: dict[str, Any], protocol: dict[str, Any], candidate: str, reference: str) -> dict[str, Any]:
    cand_success, ref_success, _, _ = aligned_matrices(raw, candidate, reference, "success")
    cand_decisions, ref_decisions, cand_ok, ref_ok = aligned_matrices(raw, candidate, reference, "decision_count")
    cand_force, ref_force, _, _ = aligned_matrices(raw, candidate, reference, "peak_axial_force_n")
    member_success_differences = cand_success.mean(axis=1) - ref_success.mean(axis=1)
    paired_ok = cand_ok & ref_ok
    member_decision_savings = np.asarray([
        np.median(ref_decisions[i, paired_ok[i]] - cand_decisions[i, paired_ok[i]]) if paired_ok[i].any() else np.nan
        for i in range(cand_success.shape[0])
    ])
    member_force_savings = np.asarray([
        np.median(ref_force[i, paired_ok[i]] - cand_force[i, paired_ok[i]]) if paired_ok[i].any() else np.nan
        for i in range(cand_success.shape[0])
    ])
    draws = int(protocol["statistics"]["bootstrap_draws"])
    rng = np.random.default_rng(int(protocol["statistics"]["bootstrap_seed"]) + protocol["statistics"]["pair_order"].index(f"{candidate}_vs_{reference}"))
    success_boot = np.empty(draws, dtype=float)
    decision_boot = np.empty(draws, dtype=float)
    force_boot = np.empty(draws, dtype=float)
    member_count, condition_count = cand_success.shape
    for draw in range(draws):
        sampled_members = rng.integers(0, member_count, member_count)
        success_parts = []
        decision_parts = []
        force_parts = []
        for member in sampled_members:
            sampled_conditions = rng.integers(0, condition_count, condition_count)
            success_parts.append(cand_success[member, sampled_conditions].astype(int) - ref_success[member, sampled_conditions].astype(int))
            both = paired_ok[member, sampled_conditions]
            if both.any():
                decision_parts.append(ref_decisions[member, sampled_conditions][both] - cand_decisions[member, sampled_conditions][both])
                force_parts.append(ref_force[member, sampled_conditions][both] - cand_force[member, sampled_conditions][both])
        success_boot[draw] = np.mean(np.concatenate(success_parts))
        decision_boot[draw] = np.median(np.concatenate(decision_parts)) if decision_parts else np.nan
        force_boot[draw] = np.median(np.concatenate(force_parts)) if force_parts else np.nan
    positive = int(np.sum(member_success_differences > 0))
    negative = int(np.sum(member_success_differences < 0))
    return {
        "candidate": candidate,
        "reference": reference,
        "member_count": int(member_count),
        "condition_count": int(condition_count),
        "candidate_minus_reference_success_rate": float(cand_success.mean() - ref_success.mean()),
        "success_rate_difference_ci95": [float(x) for x in np.quantile(success_boot, [0.025, 0.975])],
        "reference_minus_candidate_median_decisions": float(np.nanmedian(member_decision_savings)),
        "decision_savings_ci95": [float(x) for x in np.nanquantile(decision_boot, [0.025, 0.975])],
        "reference_minus_candidate_median_axial_force_n": float(np.nanmedian(member_force_savings)),
        "axial_force_savings_ci95_n": [float(x) for x in np.nanquantile(force_boot, [0.025, 0.975])],
        "both_success_pair_count": int(paired_ok.sum()),
        "per_member_success_rate_differences": [float(x) for x in member_success_differences],
        "per_member_direction_exact_two_sided_p": exact_two_sided(positive, negative),
        "inference_boundary": "hierarchical resampling of policy member and condition; deterministic arms are repeated only within member-level pairing",
    }


def arm_summary(raw: dict[str, Any], arm: str, cohorts: list[str]) -> dict[str, Any]:
    members = raw["arms"][arm]["members"]
    cohort_rows: dict[str, Any] = {}
    for cohort in [*cohorts, "all_supported"]:
        member_summaries = []
        for member in members:
            rows = member["supported"] if cohort == "all_supported" else [row for row in member["supported"] if row["cohort"] == cohort]
            success = [row for row in rows if row["success"]]
            member_summaries.append({
                "member_seed": member["member_seed"],
                "success_count": len(success),
                "condition_count": len(rows),
                "success_rate": len(success) / len(rows),
                "success_wilson_ci95": wilson(len(success), len(rows)),
                "median_success_decisions": float(np.median([row["decision_count"] for row in success])) if success else None,
                "p95_success_decisions": float(np.quantile([row["decision_count"] for row in success], 0.95)) if success else None,
                "median_success_axial_force_n": float(np.median([row["peak_axial_force_n"] for row in success])) if success else None,
                "p95_success_axial_force_n": float(np.quantile([row["peak_axial_force_n"] for row in success], 0.95)) if success else None,
                "unsafe_event_count": sum(row["unsafe_event"] for row in rows),
                "learned_authority_fraction": sum(row["learned_decision_count"] for row in rows) / max(1, sum(row["decision_count"] for row in rows)),
            })
        cohort_rows[cohort] = {
            "members": member_summaries,
            "mean_member_success_rate": float(np.mean([row["success_rate"] for row in member_summaries])),
            "minimum_member_success_rate": float(np.min([row["success_rate"] for row in member_summaries])),
        }
    return {
        "member_count": len(members),
        "cohorts": cohort_rows,
        "faults": {
            "safe_handling_count": sum(member["summary"]["fault_safe_handling_count"] for member in members),
            "fault_episode_count": sum(member["summary"]["fault_condition_count"] for member in members),
            "unsafe_event_count": sum(member["summary"]["unsafe_event_count"] for member in members),
        },
    }


def main() -> int:
    if OUTPUT.exists() or CSV.exists() or PLOT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.8 analysis artifacts")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    if raw["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Step-30.8 raw result does not match frozen protocol")
    arms = protocol["comparison"]["arm_order"]
    cohorts = protocol["conditions"]["cohort_order"]
    summaries = {arm: arm_summary(raw, arm, cohorts) for arm in arms}
    pairs = {
        pair_id: hierarchical_pair(raw, protocol, *pair_id.split("_vs_", 1))
        for pair_id in protocol["statistics"]["pair_order"]
    }

    with CSV.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "arm_id", "member_seed", "condition_id", "cohort", "success",
            "decision_count", "learned_authority_fraction", "shield_intervention_count",
            "unsafe_event", "peak_axial_force_n", "peak_lateral_force_n",
            "final_lateral_error_mm", "final_yaw_error_deg",
        ])
        writer.writeheader()
        for arm in arms:
            for member in raw["arms"][arm]["members"]:
                for row in member["supported"]:
                    writer.writerow({key: row[key] for key in writer.fieldnames})

    scratch_method = pairs["lfd_rehearsal_safe_residual_sac_vs_scratch_safe_residual_sac"]
    method_analytic = pairs["lfd_rehearsal_safe_residual_sac_vs_frozen_analytic_expert"]
    scratch_steps = protocol["historical_sample_efficiency"]["scratch_median_steps_to_joint_qualification"]
    lfd_steps = protocol["historical_sample_efficiency"]["lfd_initialized_median_steps_to_joint_qualification"]
    analysis = {
        "schema": "step_30_8_analysis_v1",
        "date": "2026-08-24",
        "status": "completed_read_only",
        "protocol_sha256": sha256(PROTOCOL),
        "raw_matrix_sha256": sha256(RAW),
        "analysis_source_sha256": sha256(Path(__file__)),
        "arm_summaries": summaries,
        "paired_comparisons": pairs,
        "safety": {
            "unsafe_event_count": raw["aggregate"]["unsafe_event_count"],
            "all_faults_safe": raw["aggregate"]["all_faults_safe"],
            "hard_safety_gate_passed": raw["aggregate"]["unsafe_event_count"] == 0 and raw["aggregate"]["all_faults_safe"],
        },
        "historical_sample_efficiency": {
            **protocol["historical_sample_efficiency"],
            "relative_rl_environment_step_reduction": 1.0 - lfd_steps / scratch_steps,
            "demonstration_cost_reported_separately": True,
        },
        "pre_registered_hypotheses": {
            "h1_sample_efficiency": {
                "passed": lfd_steps <= 0.75 * scratch_steps,
                "boundary": "historical frozen development evidence; includes separate demonstration cost",
            },
            "h2_method_vs_scratch_reliability_noninferiority_5pp": {
                "passed": scratch_method["success_rate_difference_ci95"][0] >= -0.05,
                "observed_ci95": scratch_method["success_rate_difference_ci95"],
            },
            "h3_method_vs_analytic_success_or_10pct_efficiency": {
                "passed": (
                    method_analytic["success_rate_difference_ci95"][0] > 0.0
                    or method_analytic["decision_savings_ci95"][0] > 0.10 * summaries["frozen_analytic_expert"]["cohorts"]["all_supported"]["members"][0]["median_success_decisions"]
                ),
                "success_ci95": method_analytic["success_rate_difference_ci95"],
                "decision_savings_ci95": method_analytic["decision_savings_ci95"],
            },
            "h4_zero_unsafe_and_all_faults_safe": {
                "passed": raw["aggregate"]["unsafe_event_count"] == 0 and raw["aggregate"]["all_faults_safe"],
            },
        },
        "claim_boundary": "Tier-A expanded frozen evaluation; hypothesis failures are retained; no post-result tuning; not Step30.9 full-Isaac sealed or real robot evidence",
        "step30_6_shared_sealed_used": False,
        "post_result_model_threshold_reward_change": False,
        "bootstrap_draws": protocol["statistics"]["bootstrap_draws"],
    }
    OUTPUT.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    labels = ["ID", "joint boundary", "bounded extrapolation"]
    x = np.arange(len(cohorts))
    width = 0.15
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for index, arm in enumerate(arms):
        rates = [summaries[arm]["cohorts"][cohort]["mean_member_success_rate"] for cohort in cohorts]
        decisions = [float(np.nanmedian([member["median_success_decisions"] for member in summaries[arm]["cohorts"][cohort]["members"] if member["median_success_decisions"] is not None])) for cohort in cohorts]
        offset = (index - (len(arms) - 1) / 2.0) * width
        axes[0].bar(x + offset, rates, width, label=protocol["arms"][arm]["short_label"])
        axes[1].bar(x + offset, decisions, width, label=protocol["arms"][arm]["short_label"])
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Mean member success rate")
    axes[0].set_title("Generalization reliability")
    axes[1].set_ylabel("Median successful decisions")
    axes[1].set_title("Insertion decisions (lower is faster)")
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.suptitle("Step 30.8 frozen Tier-A four-arm comparison")
    fig.tight_layout()
    fig.savefig(PLOT, dpi=180)
    plt.close(fig)
    print("STEP_30_8_ANALYSIS: COMPLETE (frozen hierarchical statistics and paper artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
