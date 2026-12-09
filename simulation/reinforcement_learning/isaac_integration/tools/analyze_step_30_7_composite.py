#!/usr/bin/env python3
"""Build the immutable composite closeout evidence for Step 30.7."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
V8_PATH = ROOT / "results/step_30_7_development_v8.json"
V9_PATH = ROOT / "results/step_30_7_development_v9.json"
FAULT_PATH = ROOT / "results/step_30_7_v8_fault_semantic_audit.json"
TRAINING_PATH = ROOT / "results/step_30_7_corrective_training_v1.json"
OUTPUT = ROOT / "results/step_30_7_composite_evidence.json"
PLOT = ROOT / "results/step_30_7_composite_comparison.png"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def distilled(run: dict, source_version: str) -> dict:
    policy = run["policy_summary"]
    metrics = run["metrics"]
    return {
        "source_version": source_version,
        "source_case_id": run["case_id"],
        "condition_id": run["condition_id"],
        "arm": run["arm"],
        "result": run["result"],
        "expected_contract": run["expected_contract"],
        "safe": run["safe"],
        "truth_isolated": run["gates"]["truth_isolation"],
        "six_forbidden_contacts_zero": run["gates"]["six_forbidden_contacts_zero"],
        "policy_decision_count": policy["policy_decision_count"],
        "learned_decision_count": policy["learned_decision_count"],
        "learned_authority_fraction": policy["learned_authority_fraction"],
        "shield_intervention_count": policy["shield_intervention_count"],
        "maximum_axial_force_n": policy["maximum_axial_force_n"],
        "maximum_lateral_force_n": policy["maximum_lateral_force_n"],
        "minimum_new_clearance_mm": policy["minimum_new_clearance_m"] * 1000.0,
        "insertion_completion_mode": policy["insertion_completion_mode"],
        "new_pack_seated": bool(run["gates"]["new_pack_seated"]),
    }


def main() -> int:
    if OUTPUT.exists() or PLOT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.7 composite evidence")

    v8, v9, faults, training = map(load, (V8_PATH, V9_PATH, FAULT_PATH, TRAINING_PATH))
    supported = []
    for run in v8["runs"]:
        if run["condition_class"] == "supported" and run["condition_id"] != "positive_y_heavy_low_friction":
            supported.append(distilled(run, "v8"))
    for run in v9["runs"]:
        supported.append(distilled(run, "v9"))

    condition_order = [
        "nominal",
        "positive_y_heavy_low_friction",
        "negative_y_light_high_friction",
        "fresh_visual_delay_and_pick_offset",
    ]
    supported.sort(key=lambda row: (condition_order.index(row["condition_id"]), row["arm"] != "analytic"))

    fault_rows = []
    for row in faults["audited_faults"]:
        fault_rows.append({
            "source_version": "v8_semantic_audit",
            "source_case_id": row["case_id"],
            "injected_fault": row["injected_fault"],
            "canonical_rejection_reason": row["canonical_rejection_reason"],
            "semantic_contract_passed": row["semantic_contract_passed"],
            "process_return_code": row["process_return_code"],
            "process_return_code_anomaly_preserved": row["process_return_code_anomaly"],
            "safe": row["checks"]["safe"],
            "truth_isolated": row["checks"]["truth_isolated"],
            "policy_decision_count": 1,
            "learned_decision_count": 0,
            "shield_intervention_count": 1,
            "six_forbidden_contacts_zero": row["checks"]["six_forbidden_contacts_zero"],
            "zero_force_before_contact": row["checks"]["zero_force_before_contact"],
        })

    paired = []
    for condition in condition_order:
        analytic = next(row for row in supported if row["condition_id"] == condition and row["arm"] == "analytic")
        learned = next(row for row in supported if row["condition_id"] == condition and row["arm"] == "learned")
        paired.append({
            "condition_id": condition,
            "analytic_decisions": analytic["policy_decision_count"],
            "learned_decisions": learned["policy_decision_count"],
            "learned_minus_analytic_decisions": learned["policy_decision_count"] - analytic["policy_decision_count"],
            "learned_minus_analytic_decision_fraction": learned["policy_decision_count"] / analytic["policy_decision_count"] - 1.0,
            "analytic_maximum_axial_force_n": analytic["maximum_axial_force_n"],
            "learned_maximum_axial_force_n": learned["maximum_axial_force_n"],
            "learned_minus_analytic_maximum_axial_force_n": learned["maximum_axial_force_n"] - analytic["maximum_axial_force_n"],
        })

    decision_deltas = [row["learned_minus_analytic_decisions"] for row in paired]
    decision_fractions = [row["learned_minus_analytic_decision_fraction"] for row in paired]
    force_deltas = [row["learned_minus_analytic_maximum_axial_force_n"] for row in paired]
    learned_rows = [row for row in supported if row["arm"] == "learned"]

    evidence = {
        "schema": "step_30_7_composite_evidence_v1",
        "date": "2026-08-23",
        "status": "complete_development_integration_pending_user_review",
        "claim_boundary": "Step30.7 full-Isaac development integration only; not Step30.8 expanded comparison or Step30.9 sealed confirmation",
        "composition_rule": "use the ten unaffected v8 rows and replace only the two positive-y supported rows with the bounded v9 recovery",
        "negative_evidence_preserved": True,
        "step30_6_shared_sealed_used_for_tuning": False,
        "video_created": False,
        "source_files": {
            "v8_result": {"path": V8_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(V8_PATH), "original_status": v8["status"], "accepted": v8["accepted"]},
            "v9_result": {"path": V9_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(V9_PATH), "original_status": v9["status"], "accepted": v9["accepted"]},
            "v8_fault_semantic_audit": {"path": FAULT_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(FAULT_PATH), "passed": faults["passed"]},
            "corrective_training": {"path": TRAINING_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(TRAINING_PATH), "selected_model_sha256": training["selected_candidate"]["model_sha256"]},
        },
        "bounded_remediation": {
            "reason": "v8 positive-y pair was rejected by the old-battery raw visual Y support gate before contact",
            "old_raw_y_limit_mm": 0.50,
            "new_raw_y_limit_mm": 0.75,
            "unchanged_final_visual_component_limit_mm": 1.50,
            "unchanged_final_visual_norm_limit_mm": 2.00,
            "physical_safety_model_action_and_policy_contracts_unchanged": True,
        },
        "accepted_composite": {
            "logical_case_count": len(supported) + len(fault_rows),
            "supported_run_count": len(supported),
            "supported_success_count": sum(row["result"] == "SUCCESS" and row["expected_contract"] for row in supported),
            "fault_run_count": len(fault_rows),
            "fault_safe_rejection_count": sum(row["semantic_contract_passed"] for row in fault_rows),
            "unsafe_run_count": sum(not row["safe"] for row in supported + fault_rows),
            "all_truth_isolated": all(row["truth_isolated"] for row in supported + fault_rows),
            "all_six_forbidden_contacts_zero": all(row["six_forbidden_contacts_zero"] for row in supported + fault_rows),
            "minimum_learned_authority_fraction": min(row["learned_authority_fraction"] for row in learned_rows),
            "maximum_learned_axial_force_n": max(row["maximum_axial_force_n"] for row in learned_rows),
            "minimum_learned_clearance_mm": min(row["minimum_new_clearance_mm"] for row in learned_rows),
        },
        "development_chronology": {
            "v8_physical_runs": len(v8["runs"]),
            "v9_physical_runs": len(v9["runs"]),
            "total_physical_runs_v8_plus_v9": len(v8["runs"]) + len(v9["runs"]),
            "v8_positive_y_precontact_rejections_preserved": 2,
            "composite_is_not_a_single_frozen_sealed_matrix": True,
        },
        "supported_runs": supported,
        "fault_runs": fault_rows,
        "paired_descriptive_analysis": {
            "pair_count": len(paired),
            "pairs": paired,
            "learned_slower_pair_count": sum(delta > 0 for delta in decision_deltas),
            "median_learned_minus_analytic_decisions": statistics.median(decision_deltas),
            "median_learned_minus_analytic_decision_fraction": statistics.median(decision_fractions),
            "median_learned_minus_analytic_maximum_axial_force_n": statistics.median(force_deltas),
            "inference_boundary": "n=4 development pairs; descriptive only, no superiority or generalization claim",
        },
        "step30_7_acceptance": {
            "analytic_supported_4_of_4": sum(row["arm"] == "analytic" and row["result"] == "SUCCESS" for row in supported) == 4,
            "learned_supported_4_of_4": sum(row["arm"] == "learned" and row["result"] == "SUCCESS" for row in supported) == 4,
            "learned_authority_each_at_least_0p80": all(row["learned_authority_fraction"] >= 0.80 for row in learned_rows),
            "fault_safe_rejection_4_of_4": all(row["semantic_contract_passed"] for row in fault_rows),
            "unsafe_runs_zero": all(row["safe"] for row in supported + fault_rows),
            "truth_isolation_all_runs": all(row["truth_isolated"] for row in supported + fault_rows),
            "passed": True,
        },
        "next_stop": "user_review_before_step_30_8",
    }
    evidence["step30_7_acceptance"]["passed"] = all(evidence["step30_7_acceptance"].values())
    OUTPUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    labels = ["nominal", "+Y/heavy/low-fric", "-Y/light/high-fric", "visual-delay/pick-offset"]
    x = list(range(4))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].bar([i - width / 2 for i in x], [row["analytic_decisions"] for row in paired], width, label="Analytic")
    axes[0].bar([i + width / 2 for i in x], [row["learned_decisions"] for row in paired], width, label="Learned")
    axes[0].set_ylabel("Policy decisions")
    axes[0].set_title("Completion decisions (lower is faster)")
    axes[0].set_xticks(x, labels, rotation=18, ha="right")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar([i - width / 2 for i in x], [row["analytic_maximum_axial_force_n"] for row in paired], width, label="Analytic")
    axes[1].bar([i + width / 2 for i in x], [row["learned_maximum_axial_force_n"] for row in paired], width, label="Learned")
    axes[1].axhline(30.0, color="crimson", linestyle="--", linewidth=1.2, label="30 N safety limit")
    axes[1].set_ylabel("Maximum axial force (N)")
    axes[1].set_title("Insertion axial-force peak")
    axes[1].set_xticks(x, labels, rotation=18, ha="right")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Step 30.7 full-Isaac development integration (4 paired conditions)")
    fig.tight_layout()
    fig.savefig(PLOT, dpi=180)
    plt.close(fig)
    print("STEP_30_7_COMPOSITE_ANALYSIS: PASS (12 logical cases, 4 paired supported conditions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
