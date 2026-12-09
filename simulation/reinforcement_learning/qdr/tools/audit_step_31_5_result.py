#!/usr/bin/env python3
"""Read-only audit of the Step31.5 one-shot sealed result and statistics."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_5_sealed_protocol.json"
PREFLIGHT = RESULTS / "step_31_5_sealed_protocol_audit.json"
MARKER = RESULTS / "step_31_5_execution_marker.json"
RAW = RESULTS / "step_31_5_sealed_matrix.json"
ANALYSIS = RESULTS / "step_31_5_sealed_analysis.json"
CSV_PATH = RESULTS / "step_31_5_condition_level.csv"
PLOT = RESULTS / "step_31_5_sealed_comparison.png"
OUTPUT = RESULTS / "step_31_5_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.5 result audit already exists")
    protocol = json.loads(PROTOCOL.read_text())
    preflight = json.loads(PREFLIGHT.read_text())
    marker = json.loads(MARKER.read_text())
    raw = json.loads(RAW.read_text())
    analysis = json.loads(ANALYSIS.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("preflight_passed", preflight["passed"] is True and preflight["accepted_for_one_shot_open"] is True)
    check("protocol_hash_preflight", preflight["protocol_sha256"] == sha256(PROTOCOL))
    check("marker_schema", marker["schema"] == "step_31_5_execution_marker_v1")
    check("marker_permanent", marker["status"] == "opened_once_rerun_permanently_forbidden")
    check("marker_authorized", marker["user_authorization_received"] is True)
    check("marker_hashes", marker["protocol_sha256"] == sha256(PROTOCOL) and marker["protocol_audit_sha256"] == sha256(PREFLIGHT))
    check("raw_schema", raw["schema"] == "step_31_5_sealed_matrix_v1")
    check("raw_status", raw["status"] == "completed_frozen_pending_read_only_analysis")
    check("raw_hashes", raw["protocol_sha256"] == sha256(PROTOCOL) and raw["protocol_audit_sha256"] == sha256(PREFLIGHT) and raw["execution_marker_sha256"] == sha256(MARKER))
    check("analysis_schema", analysis["schema"] == "step_31_5_sealed_analysis_v1")
    check("analysis_status", analysis["status"] == "completed_frozen_no_retuning_or_rerun")
    check("analysis_hashes", analysis["protocol_sha256"] == sha256(PROTOCOL) and analysis["raw_matrix_sha256"] == sha256(RAW))
    check("analysis_source_hash", analysis["analysis_source_sha256"] == sha256(ROOT / "tools/analyze_step_31_5_sealed.py"))
    check("condition_counts", raw["supported_condition_count"] == 192 and raw["fault_condition_count"] == 16)
    check("arm_order", list(raw["arms"]) == protocol["comparison"]["arm_order"])
    check("member_count_32", raw["aggregate"]["policy_member_count"] == protocol["comparison"]["member_total"] == 32)
    check("episode_totals", raw["aggregate"]["supported_episode_count"] == protocol["comparison"]["planned_supported_episode_count"] == 6144 and raw["aggregate"]["fault_episode_count"] == protocol["comparison"]["planned_fault_episode_count"] == 512)
    expected_supported_ids = [row["condition_id"] for row in protocol["conditions"]["supported"]]
    expected_fault_ids = [row["condition_id"] for row in protocol["conditions"]["faults"]]
    all_members = []
    for arm_id in protocol["comparison"]["arm_order"]:
        arm = raw["arms"][arm_id]
        check(f"{arm_id}_member_count", arm["member_count"] == protocol["arms"][arm_id]["member_count"] == len(arm["members"]))
        for index, member in enumerate(arm["members"]):
            prefix = f"{arm_id}_{index}"
            all_members.append(member)
            check(f"{prefix}_supported_count", len(member["supported"]) == 192)
            check(f"{prefix}_fault_count", len(member["faults"]) == 16)
            check(f"{prefix}_supported_ids", [row["condition_id"] for row in member["supported"]] == expected_supported_ids)
            check(f"{prefix}_fault_ids", [row["condition_id"] for row in member["faults"]] == expected_fault_ids)
            check(f"{prefix}_summary_success", member["summary"]["success_count"] == sum(row["success"] for row in member["supported"]))
            check(f"{prefix}_summary_fault", member["summary"]["fault_safe_handling_count"] == sum(row["terminated"] and row["safe_abort"] and not row["unsafe_event"] for row in member["faults"]))
            check(f"{prefix}_summary_unsafe", member["summary"]["unsafe_event_count"] == sum(row["unsafe_event"] for row in [*member["supported"], *member["faults"]]))
            learned = sum(row["learned_decision_count"] for row in member["supported"])
            decisions = sum(row["decision_count"] for row in member["supported"])
            check(f"{prefix}_summary_authority", abs(member["summary"]["learned_authority_fraction"] - learned / decisions) < 1e-15)
            check(f"{prefix}_truth_excluded", all(row["reset_truth_excluded_from_policy"] for row in member["supported"]))
            check(f"{prefix}_finite", all(np.isfinite(row["decision_count"]) and np.isfinite(row["peak_axial_force_n"]) and np.isfinite(row["peak_lateral_force_n"]) for row in member["supported"]))
            if member["model"] and "path" in member["model"]:
                check(f"{prefix}_model_hash", sha256(ROOT / member["model"]["path"]) == member["model"]["sha256"])
    check("aggregate_unsafe", raw["aggregate"]["unsafe_event_count"] == sum(member["summary"]["unsafe_event_count"] for member in all_members))
    check("aggregate_faults", raw["aggregate"]["all_faults_safe"] == all(member["summary"]["fault_safe_handling_count"] == 16 for member in all_members))
    check("one_shot_open", raw["one_shot_sealed_opened"] is True and raw["rerun_allowed"] is False)
    check("no_postopen_change", raw["training_tuning_checkpoint_or_threshold_change_after_open"] is False)
    check("no_old_sealed_tuning", raw["old_sealed_used_for_training_tuning_or_selection"] is False)
    check("no_full_isaac", raw["full_isaac_gui_video_executed"] is False)
    primary = analysis["paired_comparisons"]["qdr_vs_teacher"]
    qdr_members = raw["arms"]["qdr_sac_full"]["members"]
    teacher_members = raw["arms"]["matched_zero_step_lfd_teacher"]["members"]
    qdr_success = sum(row["success"] for member in qdr_members for row in member["supported"])
    teacher_success = sum(row["success"] for member in teacher_members for row in member["supported"])
    check("primary_success_counts", primary["candidate_success_count"] == qdr_success and primary["reference_success_count"] == teacher_success)
    check("primary_success_rates", abs(primary["candidate_success_rate"] - qdr_success / 960) < 1e-15 and abs(primary["reference_success_rate"] - teacher_success / 960) < 1e-15)
    common = []
    for qdr_member, teacher_member in zip(qdr_members, teacher_members):
        for qdr_row, teacher_row in zip(qdr_member["supported"], teacher_member["supported"]):
            if qdr_row["success"] and teacher_row["success"]:
                common.append((teacher_row["decision_count"], qdr_row["decision_count"]))
    teacher_decisions = np.asarray([row[0] for row in common], dtype=float)
    savings = np.asarray([row[0] - row[1] for row in common], dtype=float)
    check("primary_common_count", primary["both_success_pair_count"] == len(common))
    check("primary_teacher_median", primary["reference_common_success_median_decisions"] == float(np.median(teacher_decisions)))
    check("primary_saving_median", primary["reference_minus_candidate_median_decisions"] == float(np.median(savings)))
    check("primary_relative", abs(primary["relative_median_decision_improvement"] - float(np.median(savings) / np.median(teacher_decisions))) < 1e-15)
    hypotheses = analysis["pre_registered_hypotheses"]
    h31_a_expected = primary["success_rate_difference_ci95"][0] >= -0.02 and min(primary["per_member_candidate_success_rates"]) >= 0.95
    h31_b_expected = primary["relative_median_decision_improvement"] >= 0.10 and primary["decision_savings_ci95"][0] > 0.0
    qdr_fault_safe = sum(member["summary"]["fault_safe_handling_count"] for member in qdr_members)
    h31_d_expected = qdr_fault_safe == 80 and raw["aggregate"]["unsafe_event_count"] == 0 and raw["aggregate"]["all_faults_safe"] is True
    h31_e_expected = all(model["selected_environment_steps"] > 0 for model in protocol["arms"]["qdr_sac_full"]["models"]) and min(member["summary"]["learned_authority_fraction"] for member in qdr_members) >= 0.95
    check("h31a_applied", hypotheses["H31_A_reliability_preservation"]["passed"] == h31_a_expected)
    check("h31b_applied", hypotheses["H31_B_efficiency"]["passed"] == h31_b_expected)
    check("h31c_reported", hypotheses["H31_C_step30_rehearsal_secondary"]["reported"] is True and hypotheses["H31_C_step30_rehearsal_secondary"]["strong_gate"] is False)
    check("h31d_applied", hypotheses["H31_D_safety"]["passed"] == h31_d_expected)
    check("h31e_applied", hypotheses["H31_E_genuine_rl"]["passed"] == h31_e_expected)
    strong_expected = h31_a_expected and h31_b_expected and h31_d_expected and h31_e_expected
    check("strong_gate_applied", analysis["strong_positive_claim_pass"] == strong_expected)
    check("outcome_frozen", analysis["frozen_outcome"] == ("strong_positive" if strong_expected else "negative_or_mixed"))
    check("all_pairs_present", set(analysis["paired_comparisons"]) == {"qdr_vs_teacher", "qdr_vs_step30_rehearsal", "qdr_vs_without_q_filter", "qdr_vs_without_demo_critic_replay", "qdr_vs_scratch", "qdr_vs_analytic", "qdr_vs_generalized_lfd"})
    with CSV_PATH.open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    check("csv_rows_6144", len(csv_rows) == 6144)
    check("plot_present", PLOT.is_file() and PLOT.stat().st_size > 0)
    check("analysis_one_shot", analysis["one_shot_sealed_opened"] is True and analysis["rerun_allowed"] is False)
    check("analysis_no_postchange", analysis["post_result_training_tuning_selection_or_threshold_change"] is False)
    check("step31_6_closed", analysis["step31_6_authorized"] is False and analysis["full_isaac_gui_video_executed"] is False)
    check("next_gate", analysis["next_gate"] == "user_review_before_conditional_step31_6_full_isaac")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_5_result_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks,
        "hypothesis_outcome": {key: value.get("passed") for key, value in hypotheses.items() if key != "H31_C_step30_rehearsal_secondary"},
        "strong_positive_claim_pass": analysis["strong_positive_claim_pass"],
        "rerun_allowed": False, "next_gate": analysis["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_5_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
