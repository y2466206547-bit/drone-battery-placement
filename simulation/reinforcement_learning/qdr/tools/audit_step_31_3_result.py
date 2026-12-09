#!/usr/bin/env python3
"""Audit Step31.3 bounded training, reproduction, selection, and boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_3_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 result audit already exists")
    protocol = json.loads((RESULTS / "step_31_3_bounded_protocol.json").read_text())
    preflight = json.loads((RESULTS / "step_31_3_bounded_protocol_audit.json").read_text())
    training = json.loads((RESULTS / "step_31_3_bounded_training.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_3_bounded_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_3_bounded_analysis.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("preflight_80", preflight["passed"] is True and preflight["passed_count"] == preflight["check_count"] == 80)
    check("independent_evaluation_77", evaluation["passed"] is True and evaluation["passed_count"] == evaluation["check_count"] == 77)
    check("protocol_hash_training", training["protocol_sha256"] == sha256(RESULTS / "step_31_3_bounded_protocol.json"))
    check("protocol_hash_analysis", analysis["protocol_sha256"] == sha256(RESULTS / "step_31_3_bounded_protocol.json"))
    check("training_hash_analysis", analysis["training_sha256"] == sha256(RESULTS / "step_31_3_bounded_training.json"))
    check("evaluation_hash_analysis", analysis["evaluation_sha256"] == sha256(RESULTS / "step_31_3_bounded_evaluation.json"))
    check("four_runs", training["run_count"] == 4 and len(training["runs"]) == 4)
    check("two_by_two", training["candidate_count"] == 2 and training["training_seed_count_per_candidate"] == 2)
    check("total_environment_steps", training["aggregate_execution"]["environment_steps_total"] == 160_000)
    check("total_online_updates", training["aggregate_execution"]["online_gradient_updates_total"] == 79_492)
    check("training_unsafe_zero", training["aggregate_execution"]["unsafe_event_count"] == 0)
    check("train_gradient_used", training["data_boundary"]["train_demonstrations_used_for_gradient_updates"] is True)
    check("validation_selection_only", training["data_boundary"]["validation_used_for_critic_early_stop_only"] is True)
    check("sealed_closed_training", training["data_boundary"]["old_or_future_sealed_used"] is False)
    check("sealed_closed_evaluation", evaluation["old_or_future_sealed_used"] is False)
    check("sealed_closed_analysis", analysis["old_or_future_sealed_used"] is False)
    check("no_full_isaac", training["full_isaac_gui_video_executed"] is False and evaluation["full_isaac_gui_video_executed"] is False)
    check("formal_not_run", training["step31_4_formal_training_executed"] is False and analysis["formal_step31_4_training_executed"] is False)
    check("candidate_search_not_expanded", analysis["candidate_search_expanded"] is False)
    check("selected_fraction_050", analysis["selected_candidate_id"] == "demo_fraction_050" and analysis["selected_candidate"]["demonstration_fraction"] == 0.5)
    check("directional_pass", analysis["directional_gate_pass"] is True)
    check("all_six_direction_checks", len(analysis["directional_gate_checks"]) == 6 and all(analysis["directional_gate_checks"].values()))
    selected = analysis["selected_candidate"]
    check("selected_min_success_32", selected["minimum_seed_success_count"] == 32)
    check("selected_total_success_64", selected["total_success_count"] == 64)
    check("selected_two_eligible", selected["eligible_seed_count"] == 2)
    check("selected_median_reduction", abs(selected["median_seed_paired_decision_reduction_fraction"] - 0.1493421832404883) < 1e-15)
    check("selected_min_reduction", abs(selected["minimum_seed_paired_decision_reduction_fraction"] - 0.1448382126348228) < 1e-15)
    check("selected_unsafe_zero", selected["unsafe_event_count"] == 0)
    check("selected_faults_16", selected["fault_safe_total"] == 16)
    selected_rows = selected["seed_rows"]
    check("selected_steps_5k_10k", [row["selected_environment_steps"] for row in selected_rows] == [5_000, 10_000])
    check("selected_authority_95", all(row["learned_authority_fraction"] >= 0.95 for row in selected_rows))
    check("selected_force_below_30", all(row["maximum_axial_force_n"] < 30.0 for row in selected_rows))
    candidate_025 = next(row for row in analysis["candidate_results"] if row["candidate_id"] == "demo_fraction_025")
    check("candidate_025_two_eligible", candidate_025["eligible_seed_count"] == 2)
    check("candidate_025_success_64", candidate_025["total_success_count"] == 64)
    check("candidate_050_better_median_reduction", selected["median_seed_paired_decision_reduction_fraction"] > candidate_025["median_seed_paired_decision_reduction_fraction"])
    check("candidate_050_better_min_reduction", selected["minimum_seed_paired_decision_reduction_fraction"] > candidate_025["minimum_seed_paired_decision_reduction_fraction"])
    for row in training["runs"]:
        prefix = f"{row['candidate_id']}_{row['seed']}"
        check(f"{prefix}_model_hash", sha256(ROOT / row["model_path"]) == row["model_sha256"])
        check(f"{prefix}_positive_checkpoint", row["selected_environment_steps"] > 0)
        check(f"{prefix}_selected_eligible", row["selected_eligible"] is True)
        check(f"{prefix}_warmstart_750", row["warmstart"]["selected_update"] == 750)
        check(f"{prefix}_warmstart_actor_teacher", row["warmstart"]["actor_unchanged"] is True and row["warmstart"]["teacher_unchanged"] is True)
        check(f"{prefix}_training_unsafe_zero", row["training_execution"]["unsafe_event_count"] == 0)
        check(f"{prefix}_full_budget", row["training_execution"]["environment_steps"] == 40_000)
        check(f"{prefix}_online_updates", row["training_execution"]["online_gradient_updates"] == 19_873)
    check("plot_present", (RESULTS / "step_31_3_bounded_dynamics.png").is_file())
    check("next_gate", analysis["next_gate"] == "user_review_before_step31_4_formal_five_seed_training")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_3_result_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "key_result": {
            "selected_candidate_id": analysis["selected_candidate_id"],
            "selected_steps": [row["selected_environment_steps"] for row in selected_rows],
            "selected_success_counts": [row["success_count"] for row in selected_rows],
            "selected_authority_fractions": [row["learned_authority_fraction"] for row in selected_rows],
            "selected_reduction_fractions": [row["paired_decision_reduction_fraction"] for row in selected_rows],
            "directional_gate_pass": analysis["directional_gate_pass"],
        },
        "next_gate": analysis["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_3_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
