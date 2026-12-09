#!/usr/bin/env python3
"""Audit Step31.4 formal training, reproduction, analysis, and boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_4_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 result audit already exists")
    protocol = json.loads((RESULTS / "step_31_4_formal_protocol.json").read_text())
    preflight = json.loads((RESULTS / "step_31_4_formal_protocol_audit.json").read_text())
    training = json.loads((RESULTS / "step_31_4_formal_training.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_4_formal_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_4_formal_analysis.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("preflight_84", preflight["passed"] is True and preflight["passed_count"] == preflight["check_count"] == 84)
    check("evaluation_100", evaluation["passed"] is True and evaluation["passed_count"] == evaluation["check_count"] == 100)
    check("protocol_hash_training", training["protocol_sha256"] == sha256(RESULTS / "step_31_4_formal_protocol.json"))
    check("protocol_hash_analysis", analysis["protocol_sha256"] == sha256(RESULTS / "step_31_4_formal_protocol.json"))
    check("training_hash_analysis", analysis["training_sha256"] == sha256(RESULTS / "step_31_4_formal_training.json"))
    check("evaluation_hash_analysis", analysis["evaluation_sha256"] == sha256(RESULTS / "step_31_4_formal_evaluation.json"))
    check("schema", training["schema"] == "step_31_4_formal_training_v1")
    check("five_runs", training["run_count"] == 5 and len(training["runs"]) == 5)
    check("one_candidate", training["candidate_count"] == 1 and training["training_seed_count_per_candidate"] == 5)
    check("formal_seeds", [row["seed"] for row in training["runs"]] == list(range(31_200_000, 31_200_005)))
    check("total_environment_steps", training["aggregate_execution"]["environment_steps_total"] == 400_000)
    check("total_online_updates", training["aggregate_execution"]["online_gradient_updates_total"] == 199_365)
    check("training_unsafe_zero", training["aggregate_execution"]["unsafe_event_count"] == 0)
    check("formal_true", training["step31_4_formal_training_executed"] is True)
    check("train_data_used", training["data_boundary"]["train_demonstrations_used_for_gradient_updates"] is True)
    check("validation_selection_only", training["data_boundary"]["validation_used_for_critic_early_stop_only"] is True)
    check("sealed_closed_training", training["data_boundary"]["old_or_future_sealed_used"] is False and training["step31_5_sealed_opened"] is False)
    check("sealed_closed_evaluation", evaluation["old_or_future_sealed_used"] is False)
    check("sealed_closed_analysis", analysis["old_or_future_sealed_used"] is False and analysis["step31_5_executed"] is False)
    check("no_full_isaac_gui_video", training["full_isaac_gui_video_executed"] is False and analysis["full_isaac_gui_video_executed"] is False)
    check("no_hyperparameter_search", analysis["configuration"]["hyperparameter_search_performed"] is False)
    check("selected_fraction_050", analysis["configuration"]["candidate_id"] == "demo_fraction_050" and analysis["configuration"]["demonstration_fraction"] == 0.5)
    check("readiness_pass", analysis["formal_readiness_gate_pass"] is True)
    check("eight_gate_checks", len(analysis["formal_readiness_gate_checks"]) == 8 and all(analysis["formal_readiness_gate_checks"].values()))
    aggregate = analysis["aggregate"]
    check("eligible_five", aggregate["eligible_seed_count"] == 5)
    check("success_160", aggregate["total_development_success_count"] == 160 and aggregate["minimum_seed_success_count"] == 32)
    check("median_reduction", abs(aggregate["median_seed_paired_decision_reduction_fraction"] - 0.15408320493066255) < 1e-15)
    check("minimum_reduction", abs(aggregate["minimum_seed_paired_decision_reduction_fraction"] - 0.12923076923076923) < 1e-15)
    check("faults_40", aggregate["development_fault_safe_total"] == 40)
    check("unsafe_zero", aggregate["unsafe_event_count"] == 0)
    rows = analysis["seed_rows"]
    check("selected_steps", [row["selected_environment_steps"] for row in rows] == [20_000, 10_000, 10_000, 5_000, 10_000])
    check("all_success_32", all(row["success_count"] == 32 for row in rows))
    check("all_authority_95", all(row["learned_authority_fraction"] >= 0.95 for row in rows))
    check("all_force_below_30", all(row["maximum_axial_force_n"] < 30.0 for row in rows))
    check("all_faults_8", all(row["fault_safe_handling_count"] == 8 for row in rows))
    check("all_positive_reduction", all(row["paired_decision_reduction_fraction"] > 0 for row in rows))
    check("trajectory_five", len(analysis["training_trajectory_boundaries"]) == 5)
    check("trajectory_records_degradation", min(row["minimum_checkpoint_success_count"] for row in analysis["training_trajectory_boundaries"]) == 26)
    expected_warmstarts = [500, 750, 750, 750, 750]
    for index, row in enumerate(training["runs"]):
        prefix = f"seed_{row['seed']}"
        check(f"{prefix}_model_hash", sha256(ROOT / row["model_path"]) == row["model_sha256"])
        check(f"{prefix}_positive_checkpoint", row["selected_environment_steps"] > 0)
        check(f"{prefix}_selected_eligible", row["selected_eligible"] is True)
        check(f"{prefix}_warmstart", row["warmstart"]["selected_update"] == expected_warmstarts[index])
        check(f"{prefix}_warmstart_unchanged", row["warmstart"]["actor_unchanged"] is True and row["warmstart"]["teacher_unchanged"] is True)
        check(f"{prefix}_full_budget", row["training_execution"]["environment_steps"] == 80_000)
        check(f"{prefix}_online_updates", row["training_execution"]["online_gradient_updates"] == 39_873)
        check(f"{prefix}_training_unsafe", row["training_execution"]["unsafe_event_count"] == 0)
    check("plot_present", (RESULTS / "step_31_4_formal_dynamics.png").is_file())
    check("claim_boundary", analysis["claim_boundary"] == "development_selected_formal_checkpoints_only_not_H31_A_to_H31_E_sealed_confirmation")
    check("next_gate", analysis["next_gate"] == "user_review_before_step31_5_one_shot_sealed")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4_result_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks,
        "key_result": {
            "selected_steps": [row["selected_environment_steps"] for row in rows],
            "success_counts": [row["success_count"] for row in rows],
            "authority_fractions": [row["learned_authority_fraction"] for row in rows],
            "reduction_fractions": [row["paired_decision_reduction_fraction"] for row in rows],
            "formal_readiness_gate_pass": analysis["formal_readiness_gate_pass"],
        },
        "next_gate": analysis["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
