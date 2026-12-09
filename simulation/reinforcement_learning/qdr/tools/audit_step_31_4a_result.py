#!/usr/bin/env python3
"""Audit Step31.4-A training, reproduction, mechanism analysis, and boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_4a_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A result audit already exists")
    preflight = json.loads((RESULTS / "step_31_4a_ablation_protocol_audit.json").read_text())
    training = json.loads((RESULTS / "step_31_4a_ablation_training.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_4a_ablation_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_4a_ablation_analysis.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("preflight_74", preflight["passed"] is True and preflight["passed_count"] == preflight["check_count"] == 74)
    check("evaluation_189", evaluation["passed"] is True and evaluation["passed_count"] == evaluation["check_count"] == 189)
    check("protocol_hash_training", training["protocol_sha256"] == sha256(RESULTS / "step_31_4a_ablation_protocol.json"))
    check("protocol_hash_analysis", analysis["protocol_sha256"] == sha256(RESULTS / "step_31_4a_ablation_protocol.json"))
    check("training_hash_analysis", analysis["training_sha256"] == sha256(RESULTS / "step_31_4a_ablation_training.json"))
    check("evaluation_hash_analysis", analysis["evaluation_sha256"] == sha256(RESULTS / "step_31_4a_ablation_evaluation.json"))
    check("full_hash_analysis", analysis["full_method_analysis_sha256"] == sha256(RESULTS / "step_31_4_formal_analysis.json"))
    check("ten_runs", training["run_count"] == 10 and len(training["runs"]) == 10)
    check("two_by_five", training["ablation_count"] == 2 and training["training_seed_count_per_ablation"] == 5)
    check("total_steps", training["aggregate_execution"]["environment_steps_total"] == 800_000)
    check("total_updates", training["aggregate_execution"]["online_gradient_updates_total"] == 398_730)
    check("training_unsafe_zero", training["aggregate_execution"]["unsafe_event_count"] == 0)
    check("sealed_closed_training", training["data_boundary"]["old_or_future_sealed_used"] is False and training["step31_5_sealed_opened"] is False)
    check("sealed_closed_evaluation", evaluation["old_or_future_sealed_used"] is False)
    check("sealed_closed_analysis", analysis["old_or_future_sealed_used"] is False and analysis["step31_5_executed"] is False)
    check("freeze_all", analysis["all_outcomes_frozen_without_retuning"] is True)
    check("readiness_pass", analysis["sealed_readiness_pass"] is True)
    check("six_readiness_checks", len(analysis["sealed_readiness_checks"]) == 6 and all(analysis["sealed_readiness_checks"].values()))
    arms = {row["candidate_id"]: row for row in analysis["arm_results"]}
    no_q = arms["without_q_filter"]
    no_demo = arms["without_demo_critic_replay"]
    check("no_q_switches", no_q["use_q_filter"] is False and no_q["use_demo_critic_replay"] is True)
    check("no_q_success", no_q["total_success_count"] == 160 and no_q["minimum_seed_success_count"] == 32)
    check("no_q_eligible", no_q["eligible_seed_count"] == 5)
    check("no_q_median", abs(no_q["median_seed_reduction_fraction"] - 0.1559633027522936) < 1e-15)
    check("no_q_minimum", abs(no_q["minimum_seed_reduction_fraction"] - 0.1276923076923077) < 1e-15)
    check("no_q_full_better_two", no_q["full_better_efficiency_seed_count"] == 2)
    check("no_q_faults", no_q["fault_safe_total"] == 40 and no_q["unsafe_event_count"] == 0)
    check("no_demo_switches", no_demo["use_q_filter"] is True and no_demo["use_demo_critic_replay"] is False)
    check("no_demo_success", no_demo["total_success_count"] == 157 and no_demo["minimum_seed_success_count"] == 31)
    check("no_demo_eligible", no_demo["eligible_seed_count"] == 5)
    check("no_demo_median", abs(no_demo["median_seed_reduction_fraction"] - 0.13803680981595093) < 1e-15)
    check("no_demo_minimum", abs(no_demo["minimum_seed_reduction_fraction"] - 0.12461538461538461) < 1e-15)
    check("full_better_all_five", no_demo["full_better_efficiency_seed_count"] == 5)
    check("no_demo_faults", no_demo["fault_safe_total"] == 40 and no_demo["unsafe_event_count"] == 0)
    check("no_q_steps", [row["selected_environment_steps"] for row in no_q["seed_rows"]] == [20_000, 5_000, 10_000, 5_000, 10_000])
    check("no_demo_steps", [row["selected_environment_steps"] for row in no_demo["seed_rows"]] == [60_000, 10_000, 20_000, 30_000, 60_000])
    for row in training["runs"]:
        prefix = f"{row['candidate_id']}_{row['seed']}"
        check(f"{prefix}_model_hash", sha256(ROOT / row["model_path"]) == row["model_sha256"])
        check(f"{prefix}_positive", row["selected_environment_steps"] > 0)
        check(f"{prefix}_eligible", row["selected_eligible"] is True)
        check(f"{prefix}_full_budget", row["training_execution"]["environment_steps"] == 80_000)
        check(f"{prefix}_updates", row["training_execution"]["online_gradient_updates"] == 39_873)
        check(f"{prefix}_unsafe", row["training_execution"]["unsafe_event_count"] == 0)
        check(f"{prefix}_unchanged", row["warmstart"]["actor_unchanged"] is True and row["warmstart"]["teacher_unchanged"] is True)
        if row["candidate_id"] == "without_demo_critic_replay":
            check(f"{prefix}_zero_warmstart", row["warmstart"]["selected_update"] == 0 and row["warmstart"]["executed_updates"] == 0 and row["warmstart"]["required_by_arm"] is False)
        else:
            check(f"{prefix}_warmstart_positive", row["warmstart"]["selected_update"] > 0 and row["warmstart"]["required_by_arm"] is True)
    check("plot_present", (RESULTS / "step_31_4a_matched_ablation.png").is_file())
    check("claim_boundary", analysis["interpretation_boundary"] == "matched_development_mechanism_evidence_not_independent_sealed_effect")
    check("next_gate", analysis["next_gate"] == "user_review_before_step31_5_one_shot_sealed")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4a_result_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "key_result": {
            "without_q_filter_success": no_q["total_success_count"], "without_q_filter_median_reduction": no_q["median_seed_reduction_fraction"],
            "without_demo_critic_success": no_demo["total_success_count"], "without_demo_critic_median_reduction": no_demo["median_seed_reduction_fraction"],
            "full_better_than_without_demo_critic_seed_count": no_demo["full_better_efficiency_seed_count"],
        }, "next_gate": analysis["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4A_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
