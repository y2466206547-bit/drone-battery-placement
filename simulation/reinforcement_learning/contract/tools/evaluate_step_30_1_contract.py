#!/usr/bin/env python3
"""Independently evaluate the frozen Step-30.1 AI simulation contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain one JSON object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contract",
        type=Path,
        default=ROOT / "results/step_30_1_ai_simulation_contract.json",
    )
    parser.add_argument(
        "--environment-audit",
        type=Path,
        default=ROOT / "results/step_30_1_environment_audit.json",
    )
    parser.add_argument(
        "--definition",
        type=Path,
        default=ROOT / "results/step_30_definition.md",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/step_30_1_contract_evaluation.json",
    )
    args = parser.parse_args()

    contract = load(args.contract)
    environment = load(args.environment_audit)
    definition = args.definition.read_text(encoding="utf-8")
    checks: list[dict[str, object]] = []

    def require(condition: bool, name: str) -> None:
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    require(contract["schema"] == "step_30_1_ai_simulation_contract_v1", "contract_schema")
    require(contract["status"] == "frozen_before_step_30_training_or_new_data", "pretraining_freeze")
    require(contract["user_confirmation"]["step_30_started"] is True, "user_started_step_30")
    require(
        contract["user_confirmation"]["step_30_is_complete_ai_simulation_stage"] is True,
        "step_30_total_ai_scope",
    )
    require(len(contract["step_30_substeps"]) == 9, "nine_substeps")
    require(
        contract["step_30_substeps"][0].startswith("30.1_")
        and contract["step_30_substeps"][-1].startswith("30.9_"),
        "substep_order",
    )
    require(contract["task"]["object"] == "new_battery_local_compliant_insertion", "task_object")
    require(contract["task"]["insertion_axis"] == "world_+X_for_current_anafi_stage_object", "axis")
    require(
        contract["task"]["start_geometry"]["battery_center_standoff_from_nominal_bay_center_m"]
        == 0.16,
        "center_standoff",
    )
    mouth_range = contract["task"]["start_geometry"]["step_29_supported_locked_mouth_gap_observed_mm"]
    require(mouth_range == [26.56, 26.6], "mouth_gap_not_center_standoff")
    require(contract["two_tier_environment"]["required"] is True, "two_tier_required")
    require(contract["observation"]["dimension"] == len(contract["observation"]["fields"]) == 22, "observation_22d")
    require(len(set(contract["observation"]["fields"])) == 22, "observation_unique")
    require(contract["observation"]["truth_isolation"]["simulated_true_bay_pose_as_policy_input"] is False, "no_bay_truth")
    require(contract["observation"]["truth_isolation"]["simulated_true_battery_pose_as_policy_input"] is False, "no_battery_truth")
    action_fields = contract["action"]["fields"]
    require(len(action_fields) == 6, "six_dimensional_action")
    for name, bounds in action_fields.items():
        require(
            isinstance(bounds, list)
            and len(bounds) == 2
            and float(bounds[0]) < float(bounds[1]),
            f"action_bounds_{name}",
        )
    require(contract["lfd"]["closed_loop_required_before_rl_initialization"] is True, "lfd_closed_loop_before_rl")
    require(contract["lfd"]["minimum_unique_accepted_decisions"] >= 10000, "lfd_minimum_decisions")
    split = contract["lfd"]["condition_level_split"]
    require(split == {"training_conditions": 128, "validation_conditions": 32, "sealed_lfd_test_conditions": 40}, "lfd_condition_split")
    require(contract["reinforcement_learning"]["primary_algorithm"] == "Soft Actor-Critic", "sac_algorithm")
    require(set(contract["reinforcement_learning"]["arms"]) == {"scratch_safe_residual_sac", "lfd_initialized_safe_residual_sac"}, "two_rl_arms")
    require(len(contract["reinforcement_learning"]["fairness"]) >= 6, "rl_fairness")
    require(contract["reinforcement_learning"]["specification"]["training_seed_count_per_arm"] == 5, "five_training_seeds")
    require(contract["traditional_safety_shield"]["learning_can_bypass_shield"] is False, "shield_non_bypass")
    require(contract["traditional_safety_shield"]["axial_force_max_safe_n"] == 30.0, "force_limit_30n")
    require(contract["traditional_safety_shield"]["shield_intervention_logged_each_decision"] is True, "shield_logging")
    forbidden = contract["data_isolation"]["permanently_forbidden_for_training_tuning_or_reward_design"]
    require(any("Step-25" in item for item in forbidden), "step25_forbidden")
    require(any("Step-28.9" in item for item in forbidden), "step28_9_forbidden")
    require(any("Step-29" in item for item in forbidden), "step29_forbidden")
    require(len(contract["formal_comparison_arms"]) == 4, "four_formal_arms")
    require(len(contract["required_ablations"]) >= 6, "required_ablations")
    require(contract["step_30_acceptance_gates"]["absolute_zero_unsafe_in_all_formal_full_isaac_runs"] is True, "zero_unsafe_gate")
    require(contract["step_30_acceptance_gates"]["main_method_full_isaac_supported_success_min"] == "30_of_32", "main_success_gate")
    require(contract["step_30_acceptance_gates"]["main_method_fault_precontact_safe_rejection"] == "8_of_8", "fault_gate")
    require(contract["step_30_1_completion"]["training_started"] is False, "training_not_started")
    require(contract["step_30_1_completion"]["new_demonstrations_collected"] is False, "new_data_not_opened")
    require(contract["step_30_1_completion"]["controller_modified"] is False, "controller_unchanged")
    require(contract["step_30_1_completion"]["video_created"] is False, "video_not_created")

    require(environment["schema"] == "step_30_1_environment_audit_v1", "environment_schema")
    require(environment["accepted"] is True, "environment_accepted")
    require(environment["modules"]["torch"] is True, "torch_present")
    require(environment["modules"]["gymnasium"] is True, "gymnasium_present")
    require(environment["feasibility_decision"]["two_tier_environment_required"] is True, "environment_two_tier")
    require(environment["feasibility_decision"]["full_swap_per_training_episode_allowed"] is False, "no_full_swap_training_episode")
    require(environment["step_29_runtime_evidence"]["supported_run_count"] == 160, "runtime_160_support_runs")
    require(environment["step_29_runtime_evidence"]["median_full_swap_elapsed_s"] > 90.0, "runtime_too_slow_for_sac")
    require(environment["controller"]["sha256"] == sha256(ROOT / environment["controller"]["path"]), "controller_hash")
    runtime_path = ROOT / environment["step_29_runtime_evidence"]["path"]
    require(environment["step_29_runtime_evidence"]["sha256"] == sha256(runtime_path), "runtime_hash")

    for token in (
        "毕业论文AI核心仿真总步骤",
        "LfD初始化",
        "Soft Actor-Critic",
        "26.56–26.60 mm",
        "两层训练环境",
        "步骤25测试/确认数据、步骤28.9和步骤29正式条件",
        "30.9",
        "用户检查",
    ):
        require(token in definition, f"definition_token_{token}")

    required_outputs = contract["step_30_1_completion"]["required_outputs"]
    for relative in required_outputs:
        if relative.endswith("step_30_1_contract_evaluation.json"):
            continue
        require((ROOT / relative).is_file(), f"required_output_{relative}")

    result = {
        "schema": "step_30_1_contract_evaluation_v1",
        "date": "2026-08-20",
        "result": "PASS",
        "accepted": True,
        "check_count": len(checks),
        "checks": checks,
        "contract": {
            "path": str(args.contract.relative_to(ROOT)),
            "sha256": sha256(args.contract),
        },
        "environment_audit": {
            "path": str(args.environment_audit.relative_to(ROOT)),
            "sha256": sha256(args.environment_audit),
        },
        "definition": {
            "path": str(args.definition.relative_to(ROOT)),
            "sha256": sha256(args.definition),
        },
        "training_started": False,
        "new_demonstrations_collected": False,
        "next_stop": "user_review_before_step_30_2",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_1_CONTRACT_EVALUATION: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
