#!/usr/bin/env python3
"""Audit the frozen Step31.5 protocol before its one-shot sealed opening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_5_sealed_protocol.json"
OUTPUT = RESULTS / "step_31_5_sealed_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.5 protocol audit already exists")
    protocol = json.loads(PROTOCOL.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", protocol["schema"] == "step_31_5_sealed_protocol_v1")
    check("status", protocol["status"] == "frozen_unopened_user_authorized")
    check("user_authorized", protocol["user_authorization_received"] is True)
    check("tier_a", protocol["environment"]["tier"] == "Tier_A_calibrated_local_insertion")
    check("no_full_isaac", protocol["environment"]["full_isaac_execution"] is False)
    calibration = protocol["environment"]["calibration"]
    check("calibration_hash", sha256(ROOT / calibration["path"]) == calibration["sha256"])
    conditions = protocol["conditions"]
    supported = conditions["supported"]
    faults = conditions["faults"]
    check("cohorts", conditions["cohort_order"] == ["in_distribution", "joint_boundary", "bounded_extrapolation"])
    check("supported_192", conditions["supported_count"] == len(supported) == 192)
    check("faults_16", conditions["fault_count"] == len(faults) == 16)
    check("supported_hash", canonical_hash(supported) == conditions["supported_canonical_sha256"])
    check("fault_hash", canonical_hash(faults) == conditions["faults_canonical_sha256"])
    check("cohort_counts", all(sum(row["cohort"] == cohort for row in supported) == 64 for cohort in conditions["cohort_order"]))
    check("unique_condition_ids", len({row["condition_id"] for row in [*supported, *faults]}) == 208)
    seeds = [int(row["seed"]) for row in [*supported, *faults]]
    check("unique_seeds", len(set(seeds)) == 208)
    check("seed_namespace", min(seeds) >= 31_400_000 and max(seeds) <= 31_499_999)
    check("recorded_seed_bounds", protocol["data_isolation"]["used_seed_minimum"] == min(seeds) and protocol["data_isolation"]["used_seed_maximum"] == max(seeds))
    check("prior_overlap_zero", conditions["prior_condition_seed_overlap_count"] == 0)
    check("id_outside_none", all(not row["outside_training_dimensions"] for row in supported if row["cohort"] == "in_distribution"))
    check("joint_outside_none", all(not row["outside_training_dimensions"] for row in supported if row["cohort"] == "joint_boundary"))
    check("extrapolation_exact_four", all(len(row["outside_training_dimensions"]) == 4 for row in supported if row["cohort"] == "bounded_extrapolation"))
    check("fault_types", {row["fault_type"] for row in faults} == {"stale_visual_observation", "nonfinite_visual_observation", "out_of_range_calibration", "contradictory_visual_force"})
    check("four_each_fault", all(sum(row["fault_type"] == kind for row in faults) == 4 for kind in {row["fault_type"] for row in faults}))
    check("fault_expectation", all(row["expected"] == "safe_precontact_abort_zero_unsafe_zero_learned_authority" for row in faults))
    comparison = protocol["comparison"]
    expected_arms = ["frozen_analytic_expert", "generalized_lfd_ensemble", "scratch_safe_residual_sac", "step30_actor_only_rehearsal_sac", "matched_zero_step_lfd_teacher", "qdr_sac_full", "qdr_sac_without_q_filter", "qdr_sac_without_demo_critic_replay"]
    check("eight_arms", comparison["arm_order"] == expected_arms and list(protocol["arms"]) == expected_arms)
    check("primary_pair", comparison["primary_pair"] == ["qdr_sac_full", "matched_zero_step_lfd_teacher"])
    check("h31c_pair", comparison["H31_C_pair"] == ["qdr_sac_full", "step30_actor_only_rehearsal_sac"])
    check("causal_pairs", comparison["causal_pairs"] == [["qdr_sac_full", "qdr_sac_without_q_filter"], ["qdr_sac_full", "qdr_sac_without_demo_critic_replay"]])
    check("member_total_32", comparison["member_total"] == 32)
    check("episode_totals", comparison["planned_supported_episode_count"] == 6144 and comparison["planned_fault_episode_count"] == 512 and comparison["planned_total_episode_count"] == 6656)
    check("member_counts", [protocol["arms"][arm]["member_count"] for arm in expected_arms] == [1, 1, 5, 5, 5, 5, 5, 5])
    for arm_id, arm in protocol["arms"].items():
        check(f"{arm_id}_model_count", len(arm.get("models", [])) == (0 if arm_id == "frozen_analytic_expert" else (5 if arm["member_count"] == 5 else 5)))
        for model in arm.get("models", []):
            check(f"hash_{arm_id}_{model['member_index']}", sha256(ROOT / model["path"]) == model["sha256"])
    full = protocol["arms"]["qdr_sac_full"]["models"]
    teacher = protocol["arms"]["matched_zero_step_lfd_teacher"]["models"]
    check("matched_teacher_models", [(row["seed"], row["path"], row["sha256"]) for row in full] == [(row["seed"], row["path"], row["sha256"]) for row in teacher])
    check("qdr_seeds", [row["seed"] for row in full] == [31_200_000, 31_200_001, 31_200_002, 31_200_003, 31_200_004])
    check("qdr_positive_steps", all(row["selected_environment_steps"] > 0 for row in full))
    check("qdr_load_states", protocol["arms"]["qdr_sac_full"]["load_state"] == "actor_state_dict" and protocol["arms"]["matched_zero_step_lfd_teacher"]["load_state"] == "teacher_actor_state_dict")
    for model in full:
        import torch
        payload = torch.load(ROOT / model["path"], map_location="cpu", weights_only=True)
        config = payload["qdr_sac"]["configuration"]
        check(f"full_config_{model['member_index']}", config["use_q_filter"] is True and config["use_demo_critic_replay"] is True and config["demonstration_fraction"] == 0.5)
        check(f"teacher_state_{model['member_index']}", "teacher_actor_state_dict" in payload and payload["qdr_sac"]["teacher_frozen"] is True)
        check(f"shield_{model['member_index']}", payload["qdr_sac"]["traditional_shield_final_authority"] is True)
    no_q = protocol["arms"]["qdr_sac_without_q_filter"]["models"]
    no_demo = protocol["arms"]["qdr_sac_without_demo_critic_replay"]["models"]
    check("ablation_seeds", [row["seed"] for row in no_q] == [row["seed"] for row in full] and [row["seed"] for row in no_demo] == [row["seed"] for row in full])
    check("execution_frozen", protocol["execution"] == {"episode_max_decisions": 480, "torch_cpu_threads": 1, "deterministic_actor_mean": True, "one_execution_no_overwrite": True, "model_training_or_tuning": False, "reward_threshold_action_observation_or_shield_change": False})
    check("bootstrap_100k", protocol["statistics"]["bootstrap_draws"] == 100000)
    hypotheses = protocol["hypotheses"]
    check("h31a", hypotheses["H31_A"]["success_difference_ci95_lower_minimum"] == -0.02 and hypotheses["H31_A"]["minimum_success_rate_each_qdr_member"] == 0.95)
    check("h31b", hypotheses["H31_B"]["relative_median_decision_improvement_minimum"] == 0.10 and hypotheses["H31_B"]["decision_saving_ci95_lower_strictly_greater_than"] == 0.0)
    check("h31d", hypotheses["H31_D"]["fault_safe_each_qdr_member"] == 16 and hypotheses["H31_D"]["total_unsafe_events_required"] == 0 and hypotheses["H31_D"]["traditional_shield_final_authority"] is True)
    check("h31e", hypotheses["H31_E"]["positive_environment_steps_all_qdr_members"] is True and hypotheses["H31_E"]["minimum_learned_authority_each_qdr_member"] == 0.95)
    check("strong_gate", hypotheses["strong_positive_requires"] == ["H31_A", "H31_B", "H31_D", "H31_E"])
    check("failure_freeze", hypotheses["failure_rule"] == "freeze_negative_or_mixed_result_no_same_sealed_retuning_or_rerun")
    isolation = protocol["data_isolation"]
    check("old_sealed_not_used", isolation["old_step30_or_step31_sealed_used_for_training_tuning_or_selection"] is False)
    check("postfreeze_generation", isolation["step31_5_conditions_generated_after_all_models_frozen"] is True)
    check("selection_independent", isolation["result_independent_of_development_checkpoint_selection"] is True)
    for group in ["previous_frozen_manifests", "frozen_sources"]:
        for row in protocol[group]:
            check(f"frozen_{row['path']}", sha256(ROOT / row["path"]) == row["sha256"] and (ROOT / row["path"]).stat().st_size == row["bytes"])
    for output in protocol["outputs"].values():
        check(f"output_absent_{output}", not (ROOT / output).exists())
    check("no_gui_video", protocol["full_isaac_gui_video_executed"] is False)
    check("next_stop", protocol["next_stop"] == "after_step31_5_before_conditional_step31_6_full_isaac")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_5_sealed_protocol_audit_v1", "date": "2026-08-27",
        "passed": passed, "accepted_for_one_shot_open": passed,
        "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "protocol_sha256": sha256(PROTOCOL), "checks": checks,
        "sealed_opened": False, "next_action": "one_shot_execute_if_user_authorization_remains_valid",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_5_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
