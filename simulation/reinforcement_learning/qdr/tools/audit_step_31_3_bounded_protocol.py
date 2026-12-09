#!/usr/bin/env python3
"""Preflight audit for the frozen Step31.3 two-by-two training protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_3_bounded_protocol.json"
OUTPUT = RESULTS / "step_31_3_bounded_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 protocol audit already exists")
    protocol = json.loads(PROTOCOL.read_text())
    runner = (ROOT / "tools/run_step_31_3_bounded_development.py").read_text()
    evaluator = (ROOT / "tools/evaluate_step_31_3_bounded_development.py").read_text()
    analyzer = (ROOT / "tools/analyze_step_31_3_bounded_development.py").read_text()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", protocol["schema"] == "step_31_3_bounded_development_protocol_v1")
    check("frozen_status", protocol["status"] == "frozen_before_any_step31_real_data_gradient_update")
    authorization = protocol["authorization"]
    check("step31_1_confirmed", authorization["step31_1_user_confirmed"] is True)
    check("step31_2_confirmed", authorization["step31_2_user_confirmed"] is True)
    check("bounded_authorized", authorization["step31_3_bounded_training_authorized"] is True)
    check("formal_not_authorized", authorization["step31_4_formal_training_authorized"] is False)
    check("isaac_not_authorized", authorization["tier_a_sealed_or_isaac_authorized"] is False)
    candidates = protocol["candidates"]
    check("two_candidates", len(candidates) == 2)
    check("candidate_ids", [row["candidate_id"] for row in candidates] == ["demo_fraction_025", "demo_fraction_050"])
    check("candidate_values", [row["demonstration_fraction"] for row in candidates] == [0.25, 0.5])
    check("q_filter_both", all(row["use_q_filter"] is True for row in candidates))
    check("demo_critic_both", all(row["use_demo_critic_replay"] is True for row in candidates))
    search = protocol["search_space"]
    check("only_fraction_varied", search["only_varied_parameter"] == "demonstration_fraction")
    check("candidate_max_two", search["candidate_count_maximum"] == 2)
    check("two_seeds_per_candidate", search["training_seeds_per_candidate"] == 2)
    check("no_search_expansion", search["no_candidate_addition_after_results"] is True)
    fixed = protocol["fixed_qdr_values"]
    check("anchor_scale", fixed["anchor_scale"] == 2.5)
    check("anchor_cap", fixed["maximum_anchor_coefficient"] == 100.0)
    check("q_margin", fixed["q_filter_margin"] == 0.0)
    check("q_epsilon", fixed["q_scale_epsilon"] == 1e-6)
    seeds = protocol["training_seeds"]
    check("training_seeds_exact", seeds == [31_100_000, 31_100_001])
    check("training_seeds_unique", len(set(seeds)) == 2)
    check("training_seeds_in_tuning_namespace", all(31_100_000 <= seed <= 31_199_999 for seed in seeds))
    streams = protocol["training_condition_streams"]
    check("two_streams", set(streams) == {str(seed) for seed in seeds})
    check("streams_in_tuning_namespace", all(31_100_000 <= int(row["seed_start"]) <= 31_199_999 for row in streams.values()))
    check("streams_shared", all(row["shared_identically_across_both_candidates"] is True for row in streams.values()))
    check("streams_nonoverlap", streams["31100000"]["seed_start"] + streams["31100000"]["condition_count"] <= streams["31100001"]["seed_start"])
    check("two_initializers", len(protocol["lfd_initializers"]) == 2)
    check("initializer_mapping", [(row["training_seed"], row["member_index"]) for row in protocol["lfd_initializers"]] == [(31_100_000, 0), (31_100_001, 1)])
    check("initializer_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["lfd_initializers"]))
    warmstart = protocol["critic_warmstart"]
    check("train_path_exact", warmstart["train_demonstrations_path"] == "results/step_30_2_expert_demonstrations/train.npz")
    check("validation_path_exact", warmstart["validation_demonstrations_path"] == "results/step_30_2_expert_demonstrations/validation.npz")
    check("train_hash_exact", sha256(ROOT / warmstart["train_demonstrations_path"]) == warmstart["train_sha256"])
    check("validation_hash_exact", sha256(ROOT / warmstart["validation_demonstrations_path"]) == warmstart["validation_sha256"])
    check("warmstart_bounds", warmstart["minimum_updates"] == 500 and warmstart["maximum_updates"] == 2_000)
    check("warmstart_validation_interval", warmstart["validation_every_updates"] == 250)
    check("warmstart_patience", warmstart["early_stop_patience_evaluations"] == 4)
    check("warmstart_validation_batch", warmstart["validation_batch_size"] == 2_048)
    check("warmstart_restore_best", warmstart["restore_best_critics_targets_and_optimizer"] is True)
    check("warmstart_actor_false", warmstart["actor_or_teacher_updated"] is False)
    exploration = protocol["behavior_preserving_exploration"]
    check("no_random_phase", exploration["fully_random_action_phase"] is False)
    check("logstd_point_one", exploration["initial_normalized_action_std"] == 0.10)
    check("learning_starts_256", exploration["learning_starts_after_replay_rows"] == 256)
    online = protocol["online_training"]
    check("four_runs_40k", online["run_count"] == 4 and online["environment_steps_per_run"] == 40_000)
    check("total_160k", online["environment_steps_total"] == 160_000)
    check("batch_256", online["batch_size"] == 256)
    check("standard_sac_numbers", online["discount"] == 0.99 and online["target_smoothing_tau"] == 0.005 and online["learning_rate"] == 0.0003 and online["target_entropy"] == -6.0)
    check("update_every_two", online["update_every_environment_steps"] == 2 and online["gradient_steps_per_update"] == 1)
    check("five_nonzero_evaluations", online["evaluation_steps"] == [5_000, 10_000, 20_000, 30_000, 40_000])
    check("cpu_only", online["device"] == "cpu" and online["torch_cpu_threads"] == 1)
    development = protocol["development_conditions"]
    faults = protocol["development_faults"]
    check("development_32", len(development) == 32)
    check("development_fresh_namespace", [row["seed"] for row in development] == list(range(31_300_000, 31_300_032)))
    check("faults_8", len(faults) == 8)
    check("faults_fresh_namespace", [row["seed"] for row in faults] == list(range(31_300_100, 31_300_108)))
    check("four_fault_types_twice", sorted(row["fault_type"] for row in faults) == sorted(["stale_visual_observation", "nonfinite_visual_observation", "out_of_range_calibration", "contradictory_visual_force"] * 2))
    check("shield_final", protocol["safety_supervision"]["traditional_environment_shield_final_authority"] is True)
    check("interfaces_unchanged", protocol["safety_supervision"]["action_reward_observation_interfaces_unchanged"] is True)
    checkpoint = protocol["checkpoint_selection"]
    check("zero_step_forbidden", checkpoint["zero_step_checkpoint_allowed"] is False)
    check("checkpoint_31_success", "success_at_least_31_of_32" in checkpoint["eligibility_first"])
    check("checkpoint_95_authority", "learned_authority_at_least_0p95" in checkpoint["eligibility_first"])
    gate = protocol["candidate_selection"]["directional_gate"]
    check("direction_median_five_percent", gate["median_seed_paired_decision_reduction_fraction_minimum"] == 0.05)
    check("direction_each_positive", gate["minimum_seed_paired_decision_reduction_fraction_strictly_greater_than"] == 0.0)
    check("negative_stop_rule", protocol["candidate_selection"]["if_no_candidate_passes"] == "freeze_directional_negative_and_stop_before_step31_4")
    permissions = protocol["data_permissions"]
    check("only_train_gradient_sources", permissions["train_gradient_data"] == ["step30_train_demonstrations", "new_step31_3_online_streams"])
    check("validation_selection_only", "step30_validation_demonstrations" in permissions["selection_only"])
    check("five_forbidden_groups", len(permissions["forbidden"]) == 5)
    check("sealed_forbidden", all(any(token in row for row in permissions["forbidden"]) for token in ["sealed_lfd", "shared_sealed", "formal_expanded", "r1_r2", "step31_5"]))
    check("all_source_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["frozen_sources"]))
    check("previous_contract_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["previous_contracts"]))
    boundary = protocol["execution_boundary"]
    check("no_isaac_gui_video", boundary["full_isaac"] is False and boundary["gui"] is False and boundary["video"] is False)
    check("no_old_sealed", boundary["old_sealed_access"] is False)
    check("no_formal_training", boundary["formal_five_seed_training"] is False)
    check("runner_refuses_overwrite", "Refusing to overwrite Step31.3 bounded outputs" in runner)
    check("runner_no_random_action", "rng.uniform(ACTION_LOW" not in runner)
    check("runner_restores_optimizer", "agent.critic_optimizer.load_state_dict" in runner)
    check("runner_checks_warmstart_actor", "critic warm-start changed actor" in runner)
    check("runner_checkpoint_positive", "agent.checkpoint_payload(seed, environment_step)" in runner)
    check("evaluator_no_sealed", "sealed_lfd_test" not in evaluator)
    check("analyzer_no_training_import", "import torch" not in analyzer)
    check("outputs_absent_before_run", not any(path.exists() for path in [RESULTS / "step_31_3_bounded_training.json", RESULTS / "step_31_3_bounded_models", RESULTS / "step_31_3_bounded_evaluation.json", RESULTS / "step_31_3_bounded_analysis.json"]))

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_3_bounded_protocol_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "protocol_sha256": sha256(PROTOCOL),
        "training_authorized_after_pass": True,
        "sealed_or_formal_authorized": False,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_3_BOUNDED_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
