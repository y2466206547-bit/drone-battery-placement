#!/usr/bin/env python3
"""Preflight audit for the frozen Step31.4 five-seed formal protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_4_formal_protocol.json"
OUTPUT = RESULTS / "step_31_4_formal_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 protocol audit already exists")
    protocol = json.loads(PROTOCOL.read_text())
    runner = (ROOT / "tools/run_step_31_4_formal_training.py").read_text()
    evaluator = (ROOT / "tools/evaluate_step_31_4_formal_training.py").read_text()
    analyzer = (ROOT / "tools/analyze_step_31_4_formal_training.py").read_text()
    bounded = json.loads((RESULTS / "step_31_3_bounded_protocol.json").read_text())
    selected = json.loads((RESULTS / "step_31_3_bounded_analysis.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", protocol["schema"] == "step_31_4_formal_protocol_v1")
    check("frozen_status", protocol["status"] == "frozen_before_step31_4_formal_gradient_update")
    auth = protocol["authorization"]
    check("step31_3_confirmed", auth["step31_3_user_confirmed"] is True)
    check("formal_authorized", auth["step31_4_formal_training_authorized"] is True)
    check("sealed_not_authorized", auth["step31_5_one_shot_sealed_authorized"] is False)
    check("isaac_gui_video_not_authorized", auth["full_isaac_gui_video_authorized"] is False)
    origin = protocol["configuration_origin"]
    check("origin_selected", origin["selected_in_step31_3"] is True and origin["selected_candidate_id"] == selected["selected_candidate_id"] == "demo_fraction_050")
    check("origin_direction_pass", selected["directional_gate_pass"] is True)
    check("no_formal_search", origin["no_hyperparameter_search_in_step31_4"] is True)
    check("origin_analysis_hash", sha256(ROOT / origin["step31_3_analysis"]["path"]) == origin["step31_3_analysis"]["sha256"])
    check("origin_manifest_hash", sha256(ROOT / origin["step31_3_result_manifest"]["path"]) == origin["step31_3_result_manifest"]["sha256"])
    candidates = protocol["candidates"]
    check("one_candidate", len(candidates) == 1 and candidates[0]["candidate_id"] == "demo_fraction_050")
    check("fraction_050", candidates[0]["demonstration_fraction"] == 0.5)
    check("both_mechanisms_enabled", candidates[0]["use_q_filter"] is True and candidates[0]["use_demo_critic_replay"] is True)
    check("qdr_values_unchanged", protocol["fixed_qdr_values"] == bounded["fixed_qdr_values"])
    seeds = protocol["training_seeds"]
    check("five_seeds_exact", seeds == list(range(31_200_000, 31_200_005)))
    check("five_seeds_unique", len(set(seeds)) == 5)
    check("formal_namespace", all(31_200_000 <= seed <= 31_299_999 for seed in seeds))
    initializers = protocol["lfd_initializers"]
    check("five_initializers", len(initializers) == 5)
    check("initializer_mapping", [(row["training_seed"], row["member_index"]) for row in initializers] == list(zip(seeds, range(5))))
    check("initializer_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in initializers))
    streams = protocol["training_condition_streams"]
    check("five_streams", set(streams) == {str(seed) for seed in seeds})
    starts = [int(streams[str(seed)]["seed_start"]) for seed in seeds]
    check("stream_starts_exact", starts == [31_210_000, 31_220_000, 31_230_000, 31_240_000, 31_250_000])
    check("stream_namespace", all(31_200_000 <= value <= 31_299_999 for value in starts))
    check("streams_nonoverlap", all(starts[index] + int(streams[str(seeds[index])]["condition_count"]) <= starts[index + 1] for index in range(4)))
    check("streams_private", all(row["formal_seed_private_stream"] is True for row in streams.values()))
    warm = protocol["critic_warmstart"]
    check("warmstart_unchanged", warm == bounded["critic_warmstart"])
    check("train_hash", sha256(ROOT / warm["train_demonstrations_path"]) == warm["train_sha256"])
    check("validation_hash", sha256(ROOT / warm["validation_demonstrations_path"]) == warm["validation_sha256"])
    check("warmstart_bounds", warm["minimum_updates"] == 500 and warm["maximum_updates"] == 2_000)
    check("warmstart_selection", warm["selection"] == "minimum_fixed_sample_validation_mean_twin_bellman_loss")
    exploration = protocol["behavior_preserving_exploration"]
    check("exploration_unchanged", exploration == bounded["behavior_preserving_exploration"])
    check("no_random_phase", exploration["fully_random_action_phase"] is False)
    check("initial_std_point_one", exploration["initial_normalized_action_std"] == 0.10)
    online = protocol["online_training"]
    check("five_runs_80k", online["run_count"] == 5 and online["environment_steps_per_run"] == 80_000)
    check("total_400k", online["environment_steps_total"] == 400_000)
    check("evaluation_schedule", online["evaluation_steps"] == [5_000, 10_000, 20_000, 30_000, 40_000, 60_000, 80_000])
    for key in ["replay_capacity", "batch_size", "discount", "target_smoothing_tau", "learning_rate", "target_entropy", "gradient_norm_clip", "update_every_environment_steps", "gradient_steps_per_update", "update_log_window", "torch_cpu_threads", "device"]:
        check(f"online_{key}_unchanged", online[key] == bounded["online_training"][key])
    check("normalization_hash", sha256(ROOT / protocol["normalization"]["path"]) == protocol["normalization"]["sha256"])
    check("calibration_hash", sha256(ROOT / protocol["calibration"]["path"]) == protocol["calibration"]["sha256"])
    check("safety_unchanged", protocol["safety_supervision"] == bounded["safety_supervision"])
    check("shield_final", protocol["safety_supervision"]["traditional_environment_shield_final_authority"] is True)
    check("development_conditions_unchanged", protocol["development_conditions"] == bounded["development_conditions"] and len(protocol["development_conditions"]) == 32)
    check("development_faults_unchanged", protocol["development_faults"] == bounded["development_faults"] and len(protocol["development_faults"]) == 8)
    boundary = protocol["selection_set_boundary"]
    check("selection_source", boundary["source"] == "unchanged_step31_3_frozen_development_conditions_and_faults")
    check("bounded_protocol_hash", boundary["step31_3_protocol_sha256"] == sha256(RESULTS / "step_31_3_bounded_protocol.json"))
    check("sealed_not_generated", boundary["new_step31_5_sealed_not_generated_or_opened"] is True)
    checkpoint = protocol["checkpoint_selection"]
    check("checkpoint_unchanged", checkpoint == bounded["checkpoint_selection"])
    check("zero_step_forbidden", checkpoint["zero_step_checkpoint_allowed"] is False)
    readiness = protocol["formal_readiness_gate"]
    check("gate_all_five", readiness["all_five_selected_eligible"] is True)
    check("gate_success", readiness["each_success_at_least_31_of_32"] is True)
    check("gate_authority", readiness["each_authority_at_least_0p95"] is True)
    check("gate_faults", readiness["each_development_faults_8_of_8_and_zero_unsafe"] is True)
    check("gate_median_ten_percent", readiness["median_seed_paired_decision_reduction_fraction_minimum"] == 0.10)
    check("gate_min_positive", readiness["minimum_seed_paired_decision_reduction_fraction_strictly_greater_than"] == 0.0)
    check("gate_failure_freezes", "stop_before_step31_5_without_retuning" in readiness["if_fail"])
    permissions = protocol["data_permissions"]
    check("gradient_sources_exact", permissions["train_gradient_data"] == ["step30_train_demonstrations", "new_step31_4_formal_online_streams"])
    check("selection_sources_exact", permissions["selection_only"] == ["step30_validation_demonstrations", "frozen_step31_3_development_conditions"])
    check("five_forbidden_groups", len(permissions["forbidden"]) == 5)
    check("future_sealed_forbidden", "future_step31_5_one_shot_sealed" in permissions["forbidden"])
    check("all_source_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["frozen_sources"]))
    check("previous_contract_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["previous_contracts"]))
    execution = protocol["execution_boundary"]
    check("execution_sealed_false", execution["old_or_future_sealed_access"] is False and execution["step31_5"] is False)
    check("execution_isaac_gui_video_false", execution["full_isaac"] is False and execution["gui"] is False and execution["video"] is False)
    check("runner_refuses_overwrite", "Refusing to overwrite Step31.4 formal outputs" in runner)
    check("runner_exact_seed_assertion", "list(range(31_200_000, 31_200_005))" in runner)
    check("runner_full_budget_assertion", "!= 80_000" in runner)
    check("runner_reuses_frozen_engine", "run_step_31_3_bounded_development as engine" in runner)
    check("evaluator_no_sealed_path", "sealed_lfd_test" not in evaluator)
    check("analyzer_no_training_import", "import torch" not in analyzer)
    check("analyzer_claim_boundary", "not_H31_A_to_H31_E_sealed_confirmation" in analyzer)
    check("outputs_absent_before_run", not any(path.exists() for path in [RESULTS / "step_31_4_formal_training.json", RESULTS / "step_31_4_formal_models", RESULTS / "step_31_4_formal_evaluation.json", RESULTS / "step_31_4_formal_analysis.json"]))
    check("next_gate", protocol["next_gate"] == "user_review_after_formal_training_before_step31_5_one_shot_sealed")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4_formal_protocol_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks, "protocol_sha256": sha256(PROTOCOL),
        "formal_training_authorized_after_pass": True, "step31_5_or_isaac_authorized": False,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4_FORMAL_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
