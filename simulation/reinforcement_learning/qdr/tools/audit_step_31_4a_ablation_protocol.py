#!/usr/bin/env python3
"""Preflight audit for the Step31.4-A matched causal ablation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_4a_ablation_protocol.json"
OUTPUT = RESULTS / "step_31_4a_ablation_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A protocol audit already exists")
    protocol = json.loads(PROTOCOL.read_text())
    formal = json.loads((RESULTS / "step_31_4_formal_protocol.json").read_text())
    contract = json.loads((RESULTS / "step_31_1_ai_method_contract.json").read_text())
    runner = (ROOT / "tools/run_step_31_4a_formal_ablations.py").read_text()
    evaluator = (ROOT / "tools/evaluate_step_31_4a_formal_ablations.py").read_text()
    analyzer = (ROOT / "tools/analyze_step_31_4a_formal_ablations.py").read_text()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", protocol["schema"] == "step_31_4a_formal_ablation_protocol_v1")
    check("frozen_status", protocol["status"] == "frozen_before_any_step31_4a_ablation_gradient_update")
    auth = protocol["authorization"]
    check("step31_4_complete", auth["step31_4_complete"] is True)
    check("ablation_authorized", auth["step31_4a_user_authorized"] is True)
    check("sealed_not_authorized", auth["step31_5_one_shot_sealed_authorized"] is False)
    check("isaac_not_authorized", auth["full_isaac_gui_video_authorized"] is False)
    check("contract_requires_ablations", contract["innovation_boundary"]["must_include_causal_ablations"] is True)
    check("contract_names_both", all(name in contract["comparison_arms"] for name in ["qdr_sac_without_q_filter", "qdr_sac_without_demo_critic_replay"]))
    design = protocol["causal_ablation_design"]
    check("matched_design", design["single_factor_matched_seeds_initializers_streams_budget_and_selection"] is True)
    check("no_search", design["no_hyperparameter_search"] is True)
    check("freeze_negative", design["all_results_frozen_even_if_negative"] is True)
    candidates = protocol["candidates"]
    check("two_ablations", [row["candidate_id"] for row in candidates] == ["without_q_filter", "without_demo_critic_replay"])
    check("fraction_fixed", all(row["demonstration_fraction"] == 0.5 for row in candidates))
    check("single_factor_qfilter", candidates[0]["use_q_filter"] is False and candidates[0]["use_demo_critic_replay"] is True)
    check("single_factor_demo_critic", candidates[1]["use_q_filter"] is True and candidates[1]["use_demo_critic_replay"] is False)
    check("fixed_values", protocol["fixed_qdr_values"] == formal["fixed_qdr_values"])
    check("same_seeds", protocol["training_seeds"] == formal["training_seeds"] == list(range(31_200_000, 31_200_005)))
    check("same_initializers", protocol["lfd_initializers"] == formal["lfd_initializers"])
    check("initializer_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["lfd_initializers"]))
    check("same_streams", protocol["training_condition_streams"] == formal["training_condition_streams"])
    warm = protocol["critic_warmstart"]
    check("warm_numbers", all(warm[key] == formal["critic_warmstart"][key] for key in formal["critic_warmstart"]))
    check("warm_qfilter_executes", warm["arm_semantics"]["without_q_filter"].startswith("executed"))
    check("warm_no_demo_zero", warm["arm_semantics"]["without_demo_critic_replay"].startswith("disabled_zero"))
    check("train_hash", sha256(ROOT / warm["train_demonstrations_path"]) == warm["train_sha256"])
    check("validation_hash", sha256(ROOT / warm["validation_demonstrations_path"]) == warm["validation_sha256"])
    check("same_exploration", protocol["behavior_preserving_exploration"] == formal["behavior_preserving_exploration"])
    online = protocol["online_training"]
    check("ten_runs", online["run_count"] == 10)
    check("each_80k", online["environment_steps_per_run"] == 80_000)
    check("total_800k", online["environment_steps_total"] == 800_000)
    check("same_evaluations", online["evaluation_steps"] == formal["online_training"]["evaluation_steps"])
    for key in ["replay_capacity", "batch_size", "discount", "target_smoothing_tau", "learning_rate", "target_entropy", "gradient_norm_clip", "update_every_environment_steps", "gradient_steps_per_update", "update_log_window", "torch_cpu_threads", "device"]:
        check(f"online_{key}", online[key] == formal["online_training"][key])
    check("normalization", protocol["normalization"] == formal["normalization"] and sha256(ROOT / protocol["normalization"]["path"]) == protocol["normalization"]["sha256"])
    check("calibration", protocol["calibration"] == formal["calibration"] and sha256(ROOT / protocol["calibration"]["path"]) == protocol["calibration"]["sha256"])
    check("same_safety", protocol["safety_supervision"] == formal["safety_supervision"])
    check("shield_final", protocol["safety_supervision"]["traditional_environment_shield_final_authority"] is True)
    check("same_development", protocol["development_conditions"] == formal["development_conditions"] and len(protocol["development_conditions"]) == 32)
    check("same_faults", protocol["development_faults"] == formal["development_faults"] and len(protocol["development_faults"]) == 8)
    check("same_selection", protocol["checkpoint_selection"] == formal["checkpoint_selection"])
    gate = protocol["ablation_freeze_gate"]
    check("gate_ten", gate["ten_positive_step_models_required"] is True)
    check("gate_reproduction", gate["independent_reproduction_required"] is True)
    check("gate_faults", gate["each_development_faults_8_of_8_required"] is True)
    check("gate_unsafe", gate["total_unsafe_zero_required"] is True)
    check("no_superiority_gate", gate["success_or_efficiency_superiority_not_required_for_ablation"] is True)
    check("no_retraining", gate["no_retraining_or_rule_change_after_results"] is True)
    permissions = protocol["data_permissions"]
    check("gradient_sources", len(permissions["train_gradient_data"]) == 2)
    check("selection_sources", len(permissions["selection_only"]) == 2)
    check("five_forbidden", len(permissions["forbidden"]) == 5)
    check("future_sealed_forbidden", "future_step31_5_one_shot_sealed" in permissions["forbidden"])
    check("source_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["frozen_sources"]))
    check("contract_hashes", all(sha256(ROOT / row["path"]) == row["sha256"] for row in protocol["previous_contracts"]))
    boundary = protocol["execution_boundary"]
    check("sealed_false", boundary["step31_5_generated_or_opened"] is False and boundary["old_sealed_access"] is False)
    check("isaac_gui_video_false", boundary["full_isaac"] is False and boundary["gui"] is False and boundary["video"] is False)
    check("runner_refuses_overwrite", "Refusing to overwrite Step31.4-A ablation outputs" in runner)
    check("runner_conditional_warmstart", "if config.use_demo_critic_replay" in runner)
    check("runner_zero_warmstart", "best_warmstart_update = 0" in runner)
    check("runner_same_condition_label", '"step31_qdr_shared"' in runner)
    check("runner_no_random_action", "rng.uniform(ACTION_LOW" not in runner)
    check("evaluator_switch_checks", "warmstart_semantics" in evaluator and "use_demo_critic_replay" in evaluator)
    check("evaluator_no_sealed", "sealed_lfd_test" not in evaluator)
    check("analyzer_matched_full", "full_minus_ablation_reduction_fraction" in analyzer)
    check("analyzer_no_torch", "import torch" not in analyzer)
    check("outputs_absent", not any(path.exists() for path in [RESULTS / "step_31_4a_ablation_training.json", RESULTS / "step_31_4a_ablation_models", RESULTS / "step_31_4a_ablation_evaluation.json", RESULTS / "step_31_4a_ablation_analysis.json"]))
    check("next_gate", protocol["next_gate"] == "user_review_after_causal_ablations_before_step31_5_one_shot_sealed")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4a_ablation_protocol_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "protocol_sha256": sha256(PROTOCOL),
        "ablation_training_authorized_after_pass": True, "step31_5_or_isaac_authorized": False,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4A_ABLATION_PROTOCOL_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
