#!/usr/bin/env python3
"""Static and result audit for Step31.2; imports no Torch and runs no updates."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_2_backend_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.2 backend audit already exists")
    contract = json.loads((RESULTS / "step_31_1_ai_method_contract.json").read_text())
    tests = json.loads((RESULTS / "step_31_2_backend_unit_tests.json").read_text())
    backend_path = ROOT / "steps/step_31_2_qdr_sac.py"
    test_path = ROOT / "tools/test_step_31_2_qdr_sac_backend.py"
    backend = backend_path.read_text()
    test_source = test_path.read_text()
    definition = (RESULTS / "step_31_2_backend_definition.md").read_text()
    tree = ast.parse(backend, filename=str(backend_path))
    classes = {
        node.name for node in tree.body if isinstance(node, ast.ClassDef)
    }
    functions = {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("unit_tests_pass", tests["passed"] is True and tests["passed_count"] == tests["check_count"] == 64)
    check("synthetic_optimizer_steps_only", tests["execution_boundary"]["synthetic_optimizer_steps"] == 3)
    check("formal_training_false", tests["execution_boundary"]["formal_training_executed"] is False)
    check("simulation_false", tests["execution_boundary"]["tier_a_or_isaac_simulation_executed"] is False)
    check("gui_false", tests["execution_boundary"]["gui_opened"] is False)
    check("video_false", tests["execution_boundary"]["video_created"] is False)
    check("checkpoint_not_written", tests["execution_boundary"]["model_checkpoint_written"] is False)
    check("real_train_gradient_updates_zero", tests["real_data_access"]["train_gradient_updates"] == 0)
    check("validation_not_loaded", tests["real_data_access"]["validation_loaded"] is False)
    check("sealed_not_loaded_or_hashed", tests["real_data_access"]["sealed_loaded_or_hashed"] is False)
    check("required_classes", {"QdrSacConfiguration", "TransitionBatch", "DemonstrationTransitions", "QdrSacAgent"}.issubset(classes))
    check("required_functions", {"load_training_demonstrations", "load_validation_demonstrations", "q_filter_mask", "q_filtered_behavior_loss", "concatenate_and_shuffle_batches"}.issubset(functions))
    check("backend_ast_valid", isinstance(tree, ast.Module))
    check("backend_no_simulation_app", "SimulationApp" not in backend)
    check("backend_no_isaac_import", "import omni" not in backend and "import isaac" not in backend)
    check("backend_no_checkpoint_write", "torch.save" not in backend)
    check("production_train_constant", "step_30_2_expert_demonstrations/train.npz" in backend)
    check("production_validation_constant", "step_30_2_expert_demonstrations/validation.npz" in backend)
    check("backend_no_sealed_constant", "sealed_lfd_test" not in backend)
    check("train_hash_frozen", contract["data_feasibility_audit"]["train_rows"] == 40_634 and "df28c9f94f49d1e4d127f40caac6bbd2e8c6e78314bb2e9595e13f77905941bf" in backend)
    check("validation_hash_frozen", contract["data_feasibility_audit"]["validation_rows"] == 10_545 and "02727412a5f542c11edc2a33e7dea941ba97f50904bda23ea91547e5a8969ce1" in backend)
    check("allow_pickle_false", "allow_pickle=False" in backend)
    check("full_transition_keys", all(f'"{key}"' in backend for key in ["observations", "actions", "next_observations", "rewards", "terminated", "truncated", "episode_seeds", "episode_indices", "decision_indices"]))
    check("done_union", "np.logical_or(terminated, truncated)" in backend)
    check("finite_transition_gate", "contains non-finite values" in backend)
    check("binary_done_gate", "dones must be binary" in backend)
    check("action_bound_gate", "demonstration action exceeds frozen action bounds" in backend)
    check("synthetic_namespace_gate", "SYNTHETIC_SEED_MIN <= int(seed) <= SYNTHETIC_SEED_MAX" in backend)
    check("initializer_directory_gate", "step_30_6_lfd_sac_initializers" in backend)
    check("initializer_manifest_hash_gate", "LfD initializer identity does not match Step30.6 freeze" in backend)
    check("teacher_deep_copy", "copy.deepcopy(self.actor)" in backend)
    check("teacher_eval", "self.teacher_actor.eval()" in backend)
    check("teacher_requires_grad_false", "self.teacher_actor.requires_grad_(False)" in backend)
    check("teacher_deterministic_warmstart", "teacher_next_action = self.teacher_actor.deterministic" in backend)
    check("warmstart_updates_critics", "critic_warmstart_step" in backend and "self._update_critics(batch, target_q)" in backend)
    check("warmstart_ablation_reject", "critic warm-start is disabled by this ablation" in backend)
    check("mixed_replay_explicit", "demonstration_batch_size" in backend and "concatenate_and_shuffle_batches" in backend)
    check("conservative_twin_q_teacher", "teacher_q = torch.minimum" in backend)
    check("conservative_twin_q_policy", "current_q = torch.minimum" in backend)
    check("strict_q_filter", "teacher_q > policy_q + float(margin)" in backend)
    check("q_filter_ablation", "if not enabled:" in backend and "torch.ones_like" in backend)
    check("anchor_demo_rows_only", "demo_batch.observations" in backend)
    check("q_scale_normalized", "/ q_scale" in backend)
    check("anchor_coefficient_capped", "maximum_anchor_coefficient" in backend and "torch.clamp" in backend)
    check("separate_sac_anchor_metrics", all(token in backend for token in ["sac_actor_loss", "q_filtered_behavior_loss", "q_filter_gate_fraction", "demonstration_critic_fraction"]))
    check("nonfinite_metric_gate", "QDR-SAC update produced non-finite metrics" in backend)
    check("positive_checkpoint_gate", "QDR-SAC checkpoint must contain nonzero RL experience" in backend)
    check("checkpoint_teacher_state", "teacher_actor_state_dict" in backend)
    check("checkpoint_shield_authority", '"traditional_shield_final_authority": True' in backend)
    check("configuration_has_no_training_defaults", "demonstration_fraction: float" in backend and "anchor_scale: float" in backend and "maximum_anchor_coefficient: float" in backend)
    check("definition_test_values_not_adopted", "不是Step31.3采用超参数" in definition)
    check("definition_requires_new_protocol", "Step31.3必须在任何训练前另建协议" in definition)
    check("test_uses_only_cpu_agent", 'torch.device("cpu")' in test_source)
    check("test_has_no_simulation_app", "SimulationApp" not in test_source)
    check("test_does_not_save_model", "torch.save" not in test_source)
    check("step30_sac_hash_unchanged", sha256(ROOT / "steps/step_30_5_safe_residual_sac.py") == "34f1922f8bbba51ca94f5a2f5dc3599312a85a8ad596d95eceb211db757a7ec9")
    check("step30_rehearsal_hash_unchanged", sha256(ROOT / "steps/step_30_6_demo_rehearsal_sac.py") == "e5aeecbcd8f80b17eefad2bca957d75344566fd06f59c5f7b7d68bb9d5de6235")
    check("unit_result_backend_hash", tests["source_hashes"]["qdr_backend"] == sha256(backend_path))
    check("unit_result_step30_hashes", tests["source_hashes"]["step30_sac_frozen"] == sha256(ROOT / "steps/step_30_5_safe_residual_sac.py") and tests["source_hashes"]["step30_rehearsal_frozen"] == sha256(ROOT / "steps/step_30_6_demo_rehearsal_sac.py"))
    check("no_model_directory", not any((RESULTS / name).exists() for name in ["step_31_models", "step_31_2_models", "step_31_3_models"]))
    check("next_gate_training", tests["next_gate"] == "user_review_before_step31_3_bounded_training")

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_2_backend_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "source_hashes": {
            "backend": sha256(backend_path),
            "unit_test": sha256(test_path),
            "definition": sha256(RESULTS / "step_31_2_backend_definition.md"),
        },
        "no_training_or_simulation_executed": True,
        "next_gate": "user_review_before_step31_3_protocol_and_bounded_training",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_2_BACKEND_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
