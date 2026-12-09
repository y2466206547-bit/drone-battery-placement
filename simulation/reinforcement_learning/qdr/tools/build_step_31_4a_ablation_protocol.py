#!/usr/bin/env python3
"""Freeze two matched five-seed causal ablations before Step31.5 sealed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_4a_ablation_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A ablation protocol already exists")
    formal = json.loads((RESULTS / "step_31_4_formal_protocol.json").read_text())
    formal_analysis = json.loads((RESULTS / "step_31_4_formal_analysis.json").read_text())
    if not formal_analysis["formal_readiness_gate_pass"]:
        raise RuntimeError("Full QDR formal training is not frozen and ready")
    source_paths = [
        "steps/step_30_2_local_insertion_env.py", "steps/step_30_5_conditions.py",
        "steps/step_30_5_safe_residual_sac.py", "steps/step_30_5_sac_closed_loop.py",
        "steps/step_30_5_sac_evaluation.py", "steps/step_30_6_lfd_sac_initialization.py",
        "steps/step_31_2_qdr_sac.py", "tools/run_step_31_3_bounded_development.py",
        "tools/run_step_31_4a_formal_ablations.py", "tools/evaluate_step_31_4a_formal_ablations.py",
        "tools/analyze_step_31_4a_formal_ablations.py",
    ]
    payload = {
        "schema": "step_31_4a_formal_ablation_protocol_v1", "date": "2026-08-27",
        "status": "frozen_before_any_step31_4a_ablation_gradient_update",
        "authorization": {
            "step31_4_complete": True, "step31_4a_user_authorized": True,
            "step31_5_one_shot_sealed_authorized": False, "full_isaac_gui_video_authorized": False,
        },
        "reason": "fulfill_the_step31_1_frozen_causal_ablation_contract_before_irreversible_sealed_open",
        "causal_ablation_design": {
            "full_reference": "step31_4_demo_fraction_050_full_qdr_sac",
            "single_factor_matched_seeds_initializers_streams_budget_and_selection": True,
            "no_hyperparameter_search": True, "all_results_frozen_even_if_negative": True,
        },
        "candidates": [
            {"candidate_id": "without_q_filter", "demonstration_fraction": 0.5, "use_q_filter": False, "use_demo_critic_replay": True, "removed_mechanism": "conservative_min_twin_q_filter_only"},
            {"candidate_id": "without_demo_critic_replay", "demonstration_fraction": 0.5, "use_q_filter": True, "use_demo_critic_replay": False, "removed_mechanism": "demo_critic_warmstart_and_online_demo_critic_replay"},
        ],
        "fixed_qdr_values": formal["fixed_qdr_values"],
        "training_seeds": formal["training_seeds"], "lfd_initializers": formal["lfd_initializers"],
        "training_condition_streams": formal["training_condition_streams"],
        "critic_warmstart": {**formal["critic_warmstart"], "arm_semantics": {"without_q_filter": "executed_and_validation_selected_exactly_as_full_method", "without_demo_critic_replay": "disabled_zero_updates_and_validation_not_loaded"}},
        "behavior_preserving_exploration": formal["behavior_preserving_exploration"],
        "online_training": {**formal["online_training"], "run_count": 10, "environment_steps_total": 800_000},
        "normalization": formal["normalization"], "calibration": formal["calibration"],
        "safety_supervision": formal["safety_supervision"],
        "development_conditions": formal["development_conditions"], "development_faults": formal["development_faults"],
        "checkpoint_selection": formal["checkpoint_selection"],
        "ablation_freeze_gate": {
            "ten_positive_step_models_required": True, "independent_reproduction_required": True,
            "each_development_faults_8_of_8_required": True, "total_unsafe_zero_required": True,
            "success_or_efficiency_superiority_not_required_for_ablation": True,
            "no_retraining_or_rule_change_after_results": True,
        },
        "data_permissions": {
            "train_gradient_data": ["step30_train_demonstrations_for_configured_mechanisms", "same_step31_4_formal_online_streams"],
            "selection_only": ["step30_validation_only_when_demo_critic_enabled", "same_frozen_step31_3_development_conditions"],
            "forbidden": ["step30_sealed_lfd_test", "step30_5_step30_6_shared_sealed", "step30_8_formal_expanded", "step30_9_r1_r2", "future_step31_5_one_shot_sealed"],
        },
        "frozen_sources": [record(path) for path in source_paths],
        "previous_contracts": [record("results/step_31_1_ai_method_contract.json"), record("results/step_31_4_result_manifest.json")],
        "execution_boundary": {"step31_5_generated_or_opened": False, "old_sealed_access": False, "full_isaac": False, "gui": False, "video": False},
        "next_gate": "user_review_after_causal_ablations_before_step31_5_one_shot_sealed",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_4A_ABLATION_PROTOCOL: FROZEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
