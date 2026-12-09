#!/usr/bin/env python3
"""Freeze the selected-configuration five-seed Step31.4 formal protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_4_formal_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 formal protocol already exists")
    bounded_protocol = json.loads((RESULTS / "step_31_3_bounded_protocol.json").read_text())
    bounded_analysis = json.loads((RESULTS / "step_31_3_bounded_analysis.json").read_text())
    if bounded_analysis["selected_candidate_id"] != "demo_fraction_050" or not bounded_analysis["directional_gate_pass"]:
        raise RuntimeError("Step31.3 did not freeze the required positive 50% demo direction")
    training_seeds = list(range(31_200_000, 31_200_005))
    stream_starts = [31_210_000, 31_220_000, 31_230_000, 31_240_000, 31_250_000]
    initializers = [
        {"training_seed": seed, "member_index": index, **record(f"results/step_30_6_lfd_sac_initializers/member_{index}.pt")}
        for index, seed in enumerate(training_seeds)
    ]
    source_paths = [
        "steps/step_30_2_local_insertion_env.py", "steps/step_30_5_conditions.py",
        "steps/step_30_5_safe_residual_sac.py", "steps/step_30_5_sac_closed_loop.py",
        "steps/step_30_5_sac_evaluation.py", "steps/step_30_6_lfd_sac_initialization.py",
        "steps/step_31_2_qdr_sac.py", "tools/run_step_31_3_bounded_development.py",
        "tools/run_step_31_4_formal_training.py", "tools/evaluate_step_31_4_formal_training.py",
        "tools/analyze_step_31_4_formal_training.py",
    ]
    payload = {
        "schema": "step_31_4_formal_protocol_v1", "date": "2026-08-27",
        "status": "frozen_before_step31_4_formal_gradient_update",
        "authorization": {
            "step31_3_user_confirmed": True, "step31_4_formal_training_authorized": True,
            "step31_5_one_shot_sealed_authorized": False, "full_isaac_gui_video_authorized": False,
        },
        "configuration_origin": {
            "selected_in_step31_3": True, "selected_candidate_id": "demo_fraction_050",
            "step31_3_analysis": record("results/step_31_3_bounded_analysis.json"),
            "step31_3_result_manifest": record("results/step_31_3_result_manifest.json"),
            "no_hyperparameter_search_in_step31_4": True,
        },
        "candidates": [{"candidate_id": "demo_fraction_050", "demonstration_fraction": 0.50, "use_q_filter": True, "use_demo_critic_replay": True}],
        "fixed_qdr_values": bounded_protocol["fixed_qdr_values"],
        "training_seeds": training_seeds,
        "lfd_initializers": initializers,
        "training_condition_streams": {
            str(seed): {"seed_start": stream_starts[index], "condition_count": 2_000, "formal_seed_private_stream": True, "generator": "steps.step_30_5_conditions.training_condition"}
            for index, seed in enumerate(training_seeds)
        },
        "critic_warmstart": bounded_protocol["critic_warmstart"],
        "behavior_preserving_exploration": bounded_protocol["behavior_preserving_exploration"],
        "online_training": {
            **bounded_protocol["online_training"],
            "environment_steps_per_run": 80_000, "run_count": 5,
            "environment_steps_total": 400_000,
            "evaluation_steps": [5_000, 10_000, 20_000, 30_000, 40_000, 60_000, 80_000],
        },
        "normalization": bounded_protocol["normalization"],
        "calibration": bounded_protocol["calibration"],
        "safety_supervision": bounded_protocol["safety_supervision"],
        "development_conditions": bounded_protocol["development_conditions"],
        "development_faults": bounded_protocol["development_faults"],
        "selection_set_boundary": {
            "source": "unchanged_step31_3_frozen_development_conditions_and_faults",
            "step31_3_protocol_sha256": sha256(RESULTS / "step_31_3_bounded_protocol.json"),
            "new_step31_5_sealed_not_generated_or_opened": True,
        },
        "checkpoint_selection": bounded_protocol["checkpoint_selection"],
        "formal_readiness_gate": {
            "all_five_selected_eligible": True, "each_success_at_least_31_of_32": True,
            "each_authority_at_least_0p95": True, "each_development_faults_8_of_8_and_zero_unsafe": True,
            "median_seed_paired_decision_reduction_fraction_minimum": 0.10,
            "minimum_seed_paired_decision_reduction_fraction_strictly_greater_than": 0.0,
            "if_fail": "freeze_formal_training_instability_and_stop_before_step31_5_without_retuning",
        },
        "data_permissions": {
            "train_gradient_data": ["step30_train_demonstrations", "new_step31_4_formal_online_streams"],
            "selection_only": ["step30_validation_demonstrations", "frozen_step31_3_development_conditions"],
            "forbidden": ["step30_sealed_lfd_test", "step30_5_step30_6_shared_sealed", "step30_8_formal_expanded", "step30_9_r1_r2", "future_step31_5_one_shot_sealed"],
        },
        "frozen_sources": [record(path) for path in source_paths],
        "previous_contracts": [record("results/step_31_1_ai_method_contract.json"), record("results/step_31_2_result_manifest.json"), record("results/step_31_3_result_manifest.json")],
        "execution_boundary": {"old_or_future_sealed_access": False, "step31_5": False, "full_isaac": False, "gui": False, "video": False},
        "next_gate": "user_review_after_formal_training_before_step31_5_one_shot_sealed",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_4_FORMAL_PROTOCOL: FROZEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
