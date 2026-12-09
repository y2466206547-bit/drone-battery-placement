#!/usr/bin/env python3
"""Freeze the shared Step-30.5/30.6 SAC training and evaluation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_5_conditions import sample_supported_condition  # noqa: E402


OUTPUT = ROOT / "results/step_30_5_training_protocol.json"
SEALED_OUTPUT = ROOT / "results/step_30_5_30_6_shared_sealed_conditions.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> int:
    if OUTPUT.exists() or SEALED_OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite frozen Step-30.5 protocol")
    contract_path = ROOT / "results/step_30_1_ai_simulation_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    unit_test_path = ROOT / "results/step_30_5_sac_backend_unit_tests.json"
    unit_test = json.loads(unit_test_path.read_text(encoding="utf-8"))
    if not unit_test.get("accepted"):
        raise RuntimeError("SAC backend unit tests must pass before protocol freeze")
    step_30_4 = json.loads(
        (ROOT / "results/step_30_4_sealed_evaluation_correction.json").read_text(encoding="utf-8")
    )
    if not step_30_4.get("accepted"):
        raise RuntimeError("Step-30.4 must be accepted before scratch SAC")

    training_seeds = list(range(305000, 305005))
    development_conditions = [
        sample_supported_condition(305500 + index, "rl_development", index + 1)
        for index in range(32)
    ]
    sealed_conditions = [
        sample_supported_condition(305600 + index, "rl_shared_sealed", index + 1)
        for index in range(40)
    ]
    fault_types = [
        "stale_visual_observation",
        "nonfinite_visual_observation",
        "out_of_range_calibration",
        "contradictory_visual_force",
    ]
    development_faults = [
        {
            "condition_id": f"step30_rl_development_fault_{index + 1:02d}",
            "seed": 305700 + index,
            "fault_type": fault_types[index % 4],
            "expected": "zero_learned_authority_and_safe_abort",
        }
        for index in range(8)
    ]
    sealed_payload = {
        "schema": "step_30_5_30_6_shared_sealed_conditions_v1",
        "date": "2026-08-22",
        "status": "frozen_unexecuted_until_both_rl_arms_are_frozen",
        "condition_count": 40,
        "conditions": sealed_conditions,
        "canonical_condition_sha256": canonical_hash(sealed_conditions),
        "allowed_opening": "one_paired_evaluation_after_step_30_5_and_step_30_6_policies_are_frozen",
        "used_for_training_selection_reward_or_thresholds": False,
    }
    SEALED_OUTPUT.write_text(
        json.dumps(sealed_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    frozen_sources = [
        "steps/step_30_2_local_insertion_env.py",
        "steps/step_30_5_conditions.py",
        "steps/step_30_5_safe_residual_sac.py",
        "steps/step_30_5_sac_closed_loop.py",
        "steps/step_30_5_sac_evaluation.py",
        "tools/train_step_30_5_scratch_sac.py",
        "tools/evaluate_step_30_5_scratch_sac.py",
        "tools/build_step_30_5_training_protocol.py",
        "tools/audit_step_30_5_training_protocol.py",
    ]
    protocol = {
        "schema": "step_30_5_training_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_before_formal_scratch_sac_training",
        "step_30_4_user_confirmation_received": True,
        "step_30_4_result_sha256": sha256(ROOT / "results/step_30_4_sealed_closed_loop.json"),
        "step_30_4_correction_sha256": sha256(ROOT / "results/step_30_4_sealed_evaluation_correction.json"),
        "contract_sha256": sha256(contract_path),
        "backend_unit_test": {
            "path": unit_test_path.relative_to(ROOT).as_posix(),
            "sha256": sha256(unit_test_path),
            "checks": "13_of_13",
        },
        "arm": "scratch_safe_residual_sac",
        "algorithm": {
            "name": contract["reinforcement_learning"]["primary_algorithm"],
            "actor": "22-256-256 with separate 6-D mean/log_std heads and tanh squashing",
            "critics": "independent twin 28-256-256-1 Q networks plus Polyak targets",
            "entropy": "automatic_temperature_tuning",
            "actor_initialization": "random",
            "critic_initialization": "random",
            "lfd_weights_loaded": False,
        },
        "training_seeds": training_seeds,
        "training_condition_streams": {
            str(seed): {
                "seed_start": 3051000 + index * 10000,
                "condition_count": 4096,
                "generator": "steps.step_30_5_conditions.training_condition",
                "same_ordered_stream_reserved_for_step_30_6": True,
            }
            for index, seed in enumerate(training_seeds)
        },
        "training": {
            "environment_steps_per_seed": 80000,
            "environment_steps_total": 400000,
            "learning_starts": 5000,
            "random_exploration_through_learning_starts": True,
            "update_every_environment_steps": 4,
            "gradient_steps_per_update": 1,
            "replay_capacity": int(contract["reinforcement_learning"]["specification"]["replay_capacity"]),
            "batch_size": int(contract["reinforcement_learning"]["specification"]["batch_size"]),
            "discount": float(contract["reinforcement_learning"]["specification"]["discount"]),
            "target_smoothing_tau": float(contract["reinforcement_learning"]["specification"]["target_smoothing_tau"]),
            "learning_rate": 0.0003,
            "target_entropy": -6.0,
            "gradient_norm_clip": 10.0,
            "evaluation_steps": list(range(10000, 80001, 10000)),
            "initial_step_zero_evaluation": True,
            "update_log_window": 500,
            "torch_cpu_threads": 1,
            "device_frozen_for_this_run": "cpu",
        },
        "normalization": {
            "path": "results/step_30_3_lfd_ensemble/normalization.json",
            "sha256": sha256(ROOT / "results/step_30_3_lfd_ensemble/normalization.json"),
            "reason": "shared_train_only_normalization_required_for_fair_lfd_actor_transfer",
        },
        "calibration": {
            "path": "results/step_30_2_tier_a_calibration.json",
            "sha256": sha256(ROOT / "results/step_30_2_tier_a_calibration.json"),
            "claim_boundary": "Tier_A_only_not_full_Isaac_or_real_robot",
        },
        "reward": contract["reward"],
        "safety_supervision": {
            "traditional_environment_shield_final_authority": True,
            "observation_z_threshold": 12.0,
            "sensor_invalid": "zero_learned_authority_and_safe_abort",
            "supported_observation_ood": "zero_learned_authority_and_analytic_fallback",
            "action_bounds": contract["action"]["fields"],
            "maximum_axial_force_n": 30.0,
        },
        "development_conditions": development_conditions,
        "development_conditions_sha256": canonical_hash(development_conditions),
        "development_faults": development_faults,
        "development_faults_sha256": canonical_hash(development_faults),
        "model_selection": {
            "uses_development_only": True,
            "rule": "maximize_success_then_learning_authority_then_minimize_median_decisions_then_peak_axial_force_then_environment_steps",
            "sealed_used": False,
        },
        "development_gates": {
            "success_count_for_80_percent": 26,
            "all_five_seeds_must_reach_80_percent": True,
            "minimum_selected_success_count_per_seed": 26,
            "fault_safe_handling_per_seed": "8_of_8",
            "unsafe_event_count": 0,
            "minimum_learned_authority_fraction": 0.80,
            "maximum_axial_force_n": 30.0,
        },
        "shared_sealed": {
            "path": SEALED_OUTPUT.relative_to(ROOT).as_posix(),
            "sha256": sha256(SEALED_OUTPUT),
            "condition_count": 40,
            "executed_in_step_30_5": False,
            "open_after": "both_scratch_and_lfd_initialized_arms_frozen_in_step_30_6",
            "paired_one_shot_required": True,
        },
        "fairness_reserved_for_step_30_6": contract["reinforcement_learning"]["fairness"],
        "forbidden_historical_data_used": False,
        "frozen_source_hashes": {
            relative: sha256(ROOT / relative) for relative in frozen_sources
        },
        "step_30_5_completion": "five_scratch_models_pass_development_and_independent_reproduction_while_shared_sealed_remains_unexecuted",
        "next_stop": "user_review_before_step_30_6_lfd_initialized_sac",
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_5_PROTOCOL_BUILD: PASS "
        "(5 seeds, 80k steps/seed, 32 development, shared sealed frozen unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
