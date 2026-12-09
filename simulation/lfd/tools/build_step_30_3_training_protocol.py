#!/usr/bin/env python3
"""Freeze the Step-30.3 generalized LfD training and selection protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_3_training_protocol.json"
CONTRACT = ROOT / "results/step_30_1_ai_simulation_contract.json"
STEP_30_2_MANIFEST = ROOT / "results/step_30_2_manifest.json"
DATASET = ROOT / "results/step_30_2_expert_demonstrations.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite frozen Step-30.3 protocol")
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    protocol = {
        "schema": "step_30_3_training_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_before_training",
        "step_30_2_user_confirmation_received": True,
        "contract_sha256": sha256(CONTRACT),
        "step_30_2_manifest_sha256": sha256(STEP_30_2_MANIFEST),
        "dataset_metadata_sha256": sha256(DATASET),
        "data": {
            "train_path": dataset["splits"]["train"]["path"],
            "train_sha256": dataset["splits"]["train"]["sha256"],
            "train_condition_count": 128,
            "validation_path": dataset["splits"]["validation"]["path"],
            "validation_sha256": dataset["splits"]["validation"]["sha256"],
            "validation_condition_count": 32,
            "sealed_lfd_test_path_frozen_but_forbidden_to_open": dataset["splits"]["sealed_lfd_test"]["path"],
            "sealed_lfd_test_sha256": dataset["splits"]["sealed_lfd_test"]["sha256"],
            "sealed_lfd_test_opened_for_training_or_selection": False,
            "historical_step_25_28_9_or_29_formal_data_used": False,
        },
        "model": {
            "ensemble_member_count": 5,
            "architecture": "MLP_22_256_256_6_with_ReLU_and_tanh_bounded_output",
            "observation_dimension": 22,
            "action_dimension": 6,
            "actor_interface_identical_to_future_sac_actor": True,
            "member_seeds": [303000, 303001, 303002, 303003, 303004],
            "condition_level_bootstrap": True,
            "bootstrap_condition_draw_count_per_member": 128,
        },
        "normalization": {
            "observation_mean_and_std_source": "train_only",
            "observation_std_floor": 1e-6,
            "action_transform": "fixed_contract_bounds_to_minus1_plus1",
            "validation_statistics_used_for_normalization": False,
        },
        "optimization": {
            "optimizer": "Adam",
            "learning_rate": 0.0003,
            "weight_decay": 0.00001,
            "batch_size": 512,
            "maximum_epochs": 160,
            "early_stopping_patience": 20,
            "minimum_epochs": 30,
            "gradient_norm_clip": 5.0,
            "loss": "normalized_action_MSE",
            "rare_decision_definition": "contact_flag_or_raw_force_gt_0p5_or_nondefault_speed_force_or_damping",
            "rare_training_weight": 8.0,
            "model_selection_score": "validation_overall_normalized_MSE_plus_validation_rare_normalized_MSE",
        },
        "offline_acceptance_gates": {
            "all_five_members_finite_and_action_bounded": True,
            "ensemble_validation_normalized_mae_max": 0.08,
            "ensemble_validation_normalized_p95_absolute_error_max": 0.25,
            "validation_lateral_y_mae_mm_max": 0.03,
            "validation_lateral_z_mae_mm_max": 0.03,
            "validation_yaw_mae_deg_max": 0.02,
            "validation_axial_speed_scale_mae_max": 0.03,
            "validation_target_force_delta_mae_n_max": 0.15,
            "validation_damping_scale_mae_max": 0.02,
            "validation_rare_normalized_mae_max": 0.15,
            "ensemble_validation_p95_normalized_std_max": 0.15,
            "deterministic_reload_exact": True,
            "sealed_lfd_test_remains_unopened": True,
        },
        "step_boundary": {
            "closed_loop_tier_a_execution": False,
            "full_isaac_policy_execution": False,
            "reinforcement_learning": False,
            "next_stop": "user_review_before_step_30_4_closed_loop_confirmation",
        },
        "lfd_contract_method": contract["lfd"]["method"],
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_3_PROTOCOL_BUILD: PASS "
        "(5 members, train/validation only, sealed LfD test unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
