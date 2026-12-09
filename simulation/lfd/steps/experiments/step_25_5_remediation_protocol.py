#!/usr/bin/env python3
"""Freeze the Step-25.5 development-boundary and confirmatory protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DEFAULT_OUTPUT = RESULTS / "step_25_5_remediation_protocol.json"
EXPERT_SHA256 = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"
OLD_TEST = RESULTS / "step_25_4_sealed_evaluation.json"
OLD_SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
OLD_MODEL = RESULTS / "step_25_3_behavior_cloning_model.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def condition(
    condition_id: str,
    role: str,
    seed: int,
    bay_y_mm: float,
    bay_z_mm: float,
) -> dict[str, Any]:
    return {
        "condition_id": condition_id,
        "split": role,
        "role": "accepted_demonstration",
        "research_role": role,
        "seed": seed,
        "cli_perturbations": {
            "bay_body_translation_error_mm": [0.0, bay_y_mm, bay_z_mm],
            "physical_mount_translation_error_mm": [0.0, 0.0, 0.0],
            "physical_mount_rpy_error_deg": [0.0, 0.0, 0.0],
            "reported_hand_eye_translation_error_mm": [0.0, 0.0, 0.0],
            "reported_hand_eye_rpy_error_deg": [0.0, 0.0, 0.0],
            "wrist_observation_delay_ms": 0.0,
        },
        "planned_unique_observations": 18,
        "minimum_unique_observations": 16,
        "expected_runtime_outcome": "accepted_tracking",
        "expert_label_contract": "accepted_aggregate_yz_mm",
        "environment_truth_available_to_model": False,
    }


def conditions() -> list[dict[str, Any]]:
    """Return eight development and four never-developed confirmatory cases."""

    return [
        condition("development_y_pos_0p52_z_pos_0p14", "development", 255501, 0.52, 0.14),
        condition("development_y_pos_0p56_z_pos_0p12", "development", 255502, 0.56, 0.12),
        condition("development_y_pos_0p52_z_pos_0p20", "development", 255503, 0.52, 0.20),
        condition("development_y_pos_0p56_z_neg_0p14", "development", 255504, 0.56, -0.14),
        condition("development_y_neg_0p52_z_pos_0p16", "development", 255505, -0.52, 0.16),
        condition("development_y_neg_0p56_z_pos_0p14", "development", 255506, -0.56, 0.14),
        condition("development_y_neg_0p52_z_neg_0p18", "development", 255507, -0.52, -0.18),
        condition("development_y_neg_0p56_z_neg_0p12", "development", 255508, -0.56, -0.12),
        condition("confirm_y_pos_0p58_z_pos_0p18", "confirmatory", 255601, 0.58, 0.18),
        condition("confirm_y_pos_0p58_z_neg_0p18", "confirmatory", 255602, 0.58, -0.18),
        condition("confirm_y_neg_0p58_z_pos_0p18", "confirmatory", 255603, -0.58, 0.18),
        condition("confirm_y_neg_0p58_z_neg_0p18", "confirmatory", 255604, -0.58, -0.18),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = conditions()
    development = [row for row in rows if row["research_role"] == "development"]
    confirmatory = [row for row in rows if row["research_role"] == "confirmatory"]
    old_test_ids = sorted(
        {
            json.loads(line)["group_metadata_not_model_input"]["condition_id"]
            for line in OLD_SAMPLES.read_text(encoding="utf-8").splitlines()
            if line.strip()
            and json.loads(line)["group_metadata_not_model_input"]["split"] == "test"
        }
    )
    payload = {
        "schema": "step_25_5_remediation_protocol_v1",
        "date_frozen_before_collection": "2026-08-01",
        "status": "frozen_before_new_collection",
        "trigger": {
            "step_25_4_result": "FAIL",
            "formal_mae_mm": 0.184896,
            "formal_p95_mm": 0.565959,
            "valid_coverage": "45/51",
            "valid_rejection_causes": {
                "uncertainty_exceeds_limit": 4,
                "ood_support": 2,
            },
        },
        "immutable_predecessors": {
            "old_test_evaluation_path": "results/step_25_4_sealed_evaluation.json",
            "old_test_evaluation_sha256": sha256(OLD_TEST),
            "old_test_sample_index_sha256": sha256(OLD_SAMPLES),
            "old_test_condition_ids": old_test_ids,
            "old_model_path": "results/step_25_3_behavior_cloning_model.json",
            "old_model_sha256": sha256(OLD_MODEL),
            "expert_sha256": EXPERT_SHA256,
        },
        "non_negotiable_isolation": {
            "old_test_used_for_training": False,
            "old_test_used_for_model_selection": False,
            "old_test_used_for_threshold_calibration": False,
            "old_test_used_for_new_acceptance_claim": False,
            "confirmatory_conditions_sealed_before_collection": True,
            "confirmatory_used_for_training_selection_or_calibration": False,
            "confirmatory_opening_count_max": 1,
            "condition_and_split_not_model_input": True,
            "environment_truth_available_to_model": False,
        },
        "collection_contract": {
            "new_condition_count": len(rows),
            "development_condition_count": len(development),
            "confirmatory_condition_count": len(confirmatory),
            "frames_per_frozen_expert_run": 18,
            "planned_unique_observations": 18 * len(rows),
            "minimum_unique_observations": 16 * len(rows),
            "new_mechanical_actions": 0,
            "safety_thresholds_changed": False,
            "learned_output_controls_robot": False,
        },
        "development_contract": {
            "allowed_uses": [
                "model fitting together with original non-test training data",
                "validation-only architecture selection",
                "uncertainty and OOD calibration",
            ],
            "required_focus": [
                "positive-Y positive-Z depth boundary",
                "negative-Y positive-Z uncertainty boundary",
                "sign-balanced outer Y/Z support",
            ],
        },
        "confirmatory_acceptance": {
            "all_expert_accept_samples_must_be_covered": True,
            "vector_mae_mm_max": 0.20,
            "vector_p95_mm_max": 0.40,
            "relative_mae_improvement_over_zero_min": 0.50,
            "single_axis_output_mm_max": 1.0,
            "output_norm_mm_max": 1.5,
            "all_eight_offline_faults_return_zero_shadow_control": True,
            "learned_output_controls_robot": False,
        },
        "conditions": rows,
        "video_created": False,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_25_5_REMEDIATION_PROTOCOL: PASS "
        "(8 development, 4 confirmatory, planned/minimum 216/192 observations)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
