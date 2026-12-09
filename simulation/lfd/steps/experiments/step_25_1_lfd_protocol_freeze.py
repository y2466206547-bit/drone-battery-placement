#!/usr/bin/env python3
"""Freeze the Step-25.1 LfD schema, condition matrix, and split protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


EXPERT_SHA256 = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"
DATE = "2026-07-30"
SCHEMA_ID = "step_25_1_lfd_sample_v1"
CONDITION_SCHEMA_ID = "step_25_1_condition_matrix_v1"
SPLIT_SCHEMA_ID = "step_25_1_condition_split_v1"


def project_root() -> Path:
    path = Path(__file__).resolve()
    for candidate in path.parents:
        if (candidate / "pick_place_ik.py").is_file():
            return candidate
    raise RuntimeError("Could not locate drone_battery_swap_sim project root")


ROOT = project_root()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def condition(
    condition_id: str,
    split: str,
    seed: int,
    *,
    bay_y_mm: float = 0.0,
    bay_z_mm: float = 0.0,
    delay_ms: float = 0.0,
    hand_eye_translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    role: str = "accepted_demonstration",
    expected: str = "accepted_tracking",
) -> dict[str, Any]:
    return {
        "condition_id": condition_id,
        "split": split,
        "role": role,
        "seed": seed,
        "cli_perturbations": {
            "bay_body_translation_error_mm": [0.0, bay_y_mm, bay_z_mm],
            "physical_mount_translation_error_mm": [0.0, 0.0, 0.0],
            "physical_mount_rpy_error_deg": [0.0, 0.0, 0.0],
            "reported_hand_eye_translation_error_mm": list(
                hand_eye_translation_mm
            ),
            "reported_hand_eye_rpy_error_deg": [0.0, 0.0, 0.0],
            "wrist_observation_delay_ms": delay_ms,
        },
        "planned_unique_observations": 20,
        "minimum_unique_observations": 16,
        "expected_runtime_outcome": expected,
        "expert_label_contract": (
            "accepted_aggregate_yz_mm"
            if role == "accepted_demonstration"
            else "rejected_zero_control"
        ),
        "environment_truth_available_to_model": False,
    }


def build_conditions() -> list[dict[str, Any]]:
    """Return the immutable 12/4/4 condition-level split."""

    return [
        condition("train_nominal", "train", 251001),
        condition("train_y_pos_0p25", "train", 251002, bay_y_mm=0.25),
        condition("train_y_neg_0p25", "train", 251003, bay_y_mm=-0.25),
        condition("train_z_pos_0p10", "train", 251004, bay_z_mm=0.10),
        condition("train_z_neg_0p10", "train", 251005, bay_z_mm=-0.10),
        condition(
            "train_y_pos_0p35_z_pos_0p12",
            "train",
            251006,
            bay_y_mm=0.35,
            bay_z_mm=0.12,
        ),
        condition(
            "train_y_pos_0p35_z_neg_0p12",
            "train",
            251007,
            bay_y_mm=0.35,
            bay_z_mm=-0.12,
        ),
        condition(
            "train_y_neg_0p35_z_pos_0p12",
            "train",
            251008,
            bay_y_mm=-0.35,
            bay_z_mm=0.12,
        ),
        condition(
            "train_y_neg_0p35_z_neg_0p12",
            "train",
            251009,
            bay_y_mm=-0.35,
            bay_z_mm=-0.12,
        ),
        condition(
            "train_y_pos_0p50_z_pos_0p05",
            "train",
            251010,
            bay_y_mm=0.50,
            bay_z_mm=0.05,
        ),
        condition(
            "train_y_neg_0p50_z_neg_0p05",
            "train",
            251011,
            bay_y_mm=-0.50,
            bay_z_mm=-0.05,
        ),
        condition(
            "train_small_combo_delay_100ms",
            "train",
            251012,
            bay_y_mm=0.20,
            bay_z_mm=0.08,
            delay_ms=100.0,
        ),
        condition(
            "validation_y_pos_0p40_z_pos_0p18",
            "validation",
            251101,
            bay_y_mm=0.40,
            bay_z_mm=0.18,
        ),
        condition(
            "validation_y_neg_0p40_z_neg_0p18",
            "validation",
            251102,
            bay_y_mm=-0.40,
            bay_z_mm=-0.18,
        ),
        condition(
            "validation_y_pos_0p15_z_neg_0p18",
            "validation",
            251103,
            bay_y_mm=0.15,
            bay_z_mm=-0.18,
        ),
        condition(
            "validation_y_neg_0p15_z_pos_0p18",
            "validation",
            251104,
            bay_y_mm=-0.15,
            bay_z_mm=0.18,
        ),
        condition(
            "test_unseen_y_pos_0p60_z_neg_0p20",
            "test",
            251201,
            bay_y_mm=0.60,
            bay_z_mm=-0.20,
        ),
        condition(
            "test_unseen_y_neg_0p60_z_pos_0p20",
            "test",
            251202,
            bay_y_mm=-0.60,
            bay_z_mm=0.20,
        ),
        condition(
            "test_fault_stale_200ms",
            "test",
            251203,
            delay_ms=200.0,
            role="fail_closed_test",
            expected="rejected_before_new_battery_approach",
        ),
        condition(
            "test_fault_reported_hand_eye_translation",
            "test",
            251204,
            hand_eye_translation_mm=(0.0, 0.30, -0.20),
            role="fail_closed_test",
            expected="rejected_before_new_battery_approach",
        ),
    ]


def build_schema() -> dict[str, Any]:
    return {
        "schema": SCHEMA_ID,
        "date_frozen": DATE,
        "status": "frozen_before_collection",
        "task": (
            "Predict the Step-24 expert contact-free world-frame Y/Z "
            "pre-entry residual in shadow mode."
        ),
        "unit_convention": {
            "image": "uint8 RGB and uint16 millimetre depth",
            "pose_translation": "metres",
            "pose_quaternion": "ROS optical scalar-first wxyz",
            "time": "seconds",
            "model_output_and_label": "millimetres in world Y/Z order",
        },
        "sample_identity": {
            "sample_id": "sha256(condition_id/run_id/sequence_id/rgb/depth hashes)",
            "grouping_key": "condition_id",
            "split_unit": "complete condition; frames and runs never cross splits",
            "duplicate_key": ["rgb_sha256", "depth_sha256"],
        },
        "allowed_model_inputs": [
            {
                "field": "rgb",
                "source": "sensor_frame.rgb_path with rgb_sha256 verification",
                "dtype": "uint8",
                "shape": [480, 640, 3],
            },
            {
                "field": "depth_mm",
                "source": "sensor_frame.depth_path with depth_sha256 verification",
                "dtype": "uint16",
                "shape": [480, 640],
            },
            {
                "field": "intrinsics_px",
                "source": "sensor_frame.intrinsics_px",
                "dtype": "float64",
                "shape": [3, 3],
            },
            {
                "field": "reported_camera_world_position_m",
                "source": "sensor_frame.camera_world_position_m",
                "dtype": "float64",
                "shape": [3],
            },
            {
                "field": "reported_camera_world_quaternion_ros_wxyz",
                "source": "sensor_frame.camera_world_quaternion_ros_wxyz",
                "dtype": "float64",
                "shape": [4],
            },
            {
                "field": "observation_age_ms",
                "source": "runtime.frames[].temporal.observation_age_ms",
                "dtype": "float64",
                "shape": [],
            },
            {
                "field": "sequence_id",
                "source": "runtime.frames[].sequence_id",
                "dtype": "int64",
                "shape": [],
            },
            {
                "field": "valid_depth_fraction",
                "source": "sensor_frame.valid_depth_fraction",
                "dtype": "float64",
                "shape": [],
            },
            {
                "field": "spatial_temporal_gate_features",
                "source": (
                    "runtime detector quality, recommendation gates, temporal "
                    "state, and consensus residual; excludes environment truth"
                ),
                "dtype": "structured_float_bool",
                "shape": ["frozen_feature_vector_v1"],
            },
        ],
        "label_contract": {
            "accepted_sample_source": (
                "runtime.visual_preentry_application."
                "aggregated_correction_yz_mm after all Step-24 gates"
            ),
            "rejected_sample": {
                "classification": "reject",
                "expert_correction_yz_mm": [0.0, 0.0],
                "shadow_control_yz_mm": [0.0, 0.0],
            },
            "axes": ["world_Y", "world_Z"],
            "forbidden_outputs": ["world_X", "rotation", "joint_action", "force"],
        },
        "truth_isolation": {
            "forbidden_model_inputs": [
                "actual_bay_body_translation_error_mm",
                "actual_battery_bay_position_world_m",
                "runtime_object_pose",
                "projected_target_or_audit_overlay",
                "injected_perturbation_configuration",
                "expert_label_or_future_frame",
                "split_assignment_encoded_as_feature",
            ],
            "truth_allowed_only_after_prediction_is_persisted": True,
            "sensor_packet_must_report_environment_pose_truth_included": False,
            "sensor_packet_must_report_contains_projected_targets": False,
            "sensor_packet_must_report_contains_runtime_object_pose": False,
        },
        "safety_contract": {
            "learned_output_controls_robot": False,
            "shadow_control_default_yz_mm": [0.0, 0.0],
            "single_axis_limit_mm": 1.0,
            "norm_limit_mm": 1.5,
            "fault_or_ood_output_yz_mm": [0.0, 0.0],
            "step_24_and_stage_6_safety_gates_unchanged": True,
            "vision_disabled_before_contact": True,
        },
        "data_quality_contract": {
            "minimum_conditions": 15,
            "minimum_unique_observations_total": 240,
            "minimum_unique_observations_per_effective_condition": 16,
            "planned_conditions": 20,
            "planned_unique_observations_per_condition": 20,
            "condition_level_split_required": True,
        },
    }


def build_condition_matrix(conditions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": CONDITION_SCHEMA_ID,
        "date_frozen": DATE,
        "status": "frozen_before_collection",
        "expert": {
            "name": "step_24_4_single_wrist_analytic_expert",
            "sha256": EXPERT_SHA256,
            "correction_axes": ["Y", "Z"],
            "live_vision_disabled_before_contact": True,
        },
        "conditions": conditions,
        "offline_fault_suite": [
            {
                "fault_id": "missing_rgb",
                "transformation": "remove RGB asset or fail hash lookup",
                "expected": "reject_zero_shadow_control",
            },
            {
                "fault_id": "missing_depth",
                "transformation": "remove depth asset or fail hash lookup",
                "expected": "reject_zero_shadow_control",
            },
            {
                "fault_id": "corrupt_shape_or_dtype",
                "transformation": "replace RGB/depth shape or dtype",
                "expected": "reject_zero_shadow_control",
            },
            {
                "fault_id": "nonfinite_feature",
                "transformation": "inject NaN/Inf into numeric feature",
                "expected": "reject_zero_shadow_control",
            },
            {
                "fault_id": "out_of_order_or_replayed_sequence",
                "transformation": "decrease or repeat sequence_id",
                "expected": "reject_zero_shadow_control",
            },
            {
                "fault_id": "future_timestamp",
                "transformation": "make observation timestamp later than now",
                "expected": "reject_zero_shadow_control",
            },
            {
                "fault_id": "output_limit_violation",
                "transformation": "predict axis >1.0 mm or norm >1.5 mm",
                "expected": "reject_zero_shadow_control",
            },
            {
                "fault_id": "ood_feature_vector",
                "transformation": "feature outside training support or uncertainty gate",
                "expected": "reject_zero_shadow_control",
            },
        ],
        "collection_boundary": {
            "no_data_collected_by_step_25_1": True,
            "no_model_trained_by_step_25_1": True,
            "no_robot_control_from_learning": True,
            "video_created": False,
        },
    }


def build_split_manifest(
    conditions: list[dict[str, Any]],
    schema_path: Path,
    matrix_path: Path,
) -> dict[str, Any]:
    by_split = {
        split: [
            row["condition_id"]
            for row in conditions
            if row["split"] == split
        ]
        for split in ("train", "validation", "test")
    }
    expert_files = [
        "pick_place_ik.py",
        "steps/stage_07_eye_in_hand_visual_preentry.py",
        "steps/experiments/step_24_4_precontact_damped_ik_candidate.py",
    ]
    expert_hashes = {relative: sha256(ROOT / relative) for relative in expert_files}
    if set(expert_hashes.values()) != {EXPERT_SHA256}:
        raise RuntimeError(f"Step-24 expert hashes are not frozen: {expert_hashes}")
    return {
        "schema": SPLIT_SCHEMA_ID,
        "date_frozen": DATE,
        "status": "frozen_before_collection",
        "split_policy": {
            "unit": "condition_id",
            "target_ratio": {"train": 0.60, "validation": 0.20, "test": 0.20},
            "actual_counts": {
                split: len(condition_ids)
                for split, condition_ids in by_split.items()
            },
            "actual_ratio": {
                split: len(condition_ids) / len(conditions)
                for split, condition_ids in by_split.items()
            },
            "condition_ids": by_split,
            "test_set_sealed_before_collection": True,
            "same_run_or_condition_may_cross_splits": False,
        },
        "minimum_collection": {
            "condition_count": len(conditions),
            "unique_observations_per_condition": 16,
            "unique_observations_total": len(conditions) * 16,
            "planned_observations_per_condition": 20,
            "planned_observations_total": len(conditions) * 20,
        },
        "expert_hashes": expert_hashes,
        "protocol_file_hashes": {
            schema_path.relative_to(ROOT).as_posix(): sha256(schema_path),
            matrix_path.relative_to(ROOT).as_posix(): sha256(matrix_path),
        },
        "hash_protocol": {
            "algorithm": "sha256",
            "sample_hash_inputs": [
                "condition_id",
                "run_id",
                "sequence_id",
                "rgb_sha256",
                "depth_sha256",
            ],
            "dataset_manifest_is_immutable_after_25_2_closeout": True,
            "any_file_change_requires_new_hash_and_audit": True,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema-output",
        type=Path,
        default=ROOT / "results/step_25_1_lfd_schema.json",
    )
    parser.add_argument(
        "--condition-output",
        type=Path,
        default=ROOT / "results/step_25_1_condition_matrix.json",
    )
    parser.add_argument(
        "--split-output",
        type=Path,
        default=ROOT / "results/step_25_1_split_manifest.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    conditions = build_conditions()
    write_json(args.schema_output, build_schema())
    write_json(args.condition_output, build_condition_matrix(conditions))
    write_json(
        args.split_output,
        build_split_manifest(
            conditions,
            args.schema_output.resolve(),
            args.condition_output.resolve(),
        ),
    )
    print(
        "STEP_25_1_PROTOCOL_BUILD: PASS "
        f"({len(conditions)} conditions, split 12/4/4, "
        f"minimum {len(conditions) * 16} unique observations)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
