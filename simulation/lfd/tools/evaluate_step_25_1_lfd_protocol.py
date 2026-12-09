#!/usr/bin/env python3
"""Independently validate the frozen Step-25.1 LfD protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EXPERT_SHA256 = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain a JSON object")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schema",
        type=Path,
        default=ROOT / "results/step_25_1_lfd_schema.json",
    )
    parser.add_argument(
        "--conditions",
        type=Path,
        default=ROOT / "results/step_25_1_condition_matrix.json",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=ROOT / "results/step_25_1_split_manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/step_25_1_protocol_evaluation.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    schema = load_object(args.schema)
    matrix = load_object(args.conditions)
    split = load_object(args.split)
    checks: list[str] = []

    def require(name: str, condition: bool) -> None:
        if not condition:
            raise AssertionError(f"Step-25.1 protocol check failed: {name}")
        checks.append(name)

    require("sample_schema_id", schema.get("schema") == "step_25_1_lfd_sample_v1")
    require(
        "condition_schema_id",
        matrix.get("schema") == "step_25_1_condition_matrix_v1",
    )
    require(
        "split_schema_id",
        split.get("schema") == "step_25_1_condition_split_v1",
    )
    require(
        "all_frozen_before_collection",
        all(
            payload.get("status") == "frozen_before_collection"
            for payload in (schema, matrix, split)
        ),
    )

    allowed = schema["allowed_model_inputs"]
    allowed_fields = [row["field"] for row in allowed]
    require("allowed_input_fields_unique", len(allowed_fields) == len(set(allowed_fields)))
    require("rgb_input_present", "rgb" in allowed_fields)
    require("depth_input_present", "depth_mm" in allowed_fields)
    require(
        "reported_camera_pose_present",
        {
            "reported_camera_world_position_m",
            "reported_camera_world_quaternion_ros_wxyz",
        }.issubset(allowed_fields),
    )
    require("temporal_input_present", "observation_age_ms" in allowed_fields)
    forbidden = set(schema["truth_isolation"]["forbidden_model_inputs"])
    require(
        "environment_truth_forbidden",
        {
            "actual_bay_body_translation_error_mm",
            "actual_battery_bay_position_world_m",
            "runtime_object_pose",
            "projected_target_or_audit_overlay",
            "injected_perturbation_configuration",
            "expert_label_or_future_frame",
        }.issubset(forbidden),
    )
    require(
        "prediction_before_truth",
        schema["truth_isolation"][
            "truth_allowed_only_after_prediction_is_persisted"
        ]
        is True,
    )
    require(
        "learning_never_controls_robot",
        schema["safety_contract"]["learned_output_controls_robot"] is False,
    )
    require(
        "fault_output_zero",
        schema["safety_contract"]["fault_or_ood_output_yz_mm"] == [0.0, 0.0],
    )
    require(
        "output_limits_frozen",
        schema["safety_contract"]["single_axis_limit_mm"] == 1.0
        and schema["safety_contract"]["norm_limit_mm"] == 1.5,
    )
    require(
        "contact_safety_unchanged",
        schema["safety_contract"][
            "step_24_and_stage_6_safety_gates_unchanged"
        ]
        is True
        and schema["safety_contract"]["vision_disabled_before_contact"] is True,
    )

    conditions = matrix["conditions"]
    require("condition_count_20", len(conditions) == 20)
    condition_ids = [row["condition_id"] for row in conditions]
    require("condition_ids_unique", len(condition_ids) == len(set(condition_ids)))
    seeds = [row["seed"] for row in conditions]
    require("condition_seeds_unique", len(seeds) == len(set(seeds)))
    require(
        "all_condition_truth_hidden",
        all(row["environment_truth_available_to_model"] is False for row in conditions),
    )
    require(
        "all_minimum_observations_16",
        all(row["minimum_unique_observations"] >= 16 for row in conditions),
    )
    require(
        "all_planned_observations_20",
        all(row["planned_unique_observations"] == 20 for row in conditions),
    )
    require(
        "x_perturbation_always_zero",
        all(
            row["cli_perturbations"]["bay_body_translation_error_mm"][0] == 0.0
            for row in conditions
        ),
    )
    require(
        "accepted_label_contract",
        all(
            row["expert_label_contract"] == "accepted_aggregate_yz_mm"
            for row in conditions
            if row["role"] == "accepted_demonstration"
        ),
    )
    require(
        "rejected_label_contract",
        all(
            row["expert_label_contract"] == "rejected_zero_control"
            for row in conditions
            if row["role"] == "fail_closed_test"
        ),
    )

    by_split = {
        name: [row for row in conditions if row["split"] == name]
        for name in ("train", "validation", "test")
    }
    require(
        "split_counts_12_4_4",
        {name: len(rows) for name, rows in by_split.items()}
        == {"train": 12, "validation": 4, "test": 4},
    )
    require(
        "train_validation_accepted_only",
        all(
            row["role"] == "accepted_demonstration"
            for name in ("train", "validation")
            for row in by_split[name]
        ),
    )
    require(
        "test_contains_two_unseen_accepted",
        sum(row["role"] == "accepted_demonstration" for row in by_split["test"])
        == 2,
    )
    require(
        "test_contains_two_fail_closed",
        sum(row["role"] == "fail_closed_test" for row in by_split["test"]) == 2,
    )
    train_yz = {
        tuple(row["cli_perturbations"]["bay_body_translation_error_mm"][1:])
        for row in by_split["train"]
    }
    unseen_test_yz = {
        tuple(row["cli_perturbations"]["bay_body_translation_error_mm"][1:])
        for row in by_split["test"]
        if row["role"] == "accepted_demonstration"
    }
    require("test_yz_combinations_unseen", train_yz.isdisjoint(unseen_test_yz))
    require(
        "test_contains_positive_y_negative_z",
        (0.60, -0.20) in unseen_test_yz,
    )
    require(
        "test_contains_negative_y_positive_z",
        (-0.60, 0.20) in unseen_test_yz,
    )
    require(
        "test_faults_are_precontact_rejections",
        all(
            row["expected_runtime_outcome"]
            == "rejected_before_new_battery_approach"
            for row in by_split["test"]
            if row["role"] == "fail_closed_test"
        ),
    )

    policy = split["split_policy"]
    expected_ids = {
        name: [row["condition_id"] for row in by_split[name]]
        for name in ("train", "validation", "test")
    }
    require("split_ids_match_matrix", policy["condition_ids"] == expected_ids)
    require(
        "split_ratios_exact",
        policy["actual_ratio"] == {
            "train": 0.6,
            "validation": 0.2,
            "test": 0.2,
        },
    )
    require(
        "test_sealed_before_collection",
        policy["test_set_sealed_before_collection"] is True,
    )
    require(
        "condition_never_crosses_split",
        policy["same_run_or_condition_may_cross_splits"] is False,
    )
    require(
        "minimum_unique_observations_320",
        split["minimum_collection"]["unique_observations_total"] == 320,
    )
    require(
        "planned_unique_observations_400",
        split["minimum_collection"]["planned_observations_total"] == 400,
    )

    expected_protocol_hashes = {
        args.schema.resolve().relative_to(ROOT).as_posix(): sha256(args.schema),
        args.conditions.resolve().relative_to(ROOT).as_posix(): sha256(
            args.conditions
        ),
    }
    require(
        "protocol_hashes_match",
        split["protocol_file_hashes"] == expected_protocol_hashes,
    )
    require(
        "expert_hashes_frozen",
        set(split["expert_hashes"].values()) == {EXPERT_SHA256}
        and len(split["expert_hashes"]) == 3,
    )
    require(
        "expert_files_exist",
        all((ROOT / relative).is_file() for relative in split["expert_hashes"]),
    )
    require(
        "expert_file_hashes_match",
        all(
            sha256(ROOT / relative) == expected
            for relative, expected in split["expert_hashes"].items()
        ),
    )
    require(
        "sha256_sample_protocol",
        split["hash_protocol"]["algorithm"] == "sha256"
        and {
            "condition_id",
            "run_id",
            "sequence_id",
            "rgb_sha256",
            "depth_sha256",
        }.issubset(split["hash_protocol"]["sample_hash_inputs"]),
    )

    required_faults = {
        "missing_rgb",
        "missing_depth",
        "corrupt_shape_or_dtype",
        "nonfinite_feature",
        "out_of_order_or_replayed_sequence",
        "future_timestamp",
        "output_limit_violation",
        "ood_feature_vector",
    }
    fault_suite = matrix["offline_fault_suite"]
    require(
        "offline_fault_suite_complete",
        {row["fault_id"] for row in fault_suite} == required_faults,
    )
    require(
        "all_offline_faults_zero_control",
        all(row["expected"] == "reject_zero_shadow_control" for row in fault_suite),
    )
    require(
        "step_25_1_did_not_collect_or_train",
        matrix["collection_boundary"]["no_data_collected_by_step_25_1"] is True
        and matrix["collection_boundary"]["no_model_trained_by_step_25_1"]
        is True,
    )
    require(
        "no_video",
        matrix["collection_boundary"]["video_created"] is False,
    )

    payload = {
        "stage": "learning_preparation",
        "step": "25.1",
        "date": "2026-07-30",
        "result": "PASS",
        "check_count": len(checks),
        "checks": checks,
        "condition_count": len(conditions),
        "split_counts": {name: len(rows) for name, rows in by_split.items()},
        "minimum_unique_observations": split["minimum_collection"][
            "unique_observations_total"
        ],
        "planned_unique_observations": split["minimum_collection"][
            "planned_observations_total"
        ],
        "offline_fault_count": len(fault_suite),
        "expert_sha256": EXPERT_SHA256,
        "learned_output_controls_robot": False,
        "data_collected": False,
        "model_trained": False,
        "video_created": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_25_1_PROTOCOL_EVALUATION: PASS "
        f"({len(checks)} checks, 20 conditions, split 12/4/4, "
        "minimum 320 unique observations, 8 offline faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
