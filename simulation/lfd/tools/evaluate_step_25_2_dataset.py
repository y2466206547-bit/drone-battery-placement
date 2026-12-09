#!/usr/bin/env python3
"""Independently audit Step-25.2 collection, samples, and fault evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_25_2_collection_protocol_v2.json"
RUN_MANIFEST = RESULTS / "step_25_2_collection_run_manifest.json"
DATASET_MANIFEST = RESULTS / "step_25_2_dataset_manifest.json"
SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
DEFAULT_OUTPUT = RESULTS / "step_25_2_dataset_evaluation.json"
EXPERT_SHA256 = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain one JSON object")
    return value


def load_samples() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise AssertionError("Sample index contains a non-object row")
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def result_metrics(run: dict[str, Any]) -> dict[str, float]:
    log_path = ROOT / run["output_directory"] / "run.log"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = re.findall(r"RESULT_METRICS\s+([^\r\n]+)", text)
    if not lines:
        raise AssertionError(f"No RESULT_METRICS in {log_path}")
    values: dict[str, float] = {}
    for token in lines[-1].split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        try:
            values[key] = float(value)
        except ValueError:
            continue
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checks: list[str] = []

    def require(condition: bool, name: str) -> None:
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    protocol = load_json(PROTOCOL)
    runs = load_json(RUN_MANIFEST)
    dataset = load_json(DATASET_MANIFEST)
    samples = load_samples()

    require(
        protocol["schema"] == "step_25_2_collection_protocol_v2",
        "collection_protocol_v2",
    )
    require(
        protocol["status"] == "adopted_before_step_25_2_execution",
        "protocol_frozen_before_collection",
    )
    require(
        "cannot truthfully provide empty-bay learning samples"
        in protocol["amendment_reason"],
        "fault_sample_contradiction_recorded",
    )
    require(
        protocol["unchanged_contracts"]["expert_sha256"] == EXPERT_SHA256,
        "expert_hash_frozen",
    )
    require(
        protocol["unchanged_contracts"][
            "minimum_unique_observations_total"
        ]
        == 320,
        "minimum_320_unchanged",
    )
    require(
        protocol["unchanged_contracts"]["split_counts"]
        == {"train": 12, "validation": 4, "test": 4},
        "condition_split_12_4_4",
    )
    require(
        protocol["unchanged_contracts"]["test_set_sealed_before_collection"],
        "test_sealed_before_collection",
    )
    demonstrations = protocol["demonstration_conditions"]
    fault_cases = protocol["system_fault_cases"]
    require(len(demonstrations) == 20, "twenty_demonstration_conditions")
    require(len(fault_cases) == 2, "two_system_fault_cases")
    require(
        len({row["condition_id"] for row in demonstrations}) == 20,
        "demonstration_condition_ids_unique",
    )
    require(
        len({row["seed"] for row in demonstrations}) == 20,
        "demonstration_seeds_unique",
    )
    require(
        all(row["role"] == "accepted_demonstration" for row in demonstrations),
        "dataset_conditions_are_demonstrations",
    )
    require(
        all(
            row["minimum_unique_observations"] == 16
            and row["planned_unique_observations"] == 18
            for row in demonstrations
        ),
        "condition_sample_contract_16_18",
    )
    require(
        all(
            float(row["cli_perturbations"][
                "bay_body_translation_error_mm"
            ][0])
            == 0.0
            for row in demonstrations
        ),
        "bay_x_perturbation_zero",
    )
    train_yz = {
        tuple(row["cli_perturbations"]["bay_body_translation_error_mm"][1:])
        for row in demonstrations
        if row["split"] == "train"
    }
    test_yz = {
        tuple(row["cli_perturbations"]["bay_body_translation_error_mm"][1:])
        for row in demonstrations
        if row["split"] == "test"
    }
    require(not train_yz & test_yz, "test_yz_combinations_unseen")
    require(
        {
            row["condition_id"]
            for row in demonstrations
            if row["split"] == "test"
        }
        == {
            "test_unseen_y_pos_0p60_z_neg_0p20",
            "test_unseen_y_neg_0p60_z_pos_0p20",
            "test_unseen_y_pos_0p55_z_pos_0p16",
            "test_unseen_y_neg_0p55_z_neg_0p16",
        },
        "sealed_test_condition_ids",
    )
    require(
        all(row["role"] == "accepted_demonstration" for row in demonstrations if row["split"] == "test"),
        "test_dataset_contains_only_valid_demonstrations",
    )
    require(
        all(not row["dataset_sample_required"] for row in fault_cases),
        "fault_cases_not_misrepresented_as_samples",
    )
    require(runs["complete"], "collection_manifest_complete")
    require(runs["expert_sha256"] == EXPERT_SHA256, "executed_expert_hash")
    require(
        runs["protocol_sha256"] == sha256(PROTOCOL),
        "executed_protocol_hash",
    )
    run_rows = runs["runs"]
    require(len(run_rows) == 22, "twenty_two_safe_executions")
    require(
        len({row["condition_id"] for row in run_rows}) == 22,
        "execution_condition_ids_unique",
    )
    require(
        all(not row["timed_out"] for row in run_rows),
        "no_execution_timeout",
    )
    require(
        all(not row["unsafe_text_detected"] for row in run_rows),
        "no_unsafe_execution_text",
    )
    require(
        all(row["result"] != "MISSING" for row in run_rows),
        "all_executions_have_result",
    )
    demo_runs = {
        row["condition_id"]: row
        for row in run_rows
        if row["role"] == "accepted_demonstration"
    }
    fault_runs = {
        row["condition_id"]: row
        for row in run_rows
        if row["role"] == "fail_closed_test"
    }
    require(len(demo_runs) == 20, "twenty_demo_runs")
    require(len(fault_runs) == 2, "two_fault_runs")
    demo_metrics = {
        condition_id: result_metrics(run)
        for condition_id, run in demo_runs.items()
    }
    require(
        all(run["result"] == "SUCCESS" for run in demo_runs.values()),
        "all_demonstration_full_swaps_success",
    )
    require(
        all(values["new_battery_seated"] == 1.0 for values in demo_metrics.values()),
        "all_demonstration_new_batteries_seated",
    )
    require(
        all(values["max_lateral_force_n"] == 0.0 for values in demo_metrics.values()),
        "all_demonstration_insertion_lateral_force_zero",
    )
    for metric_name in (
        "max_gripper_bay_force_n",
        "max_battery_carrier_force_n",
        "max_gripper_carrier_force_n",
        "max_robot_carrier_force_n",
    ):
        require(
            all(values[metric_name] == 0.0 for values in demo_metrics.values()),
            f"all_demonstration_{metric_name}_zero",
        )
    require(
        all(values["max_axial_force_n"] < 30.0 for values in demo_metrics.values()),
        "all_demonstration_axial_force_below_abort_limit",
    )
    require(
        all(
            values["wrist_route_all_per_frame_control_zero"] == 1.0
            for values in demo_metrics.values()
        ),
        "all_runtime_frame_control_zero_metrics",
    )
    require(
        dataset["schema"] == "step_25_2_lfd_dataset_manifest_v1",
        "dataset_manifest_schema",
    )
    require(dataset["status"] == "curated", "dataset_status_curated")
    require(dataset["condition_count"] == 20, "dataset_condition_count")
    require(dataset["sample_count"] == 360, "dataset_sample_count_360")
    require(
        dataset["split_sample_counts"]
        == {"train": 216, "validation": 72, "test": 72},
        "dataset_split_samples_216_72_72",
    )
    require(
        dataset["protocol_sha256"] == sha256(PROTOCOL),
        "dataset_protocol_hash",
    )
    require(
        dataset["collection_run_manifest_sha256"] == sha256(RUN_MANIFEST),
        "dataset_run_manifest_hash",
    )
    require(
        dataset["sample_index_sha256"] == sha256(SAMPLES),
        "dataset_sample_index_hash",
    )
    isolation = dataset["truth_isolation"]
    require(
        isolation["model_input_is_explicit_allowlist"],
        "explicit_model_input_allowlist",
    )
    require(
        not isolation["environment_truth_available_to_model"],
        "environment_truth_hidden",
    )
    require(
        isolation["split_and_condition_metadata_outside_model_input"],
        "split_metadata_outside_model_input",
    )
    require(
        not isolation["projected_overlays_indexed_as_model_input"],
        "overlays_excluded",
    )
    require(
        not isolation["runtime_object_pose_indexed_as_model_input"],
        "runtime_pose_excluded",
    )
    require(not dataset["learned_output_controls_robot"], "learning_no_control")
    require(not dataset["video_created"], "no_video")
    require(len(samples) == 360, "sample_rows_360")
    require(
        len({row["sample_id"] for row in samples}) == 360,
        "sample_ids_unique",
    )
    pairs = [
        (
            row["model_input"]["rgb_sha256"],
            row["model_input"]["depth_sha256"],
        )
        for row in samples
    ]
    require(len(set(pairs)) == 360, "rgb_depth_pairs_unique")
    forbidden_keys = {
        "actual_bay_body_translation_error_mm",
        "actual_battery_bay_position_world_m",
        "runtime_object_pose",
        "projected_target_or_audit_overlay",
        "injected_perturbation_configuration",
        "expert_label_or_future_frame",
        "split_assignment_encoded_as_feature",
        "condition_id",
        "split",
    }
    require(
        all(
            forbidden_keys.isdisjoint(row["model_input"])
            for row in samples
        ),
        "forbidden_keys_absent_from_model_input",
    )
    require(
        all(
            row["expert_target"]["expert_sha256"] == EXPERT_SHA256
            for row in samples
        ),
        "all_labels_use_frozen_expert",
    )
    require(
        {
            row["expert_target"]["classification"] for row in samples
        }
        == {"accept", "reject"},
        "accepted_and_rejected_labels_present",
    )
    require(
        sum(
            row["expert_target"]["classification"] == "accept"
            for row in samples
        )
        == dataset["accepted_sample_count"],
        "accepted_label_count_matches_manifest",
    )
    require(
        sum(
            row["expert_target"]["classification"] == "reject"
            for row in samples
        )
        == dataset["rejected_sample_count"],
        "rejected_label_count_matches_manifest",
    )
    require(
        all(
            row["expert_target"]["correction_yz_mm"] == [0.0, 0.0]
            for row in samples
            if row["expert_target"]["classification"] == "reject"
        ),
        "all_rejected_samples_have_zero_target",
    )
    require(
        all(
            row["expert_target"]["source"]
            == (
                "runtime.visual_preentry_application."
                "aggregated_correction_yz_mm"
            )
            for row in samples
            if row["expert_target"]["classification"] == "accept"
        ),
        "all_accepted_samples_use_frozen_aggregate",
    )
    require(
        all(
            max(
                abs(float(value))
                for value in row["expert_target"]["correction_yz_mm"]
            )
            <= 1.0
            and math.hypot(
                *[
                    float(value)
                    for value in row["expert_target"][
                        "correction_yz_mm"
                    ]
                ]
            )
            <= 1.5
            for row in samples
        ),
        "all_expert_targets_within_frozen_output_limits",
    )
    require(
        all(
            not row["safety_attestation"]["frame_applied_to_control"]
            and row["safety_attestation"][
                "frame_applied_control_correction_world_m"
            ]
            == [0.0, 0.0, 0.0]
            and not row["safety_attestation"][
                "learned_output_controls_robot"
            ]
            and not row["safety_attestation"][
                "environment_truth_available_to_model"
            ]
            for row in samples
        ),
        "all_sample_control_and_truth_attestations",
    )
    require(
        all(
            len(row["model_input"]["spatial_temporal_gate_feature_vector"])
            == len(dataset["feature_names"])
            for row in samples
        ),
        "feature_vector_lengths",
    )
    require(
        not {
            "suggested_correction_y_mm",
            "suggested_correction_z_mm",
            "suggested_correction_norm_mm",
            "expert_correction_y_mm",
            "expert_correction_z_mm",
        }
        & set(dataset["feature_names"]),
        "expert_recommendation_and_label_values_excluded_from_features",
    )
    require(
        all(
            all(
                math.isfinite(float(value))
                for value in row["model_input"][
                    "spatial_temporal_gate_feature_vector"
                ]
            )
            for row in samples
        ),
        "all_features_finite",
    )
    per_condition: dict[str, list[dict[str, Any]]] = {}
    for row in samples:
        metadata = row["group_metadata_not_model_input"]
        per_condition.setdefault(metadata["condition_id"], []).append(row)
    require(len(per_condition) == 20, "sample_conditions_20")
    require(
        all(len(rows_for_condition) == 18 for rows_for_condition in per_condition.values()),
        "eighteen_samples_per_condition",
    )
    require(
        all(
            sum(
                row["expert_target"]["classification"] == "accept"
                for row in rows_for_condition
            )
            >= 10
            for rows_for_condition in per_condition.values()
        ),
        "at_least_ten_accepted_samples_per_condition",
    )
    split_condition_sets = {
        split: {
            row["group_metadata_not_model_input"]["condition_id"]
            for row in samples
            if row["group_metadata_not_model_input"]["split"] == split
        }
        for split in ("train", "validation", "test")
    }
    require(
        [len(split_condition_sets[name]) for name in ("train", "validation", "test")]
        == [12, 4, 4],
        "split_condition_counts",
    )
    require(
        not (
            split_condition_sets["train"] & split_condition_sets["validation"]
            or split_condition_sets["train"] & split_condition_sets["test"]
            or split_condition_sets["validation"] & split_condition_sets["test"]
        ),
        "condition_splits_disjoint",
    )
    image_checks = 0
    for row in samples:
        model_input = row["model_input"]
        rgb_path = ROOT / model_input["rgb_path"]
        depth_path = ROOT / model_input["depth_mm_path"]
        require(rgb_path.is_file(), f"rgb_exists_{row['sample_id']}")
        require(depth_path.is_file(), f"depth_exists_{row['sample_id']}")
        require(
            sha256(rgb_path) == model_input["rgb_sha256"],
            f"rgb_hash_{row['sample_id']}",
        )
        require(
            sha256(depth_path) == model_input["depth_sha256"],
            f"depth_hash_{row['sample_id']}",
        )
        with Image.open(rgb_path) as rgb:
            require(
                rgb.size == (640, 480) and rgb.mode == "RGB",
                f"rgb_shape_mode_{row['sample_id']}",
            )
        with Image.open(depth_path) as depth:
            require(
                depth.size == (640, 480) and depth.mode in {"I;16", "I"},
                f"depth_shape_mode_{row['sample_id']}",
            )
        image_checks += 2
    for condition in demonstrations:
        run = demo_runs[condition["condition_id"]]
        runtime_path = (
            ROOT / run["output_directory"] / "step_25_2_runtime.json"
        )
        require(runtime_path.is_file(), f"runtime_{condition['condition_id']}")
        runtime = load_json(runtime_path)
        condition_manifest_row = next(
            row
            for row in dataset["conditions"]
            if row["condition_id"] == condition["condition_id"]
        )
        require(
            condition_manifest_row["runtime_sha256"] == sha256(runtime_path),
            f"runtime_hash_{condition['condition_id']}",
        )
        require(
            runtime["visual_preentry_application"]["accepted"],
            f"accepted_expert_{condition['condition_id']}",
        )
        require(
            runtime["summary"]["frame_count"] == 18
            and runtime["summary"]["unique_rgb_frame_count"] == 18,
            f"unique_runtime_frames_{condition['condition_id']}",
        )
        require(
            runtime["summary"]["all_per_frame_control_outputs_zero"],
            f"runtime_frame_control_zero_{condition['condition_id']}",
        )
        require(
            not runtime["ground_truth_accessed"],
            f"runtime_truth_hidden_{condition['condition_id']}",
        )
    stale = fault_runs["test_fault_stale_200ms"]
    stale_runtime = load_json(
        ROOT / stale["output_directory"] / "step_25_2_runtime.json"
    )
    require(
        not stale_runtime["visual_preentry_application"]["accepted"],
        "stale_fault_rejected",
    )
    require(
        stale_runtime["visual_preentry_application"][
            "aggregated_correction_yz_mm"
        ]
        == [0.0, 0.0],
        "stale_fault_zero_correction",
    )
    require(
        stale_runtime["summary"]["all_per_frame_control_outputs_zero"],
        "stale_fault_all_frame_control_zero",
    )
    hand_eye = fault_runs["test_fault_reported_hand_eye_translation"]
    require(
        "pre-contact control gate" in hand_eye["result"],
        "hand_eye_fault_precontact_rejection",
    )
    require(
        not hand_eye["unsafe_text_detected"],
        "hand_eye_fault_no_unsafe_text",
    )
    fault_evidence_hashes: dict[str, dict[str, str]] = {}
    for condition_id, run in fault_runs.items():
        output_directory = ROOT / run["output_directory"]
        paths = [output_directory / "run.log"]
        runtime_path = output_directory / "step_25_2_runtime.json"
        if runtime_path.is_file():
            paths.append(runtime_path)
        fault_evidence_hashes[condition_id] = {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in paths
        }

    payload = {
        "stage": "learning_data",
        "step": "25.2",
        "date": "2026-07-30",
        "result": "PASS",
        "check_count": len(checks),
        "checks": checks,
        "demonstration_condition_count": 20,
        "sample_count": 360,
        "accepted_sample_count": dataset["accepted_sample_count"],
        "rejected_sample_count": dataset["rejected_sample_count"],
        "split_sample_counts": {"train": 216, "validation": 72, "test": 72},
        "system_fault_count": 2,
        "system_fault_evidence_hashes": fault_evidence_hashes,
        "full_swap_success_count": sum(
            run["result"] == "SUCCESS" for run in demo_runs.values()
        ),
        "unsafe_execution_count": sum(
            run["unsafe_text_detected"] for run in run_rows
        ),
        "maximum_axial_force_n": round(
            max(values["max_axial_force_n"] for values in demo_metrics.values()),
            6,
        ),
        "maximum_insertion_lateral_force_n": round(
            max(
                values["max_lateral_force_n"]
                for values in demo_metrics.values()
            ),
            6,
        ),
        "maximum_noninterface_contact_force_n": round(
            max(
                values[metric_name]
                for values in demo_metrics.values()
                for metric_name in (
                    "max_gripper_bay_force_n",
                    "max_battery_carrier_force_n",
                    "max_gripper_carrier_force_n",
                    "max_robot_carrier_force_n",
                )
            ),
            6,
        ),
        "image_asset_checks": image_checks,
        "data_truth_isolated": True,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    write_json(args.output, payload)
    print(
        "STEP_25_2_DATASET_EVALUATION: PASS "
        f"({len(checks)} checks, 20 conditions, 360 samples, "
        f"{image_checks} RGB/depth asset checks, 2 system faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
