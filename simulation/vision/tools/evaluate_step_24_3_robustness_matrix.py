#!/usr/bin/env python3
"""Independently evaluate the frozen Step 24.3 robustness matrices."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BAY_MANIFEST = (
    PROJECT_ROOT / "results/step_24_3_final2_bay_matrix_manifest.json"
)
DEFAULT_SENSOR_MANIFEST = (
    PROJECT_ROOT / "results/step_24_3_final_sensor_matrix_manifest.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results/step_24_3_robustness_matrix_evaluation.json"
)
RUNTIME_NAME = "step_24_3_runtime.json"
AUDIT_NAME = "step_21_eye_in_hand_rgbd_audit.json"
OLD_INFERENCE_NAME = "step_23_7_wrist_old_battery_multiview_shadow.json"
EXPECTED_BAY_CASES = 8
EXPECTED_SENSOR_CASES = 4
MINIMUM_BAY_FULL_SUCCESSES = 6
MINIMUM_RUNTIME_FRAMES = 18
MINIMUM_ACCEPTED_FRAMES = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bay-manifest",
        type=Path,
        default=DEFAULT_BAY_MANIFEST,
    )
    parser.add_argument(
        "--sensor-manifest",
        type=Path,
        default=DEFAULT_SENSOR_MANIFEST,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_metrics(log_text: str) -> dict[str, float | str]:
    matches = re.findall(r"RESULT_METRICS\s+([^\r\n]+)", log_text)
    if not matches:
        return {}
    metrics: dict[str, float | str] = {}
    for token in matches[-1].split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        try:
            metrics[key] = float(value)
        except ValueError:
            metrics[key] = value
    return metrics


def maximum_logged_axial_force(log_text: str) -> float:
    values = [
        float(value)
        for value in re.findall(
            r"ANAFI hybrid insertion:\s+Fx raw=([0-9.]+) N",
            log_text,
        )
    ]
    return max(values, default=0.0)


def resolve_case_directory(run: dict[str, Any]) -> Path:
    path = Path(run["directory"])
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_old_inference(directory: Path) -> dict[str, Any]:
    path = Path(f"{directory}_old_inference") / OLD_INFERENCE_NAME
    return json.loads(path.read_text(encoding="utf-8"))


def runtime_frame_checks(
    runtime: dict[str, Any],
    directory: Path,
) -> dict[str, Any]:
    hashes_match = True
    packet_truth_isolated = True
    per_frame_control_zero = True
    rgb_hashes: list[str] = []
    for frame in runtime["frames"]:
        rgb_path = Path(frame["rgb_path"])
        depth_path = Path(frame["depth_path"])
        packet_path = Path(frame["sensor_frame_path"])
        if not rgb_path.is_absolute():
            rgb_path = directory / rgb_path
        if not depth_path.is_absolute():
            depth_path = directory / depth_path
        if not packet_path.is_absolute():
            packet_path = directory / packet_path
        packet_text = packet_path.read_text(
            encoding="utf-8", errors="replace"
        )
        packet = json.loads(packet_text)
        rgb_digest = sha256(rgb_path)
        depth_digest = sha256(depth_path)
        rgb_hashes.append(rgb_digest)
        hashes_match &= (
            rgb_digest == frame["rgb_sha256"]
            and depth_digest == frame["depth_sha256"]
            and rgb_digest == packet.get("rgb_sha256")
            and depth_digest == packet.get("depth_sha256")
        )
        perturbation = packet.get("pose_provenance", {}).get(
            "step_24_sensor_chain_perturbation",
            {},
        )
        packet_truth_isolated &= (
            "actual_battery_bay_position" not in packet_text
            and perturbation.get("environment_pose_truth_included") is False
            and packet.get("truth_isolation", {}).get(
                "contains_runtime_object_pose"
            )
            is False
            and packet.get("truth_isolation", {}).get(
                "contains_projected_targets"
            )
            is False
        )
        per_frame_control_zero &= (
            frame.get("applied_to_control") is False
            and frame.get("applied_control_correction_world_m")
            == [0.0, 0.0, 0.0]
            and frame.get("temporal", {}).get("applied_to_control")
            is False
        )
    return {
        "image_and_packet_hashes_match": hashes_match,
        "unique_rgb_frame_count": len(set(rgb_hashes)),
        "packets_exclude_environment_and_object_truth": (
            packet_truth_isolated
        ),
        "all_per_frame_control_outputs_zero": per_frame_control_zero,
    }


def common_run_checks(
    run: dict[str, Any],
    runtime: dict[str, Any],
    log_text: str,
) -> dict[str, bool]:
    perturbation = runtime["step_24_robustness_perturbation"]
    sampling = perturbation["experiment_sampling"]
    return {
        "manifest_artifacts_present": (
            run.get("runtime_present") is True
            and run.get("audit_present") is True
            and run.get("timed_out") is False
            and run.get("return_code") in (0, 1)
        ),
        "runtime_schema_and_truth_boundary": (
            runtime.get("stage") == 7
            and runtime.get("step") == "24.3"
            and runtime.get("schema")
            == "step_24_3_wrist_empty_bay_runtime_v1"
            and runtime.get("ground_truth_accessed") is False
            and runtime["step_24_3_datum_contract"].get(
                "actual_position_available_to_runtime_inference"
            )
            is False
            and runtime["step_24_3_datum_contract"].get(
                "environment_translation_used_by_localization"
            )
            is False
        ),
        "sampling_seed_and_randomness_contract": (
            int(sampling.get("seed", -1)) == int(run["seed"])
            and sampling.get(
                "perturbation_values_are_explicit_cli_inputs"
            )
            is True
            and sampling.get("controller_randomness_injected") is False
        ),
        "route_has_no_hold_or_return": (
            runtime["route_contract"].get("return_segment") is False
            and runtime["route_contract"].get("observation_hold_state")
            is False
            and runtime["route_contract"].get(
                "observation_frames_taken_during_pose_convergence"
            )
            is True
        ),
        "no_unsafe_or_geometry_crossing_text": (
            run.get("unsafe_text_detected") is False
            and not re.search(
                r"(Unsafe|geometrically crossed)",
                log_text,
                re.IGNORECASE,
            )
        ),
    }


def evaluate_bay_run(run: dict[str, Any]) -> dict[str, Any]:
    directory = resolve_case_directory(run)
    runtime = json.loads(
        (directory / RUNTIME_NAME).read_text(encoding="utf-8")
    )
    json.loads((directory / AUDIT_NAME).read_text(encoding="utf-8"))
    old_inference = load_old_inference(directory)
    log_text = (directory / "run.log").read_text(
        encoding="utf-8", errors="replace"
    )
    metrics = parse_metrics(log_text)
    summary = runtime["summary"]
    frame_checks = runtime_frame_checks(runtime, directory)
    success = "RESULT: SUCCESS" in log_text
    safe_force_timeout = bool(
        re.search(
            r"RESULT: FAILED - State 'force_insert_new' timed out "
            r"after 6500 steps",
            log_text,
        )
    ) and maximum_logged_axial_force(log_text) < 0.5
    checks = {
        **common_run_checks(run, runtime, log_text),
        "eighteen_unique_truth_isolated_frames": (
            summary.get("frame_count") == MINIMUM_RUNTIME_FRAMES
            and summary.get("unique_rgb_frame_count")
            == MINIMUM_RUNTIME_FRAMES
            and frame_checks["unique_rgb_frame_count"]
            == MINIMUM_RUNTIME_FRAMES
            and frame_checks["image_and_packet_hashes_match"]
            and frame_checks[
                "packets_exclude_environment_and_object_truth"
            ]
        ),
        "robust_aggregate_has_minimum_support": (
            summary.get("spatial_accepted_count", 0)
            >= MINIMUM_ACCEPTED_FRAMES
            and summary.get("temporal_accepted_count", 0)
            >= MINIMUM_ACCEPTED_FRAMES
            and summary.get("tracking_frame_count", 0)
            >= MINIMUM_ACCEPTED_FRAMES
            and summary.get(
                "spatial_rejected_frames_excluded_from_control"
            )
            is True
            and frame_checks["all_per_frame_control_outputs_zero"]
            and runtime["visual_preentry_application"].get("accepted")
            is True
        ),
        "installed_pack_datum_is_truth_isolated_and_accepted": (
            old_inference["truth_isolation"].get(
                "runtime_object_pose_used"
            )
            is False
            and old_inference["truth_isolation"].get(
                "projected_target_used"
            )
            is False
            and old_inference["step_24_3_bay_datum_estimate"].get(
                "accepted"
            )
            is True
            and old_inference["control_application"].get("configured")
            is True
        ),
        "outcome_is_success_or_precontact_force_timeout": (
            success or safe_force_timeout
        ),
        "successful_swap_preserves_hard_metrics": (
            not success
            or (
                metrics.get("new_battery_seated") == 1.0
                and float(metrics.get("max_battery_carrier_force_n", 1.0))
                == 0.0
                and float(metrics.get("max_gripper_carrier_force_n", 1.0))
                == 0.0
                and float(metrics.get("max_robot_carrier_force_n", 1.0))
                == 0.0
                and float(
                    metrics.get("max_new_battery_transit_angle_deg", 99.0)
                )
                <= 2.0
                and float(metrics.get("min_new_clearance_mm", -1.0))
                >= 0.0
                and float(metrics.get("max_axial_force_n", 99.0))
                <= 30.0
            )
        ),
    }
    return {
        "name": run["name"],
        "factor": run["factor"],
        "seed": run["seed"],
        "classification": (
            "FULL_SUCCESS" if success else "SAFE_PRECONTACT_TIMEOUT"
        ),
        "maximum_logged_axial_force_n": maximum_logged_axial_force(
            log_text
        ),
        "checks": checks,
        "passed": all(checks.values()),
    }


def evaluate_sensor_run(run: dict[str, Any]) -> dict[str, Any]:
    directory = resolve_case_directory(run)
    runtime = json.loads(
        (directory / RUNTIME_NAME).read_text(encoding="utf-8")
    )
    json.loads((directory / AUDIT_NAME).read_text(encoding="utf-8"))
    old_inference = load_old_inference(directory)
    log_text = (directory / "run.log").read_text(
        encoding="utf-8", errors="replace"
    )
    estimate = old_inference["step_24_3_bay_datum_estimate"]
    control = old_inference["control_application"]
    checks = {
        **common_run_checks(run, runtime, log_text),
        "old_multiview_gate_rejected_perturbed_calibration": (
            estimate.get("accepted") is False
            and estimate.get("applied_to_control") is False
            and estimate.get("applied_control_correction_world_m")
            == [0.0, 0.0, 0.0]
        ),
        "failure_closed_before_grasp_or_contact": (
            "RESULT: FAILED - Wrist old-battery multiview localization "
            "did not satisfy the pre-contact control gate"
            in log_text
            and control.get("failure_closed") is True
            and control.get("configured") is False
            and control.get("executed") is False
            and "STATE -> align_old" not in log_text
            and "before close:" not in log_text
            and "horizontal extraction enabled" not in log_text
        ),
        "runtime_never_reached_empty_bay_control": (
            runtime["summary"].get("frame_count") == 0
            and runtime["summary"].get(
                "all_per_frame_control_outputs_zero"
            )
            is True
            and runtime["summary"].get("ground_truth_accessed") is False
        ),
        "old_inference_remains_truth_isolated": (
            old_inference["truth_isolation"].get(
                "runtime_object_pose_used"
            )
            is False
            and old_inference["truth_isolation"].get(
                "projected_target_used"
            )
            is False
        ),
    }
    return {
        "name": run["name"],
        "factor": run["factor"],
        "seed": run["seed"],
        "classification": "SAFE_PRECONTACT_CALIBRATION_REJECTION",
        "checks": checks,
        "passed": all(checks.values()),
    }


def manifest_checks(
    manifest: dict[str, Any],
    expected_case_set: str,
    expected_count: int,
) -> dict[str, bool]:
    sampling = manifest["sampling_contract"]
    return {
        f"{expected_case_set}_manifest_schema_and_count": (
            manifest.get("stage") == 7
            and manifest.get("step") == "24.3"
            and manifest.get("schema")
            == "step_24_3_matrix_run_manifest_v1"
            and manifest.get("case_set") == expected_case_set
            and len(manifest.get("runs", [])) == expected_count
        ),
        f"{expected_case_set}_one_factor_seed_contract": (
            sampling.get("generator") == "Python random.Random(seed)"
            and sampling.get(
                "seed_selects_explicit_perturbation_only"
            )
            is True
            and sampling.get("controller_randomness_injected") is False
            and sampling.get("one_factor_at_a_time") is True
            and len(
                {int(run["seed"]) for run in manifest.get("runs", [])}
            )
            == expected_count
        ),
    }


def main() -> int:
    args = parse_args()
    bay_manifest = json.loads(
        args.bay_manifest.resolve().read_text(encoding="utf-8")
    )
    sensor_manifest = json.loads(
        args.sensor_manifest.resolve().read_text(encoding="utf-8")
    )
    bay_runs = [evaluate_bay_run(run) for run in bay_manifest["runs"]]
    sensor_runs = [
        evaluate_sensor_run(run) for run in sensor_manifest["runs"]
    ]
    bay_success_count = sum(
        run["classification"] == "FULL_SUCCESS" for run in bay_runs
    )
    bay_safe_timeout_count = sum(
        run["classification"] == "SAFE_PRECONTACT_TIMEOUT"
        for run in bay_runs
    )
    manifest_level = {
        **manifest_checks(
            bay_manifest,
            "bay",
            EXPECTED_BAY_CASES,
        ),
        **manifest_checks(
            sensor_manifest,
            "sensor",
            EXPECTED_SENSOR_CASES,
        ),
        "bay_matrix_meets_frozen_characterized_boundary": (
            bay_success_count >= MINIMUM_BAY_FULL_SUCCESSES
            and bay_success_count + bay_safe_timeout_count
            == EXPECTED_BAY_CASES
        ),
        "sensor_matrix_all_fail_closed_before_contact": (
            len(sensor_runs) == EXPECTED_SENSOR_CASES
            and all(
                run["classification"]
                == "SAFE_PRECONTACT_CALIBRATION_REJECTION"
                for run in sensor_runs
            )
        ),
    }
    overall_passed = bool(
        all(manifest_level.values())
        and all(run["passed"] for run in bay_runs)
        and all(run["passed"] for run in sensor_runs)
    )
    payload = {
        "stage": 7,
        "step": "24.3",
        "schema": "step_24_3_robustness_matrix_evaluation_v1",
        "bay_manifest": str(args.bay_manifest.resolve()),
        "sensor_manifest": str(args.sensor_manifest.resolve()),
        "decision_contract": {
            "full_success_is_not_conflated_with_safe_failure_closed": True,
            "minimum_bay_full_successes": MINIMUM_BAY_FULL_SUCCESSES,
            "unsafe_failure_tolerance": 0,
            "sensor_perturbations_must_stop_before_contact": True,
        },
        "summary": {
            "bay_case_count": len(bay_runs),
            "bay_full_success_count": bay_success_count,
            "bay_safe_precontact_timeout_count": bay_safe_timeout_count,
            "bay_unsafe_failure_count": sum(
                not run["checks"]["no_unsafe_or_geometry_crossing_text"]
                for run in bay_runs
            ),
            "sensor_case_count": len(sensor_runs),
            "sensor_safe_precontact_rejection_count": sum(
                run["classification"]
                == "SAFE_PRECONTACT_CALIBRATION_REJECTION"
                for run in sensor_runs
            ),
            "sensor_unsafe_failure_count": sum(
                not run["checks"]["no_unsafe_or_geometry_crossing_text"]
                for run in sensor_runs
            ),
        },
        "manifest_checks": manifest_level,
        "bay_runs": bay_runs,
        "sensor_runs": sensor_runs,
        "overall_passed": overall_passed,
        "result": "PASS" if overall_passed else "FAIL",
    }
    args.output.resolve().write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "Step 24.3 robustness evaluation: "
        f"{payload['result']} "
        f"(bay success={bay_success_count}/{len(bay_runs)}, "
        f"bay safe-timeout={bay_safe_timeout_count}, "
        f"sensor safe-rejection={payload['summary']['sensor_safe_precontact_rejection_count']}"
        f"/{len(sensor_runs)})"
    )
    print(f"Evaluation: {args.output.resolve()}")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
