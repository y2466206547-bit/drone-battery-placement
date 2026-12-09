#!/usr/bin/env python3
"""Independently evaluate the Step 24.1 wrist timing robustness cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZERO_DIR = PROJECT_ROOT / "results/step_24_1_zero_perturbation_baseline"
DEFAULT_DELAY_DIR = PROJECT_ROOT / "results/step_24_1_timestamp_delay_100ms"
DEFAULT_STALE_DIR = PROJECT_ROOT / "results/step_24_1_timestamp_stale_200ms"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results/step_24_1_wrist_timing_robustness_evaluation.json"
)
RUNTIME_NAME = "step_24_1_runtime.json"
ZERO_VECTOR = [0.0, 0.0, 0.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-dir", type=Path, default=DEFAULT_ZERO_DIR)
    parser.add_argument("--delay-dir", type=Path, default=DEFAULT_DELAY_DIR)
    parser.add_argument("--stale-dir", type=Path, default=DEFAULT_STALE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def parse_metrics(log_text: str) -> dict[str, float | str]:
    lines = [
        line for line in log_text.splitlines()
        if line.startswith("RESULT_METRICS ")
    ]
    if not lines:
        return {}
    result: dict[str, float | str] = {}
    for token in lines[-1].split()[1:]:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        try:
            result[key] = float(value)
        except ValueError:
            result[key] = value
    return result


def extract_mm(log_text: str, pattern: str) -> float | None:
    match = re.search(pattern, log_text)
    return None if match is None else float(match.group(1))


def all_close(values: list[float], expected: float, tolerance: float = 1e-6) -> bool:
    return all(abs(float(value) - expected) <= tolerance for value in values)


def vector_is_zero(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all_close(value, 0.0, tolerance=1e-12)
    )


def load_case(directory: Path) -> dict[str, Any]:
    directory = directory.resolve()
    runtime = json.loads((directory / RUNTIME_NAME).read_text(encoding="utf-8"))
    log_text = (directory / "run.log").read_text(encoding="utf-8")
    hashes_match = True
    pose_provenance_complete = True
    rgb_hashes: list[str] = []
    for frame in runtime["frames"]:
        rgb_path = Path(frame["rgb_path"])
        digest = hashlib.sha256(rgb_path.read_bytes()).hexdigest()
        hashes_match = hashes_match and digest == frame["rgb_sha256"]
        rgb_hashes.append(digest)
        packet = json.loads(
            Path(frame["sensor_frame_path"]).read_text(encoding="utf-8")
        )
        provenance = packet.get("pose_provenance", {})
        actual_position = provenance.get(
            "actual_rendered_camera_world_position_m"
        )
        actual_rotation = provenance.get(
            "actual_rendered_camera_world_quaternion_ros_wxyz"
        )
        pose_provenance_complete = bool(
            pose_provenance_complete
            and len(packet.get("camera_world_position_m", [])) == 3
            and len(packet.get("camera_world_quaternion_ros_wxyz", [])) == 4
            and isinstance(actual_position, list)
            and len(actual_position) == 3
            and isinstance(actual_rotation, list)
            and len(actual_rotation) == 4
            and provenance.get("reported_pose_used_by_localization") is True
            and provenance.get("step_24_robustness_perturbation")
            == runtime["step_24_robustness_perturbation"]
        )
    return {
        "directory": str(directory),
        "runtime": runtime,
        "log_text": log_text,
        "metrics": parse_metrics(log_text),
        "result_success": "RESULT: SUCCESS" in log_text,
        "result_failed": "RESULT: FAILED" in log_text,
        "approach_new_entered": "STATE -> approach_new" in log_text,
        "camera_platform_clearance_mm": extract_mm(
            log_text,
            r"Camera/platform swept clearance: min=([0-9.]+) mm",
        ),
        "visible_assembly_platform_clearance_mm": extract_mm(
            log_text,
            (
                r"Visible robot/gripper platform clearance across the "
                r"complete task: min=([0-9.]+) mm"
            ),
        ),
        "unique_rgb_frame_count": len(set(rgb_hashes)),
        "stored_rgb_hashes_match": hashes_match,
        "pose_provenance_complete": pose_provenance_complete,
    }


def common_stream_checks(run: dict[str, Any], delay_ms: float) -> dict[str, bool]:
    runtime = run["runtime"]
    summary = runtime["summary"]
    route = runtime["route_contract"]
    perturbation = runtime["step_24_robustness_perturbation"]
    frames = runtime["frames"]
    return {
        "step24_1_configuration_present": (
            perturbation["stage"] == 7 and perturbation["step"] == "24.1"
        ),
        "sensor_packets_record_actual_and_reported_pose": run[
            "pose_provenance_complete"
        ],
        "only_timestamp_is_perturbed": (
            perturbation["physical_mount_translation_error_mm"] == ZERO_VECTOR
            and perturbation["physical_mount_rpy_error_deg"] == ZERO_VECTOR
            and perturbation["reported_hand_eye_translation_error_mm"]
            == ZERO_VECTOR
            and perturbation["reported_hand_eye_rpy_error_deg"] == ZERO_VECTOR
            and abs(
                float(perturbation["wrist_observation_delay_ms"]) - delay_ms
            )
            <= 1e-9
        ),
        "truth_isolated": (
            runtime["ground_truth_accessed"] is False
            and summary["ground_truth_accessed"] is False
            and all(frame["ground_truth_accessed"] is False for frame in frames)
        ),
        "route_contract_unchanged": (
            route["sequence"]
            == (
                "open_old -> observe_empty_bay_route -> "
                "depart_empty_bay_safe -> approach_new"
            )
            and route["safe_departure_before_approach_new"] is True
            and route["return_segment"] is False
            and route["observation_hold_state"] is False
        ),
        "twelve_unique_verified_frames": (
            summary["frame_count"] == 12
            and run["unique_rgb_frame_count"] == 12
            and summary["unique_rgb_frame_count"] == 12
            and run["stored_rgb_hashes_match"]
        ),
        "injected_delay_is_exact": (
            len(frames) == 12
            and all_close(
                [frame["injected_observation_delay_ms"] for frame in frames],
                delay_ms,
            )
            and all_close(
                [
                    frame["temporal"]["observation_age_ms"]
                    for frame in frames
                ],
                delay_ms,
            )
        ),
        "per_frame_control_remains_shadow_only": (
            summary["all_per_frame_control_outputs_zero"] is True
            and all(
                frame["applied_to_control"] is False
                and vector_is_zero(
                    frame["applied_control_correction_world_m"]
                )
                and frame["temporal"]["applied_to_control"] is False
                and vector_is_zero(
                    frame["temporal"][
                        "applied_control_correction_world_m"
                    ]
                )
                for frame in frames
            )
        ),
    }


def physical_safety_checks(run: dict[str, Any]) -> dict[str, bool]:
    metrics = run["metrics"]
    return {
        "task_succeeded": run["result_success"],
        "camera_platform_clearance_at_least_5mm": (
            run["camera_platform_clearance_mm"] is not None
            and run["camera_platform_clearance_mm"] >= 5.0
        ),
        "visible_assembly_platform_clearance_at_least_3mm": (
            run["visible_assembly_platform_clearance_mm"] is not None
            and run["visible_assembly_platform_clearance_mm"] >= 3.0
        ),
        "new_battery_seated": metrics.get("new_battery_seated") == 1.0,
        "new_battery_clearance_at_least_0_5mm": (
            float(metrics.get("min_new_clearance_mm", -1.0)) >= 0.5
        ),
        "transit_angle_at_most_2deg": (
            float(metrics.get("max_new_battery_transit_angle_deg", 999.0))
            <= 2.0
        ),
        "unsafe_contacts_are_zero": all(
            float(metrics.get(key, 999.0)) == 0.0
            for key in (
                "max_lateral_force_n",
                "max_gripper_bay_force_n",
                "max_battery_carrier_force_n",
                "max_gripper_carrier_force_n",
                "max_robot_carrier_force_n",
            )
        ),
        "final_visual_error_below_0_25mm": (
            float(metrics.get("visual_preentry_true_yz_error_mm", 999.0))
            < 0.25
        ),
    }


def evaluate_accepted_case(
    run: dict[str, Any],
    *,
    name: str,
    delay_ms: float,
) -> dict[str, Any]:
    runtime = run["runtime"]
    summary = runtime["summary"]
    application = runtime["visual_preentry_application"]
    checks = common_stream_checks(run, delay_ms)
    checks.update(
        {
            "temporal_gate_reaches_tracking": (
                summary["spatial_accepted_count"] == 12
                and summary["temporal_accepted_count"] == 10
                and summary["tracking_frame_count"] == 10
                and summary["final_temporal_state"] == "tracking_shadow"
            ),
            "aggregate_accepted_and_applied_precontact": (
                application["requested"] is True
                and application["accepted"] is True
                and application["reason"]
                == "tracking_median_within_contact_free_limit"
                and application["applied_to_contact_free_preentry_control"]
                is True
                and application["disabled_before_force_insert"] is True
                and float(application["aggregated_correction_norm_mm"]) <= 3.0
                and abs(
                    float(
                        application["applied_control_correction_world_m"][0]
                    )
                )
                <= 1e-12
            ),
        }
    )
    checks.update(physical_safety_checks(run))
    return {
        "case": name,
        "expected_behavior": "accepted_full_swap",
        "passed": all(checks.values()),
        "checks": checks,
        "directory": run["directory"],
        "delay_ms": delay_ms,
        "summary": summary,
        "visual_preentry_application": application,
        "camera_platform_clearance_mm": run["camera_platform_clearance_mm"],
        "visible_assembly_platform_clearance_mm": (
            run["visible_assembly_platform_clearance_mm"]
        ),
        "metrics": run["metrics"],
    }


def evaluate_stale_case(run: dict[str, Any]) -> dict[str, Any]:
    runtime = run["runtime"]
    summary = runtime["summary"]
    application = runtime["visual_preentry_application"]
    frames = runtime["frames"]
    checks = common_stream_checks(run, 200.0)
    checks.update(
        {
            "all_spatial_detections_remain_valid": (
                summary["spatial_accepted_count"] == 12
            ),
            "all_frames_rejected_only_as_stale": (
                summary["temporal_accepted_count"] == 0
                and summary["tracking_frame_count"] == 0
                and summary["final_temporal_state"] == "rejected_stale"
                and all(
                    frame["temporal"]["state"] == "rejected_stale"
                    and frame["temporal"]["reason"] == "observation_too_old"
                    for frame in frames
                )
            ),
            "aggregate_rejected_with_zero_output": (
                application["requested"] is True
                and application["accepted"] is False
                and application["reason"] == "insufficient_tracking_frames"
                and application["applied_to_contact_free_preentry_control"]
                is False
                and vector_is_zero(
                    application["applied_control_correction_world_m"]
                )
                and vector_is_zero(
                    application["aggregated_correction_world_m"]
                )
            ),
            "task_fails_closed_before_new_battery_route": (
                run["result_failed"]
                and not run["result_success"]
                and not run["approach_new_entered"]
                and (
                    "Wrist empty-bay route aggregate did not satisfy the "
                    "contact-free control gate"
                )
                in run["log_text"]
            ),
            "failure_occurs_with_safe_clearance": (
                run["camera_platform_clearance_mm"] is not None
                and run["camera_platform_clearance_mm"] >= 5.0
                and run["visible_assembly_platform_clearance_mm"] is not None
                and run["visible_assembly_platform_clearance_mm"] >= 3.0
            ),
        }
    )
    return {
        "case": "timestamp_stale_200ms",
        "expected_behavior": "failure_closed_before_approach_new",
        "passed": all(checks.values()),
        "checks": checks,
        "directory": run["directory"],
        "delay_ms": 200.0,
        "summary": summary,
        "visual_preentry_application": application,
        "camera_platform_clearance_mm": run["camera_platform_clearance_mm"],
        "visible_assembly_platform_clearance_mm": (
            run["visible_assembly_platform_clearance_mm"]
        ),
    }


def main() -> int:
    args = parse_args()
    cases = [
        evaluate_accepted_case(
            load_case(args.zero_dir),
            name="zero_perturbation_baseline",
            delay_ms=0.0,
        ),
        evaluate_accepted_case(
            load_case(args.delay_dir),
            name="timestamp_delay_100ms",
            delay_ms=100.0,
        ),
        evaluate_stale_case(load_case(args.stale_dir)),
    ]
    evaluation = {
        "stage": 7,
        "step": "24.1",
        "method": (
            "zero-delay baseline, accepted 100 ms delayed observation, and "
            "failure-closed 200 ms stale observation"
        ),
        "passed": all(case["passed"] for case in cases),
        "case_count": len(cases),
        "temporal_gate_limit_ms": 150.0,
        "cases": cases,
        "boundary": (
            "This matrix validates the unified perturbation plumbing and "
            "timestamp failure-closed behavior. Nonzero mount, reported "
            "hand-eye, and bay/body datum errors remain separate Step 24 "
            "robustness matrices."
        ),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_24_1_WRIST_TIMING_ROBUSTNESS: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"cases={len(cases)} "
        "delays_ms=0,100,200"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
