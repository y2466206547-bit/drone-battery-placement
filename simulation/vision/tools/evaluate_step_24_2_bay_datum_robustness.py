#!/usr/bin/env python3
"""Independently evaluate the Step 24.2 bay-datum robustness triplet."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZERO_DIR = PROJECT_ROOT / "results/step_24_2_zero_final"
DEFAULT_VISUAL_DIR = (
    PROJECT_ROOT
    / "results/step_24_2_bay_ypos0p6_zneg0p2_contact_resolved"
)
DEFAULT_CONTROL_DIR = (
    PROJECT_ROOT
    / "results/step_24_2_bay_ypos0p6_zneg0p2_no_visual_control"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results/step_24_2_bay_datum_robustness_evaluation.json"
)
CALIBRATION_PATH = (
    PROJECT_ROOT
    / "results/step_24_2_wrist_empty_bay_depth_contour_calibration.json"
)
RUNTIME_NAME = "step_24_2_runtime.json"
AUDIT_NAME = "step_21_eye_in_hand_rgbd_audit.json"
EXPECTED_SHIFT_MM = [0.0, 0.6, -0.2]
ZERO_VECTOR = [0.0, 0.0, 0.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zero-dir", type=Path, default=DEFAULT_ZERO_DIR)
    parser.add_argument("--visual-dir", type=Path, default=DEFAULT_VISUAL_DIR)
    parser.add_argument("--control-dir", type=Path, default=DEFAULT_CONTROL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_recorded_path(value: str, directory: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    direct = directory / path
    return direct if direct.exists() else PROJECT_ROOT / path


def vector_close(
    actual: Any,
    expected: list[float],
    tolerance: float = 1e-6,
) -> bool:
    return (
        isinstance(actual, list)
        and len(actual) == len(expected)
        and all(
            abs(float(value) - target) <= tolerance
            for value, target in zip(actual, expected, strict=True)
        )
    )


def vector_norm(values: list[float]) -> float:
    return math.sqrt(sum(float(value) ** 2 for value in values))


def parse_metrics(log_text: str) -> dict[str, float | str]:
    matches = re.findall(r"RESULT_METRICS\s+([^\r\n]+)", log_text)
    if not matches:
        return {}
    result: dict[str, float | str] = {}
    for token in matches[-1].split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        try:
            result[key] = float(value)
        except ValueError:
            result[key] = value
    return result


def load_case(directory: Path) -> dict[str, Any]:
    directory = directory.resolve()
    runtime = json.loads(
        (directory / RUNTIME_NAME).read_text(encoding="utf-8")
    )
    audit = json.loads((directory / AUDIT_NAME).read_text(encoding="utf-8"))
    log_text = (directory / "run.log").read_text(
        encoding="utf-8", errors="replace"
    )
    frame_checks: list[dict[str, Any]] = []
    rgb_hashes: list[str] = []
    for frame in runtime["frames"]:
        rgb_path = resolve_recorded_path(frame["rgb_path"], directory)
        depth_path = resolve_recorded_path(frame["depth_path"], directory)
        packet_path = resolve_recorded_path(
            frame["sensor_frame_path"], directory
        )
        packet_text = packet_path.read_text(encoding="utf-8")
        packet = json.loads(packet_text)
        provenance = packet.get("pose_provenance", {})
        perturbation = provenance.get(
            "step_24_sensor_chain_perturbation", {}
        )
        contour = frame.get("detector", {}).get(
            "depth_contour_refinement", {}
        )
        rgb_digest = sha256(rgb_path)
        depth_digest = sha256(depth_path)
        rgb_hashes.append(rgb_digest)
        frame_checks.append(
            {
                "sequence_id": frame["sequence_id"],
                "rgb_hash_matches_frame": (
                    rgb_digest == frame["rgb_sha256"]
                ),
                "depth_hash_matches_frame": (
                    depth_digest == frame["depth_sha256"]
                ),
                "packet_hashes_match_images": (
                    rgb_digest == packet.get("rgb_sha256")
                    and depth_digest == packet.get("depth_sha256")
                ),
                "packet_excludes_bay_environment_truth": (
                    "bay_body_translation" not in packet_text
                    and "actual_battery_bay_position" not in packet_text
                    and perturbation.get("environment_pose_truth_included")
                    is False
                    and packet.get("truth_isolation", {}).get(
                        "contains_runtime_object_pose"
                    )
                    is False
                    and packet.get("truth_isolation", {}).get(
                        "contains_projected_targets"
                    )
                    is False
                ),
                "reported_camera_pose_is_runtime_input": (
                    provenance.get("reported_pose_used_by_localization")
                    is True
                    and len(packet.get("camera_world_position_m", [])) == 3
                    and len(
                        packet.get(
                            "camera_world_quaternion_ros_wxyz", []
                        )
                    )
                    == 4
                ),
                "subpixel_depth_contour_is_valid": (
                    contour.get("method")
                    == "subpixel_380mm_depth_contour"
                    and int(contour.get("horizontal_sample_count", 0)) >= 8
                    and int(contour.get("vertical_sample_count", 0)) >= 8
                ),
                "ground_truth_not_accessed": (
                    frame.get("ground_truth_accessed") is False
                ),
                "per_frame_control_is_zero": (
                    frame.get("applied_to_control") is False
                    and vector_close(
                        frame.get("applied_control_correction_world_m"),
                        ZERO_VECTOR,
                        tolerance=1e-12,
                    )
                    and frame.get("temporal", {}).get(
                        "applied_to_control"
                    )
                    is False
                    and vector_close(
                        frame.get("temporal", {}).get(
                            "applied_control_correction_world_m"
                        ),
                        ZERO_VECTOR,
                        tolerance=1e-12,
                    )
                ),
            }
        )
    clearances = [
        float(value)
        for value in re.findall(
            (
                r"ANAFI hybrid insertion:[^\r\n]*"
                r"YZ_clearance=([+-]?(?:\d+(?:\.\d*)?|\.\d+)) mm"
            ),
            log_text,
        )
    ]
    return {
        "directory": str(directory),
        "runtime": runtime,
        "audit": audit,
        "log_text": log_text,
        "metrics": parse_metrics(log_text),
        "frame_checks": frame_checks,
        "unique_rgb_frame_count": len(set(rgb_hashes)),
        "result_success": "RESULT: SUCCESS" in log_text,
        "result_failed": "RESULT: FAILED" in log_text,
        "force_insert_timeout": bool(
            re.search(
                r"State 'force_insert_new' timed out after 6500 steps",
                log_text,
            )
        ),
        "unsafe_failure_text_absent": (
            not re.search(
                r"(Unsafe|geometrically crossed)", log_text, re.IGNORECASE
            )
        ),
        "contact_force_stabilized": bool(
            re.search(
                r"\+X seating force stabilized at "
                r"([0-9.]+) N for 5 steps",
                log_text,
            )
        ),
        "minimum_logged_yz_clearance_mm": (
            min(clearances) if clearances else None
        ),
    }


def common_checks(run: dict[str, Any]) -> dict[str, bool]:
    runtime = run["runtime"]
    summary = runtime["summary"]
    datum = runtime["step_24_2_datum_contract"]
    route = runtime["route_contract"]
    frame_checks = run["frame_checks"]
    audit = run["audit"]
    return {
        "runtime_schema_is_step24_2": (
            runtime.get("stage") == 7
            and runtime.get("step") == "24.2"
            and runtime.get("schema")
            == "step_24_2_wrist_empty_bay_runtime_v1"
        ),
        "actual_bay_truth_is_unavailable_to_runtime_inference": (
            runtime.get("ground_truth_accessed") is False
            and summary.get("ground_truth_accessed") is False
            and datum.get("actual_position_available_to_runtime_inference")
            is False
            and datum.get("environment_translation_used_by_localization")
            is False
        ),
        "nominal_and_actual_datums_are_explicit": (
            len(datum.get("controller_nominal_bay_position_world_m", []))
            == 3
            and len(datum.get("actual_rendered_bay_position_world_m", []))
            == 3
            and datum.get("visual_correction_axes") == ["Y", "Z"]
        ),
        "route_and_contact_boundary_are_preserved": (
            route.get("sequence")
            == (
                "open_old -> observe_empty_bay_route -> "
                "depart_empty_bay_safe -> approach_new"
            )
            and route.get("safe_departure_before_approach_new") is True
            and route.get("return_segment") is False
            and route.get("observation_hold_state") is False
            and datum.get("live_visual_disabled_before_contact") is True
        ),
        "twelve_unique_verified_rgbd_frames": (
            summary.get("frame_count") == 12
            and summary.get("unique_rgb_frame_count") == 12
            and run["unique_rgb_frame_count"] == 12
            and all(
                item["rgb_hash_matches_frame"]
                and item["depth_hash_matches_frame"]
                and item["packet_hashes_match_images"]
                for item in frame_checks
            )
        ),
        "sensor_packets_exclude_environment_truth": all(
            item["packet_excludes_bay_environment_truth"]
            and item["reported_camera_pose_is_runtime_input"]
            and item["ground_truth_not_accessed"]
            for item in frame_checks
        ),
        "subpixel_depth_contour_valid_in_every_frame": all(
            item["subpixel_depth_contour_is_valid"]
            for item in frame_checks
        ),
        "temporal_consensus_reaches_tracking": (
            summary.get("spatial_accepted_count") == 12
            and int(summary.get("temporal_accepted_count", 0)) >= 10
            and int(summary.get("tracking_frame_count", 0)) >= 10
            and summary.get("final_temporal_state") == "tracking_shadow"
        ),
        "all_per_frame_control_outputs_are_zero": (
            summary.get("all_per_frame_control_outputs_zero") is True
            and all(
                item["per_frame_control_is_zero"] for item in frame_checks
            )
        ),
        "camera_and_visible_assembly_clearance_audits_pass": (
            audit.get("complete") is True
            and audit.get("passed") is True
            and audit.get("platform_clearance", {}).get("passed") is True
            and audit.get("visible_assembly_platform_clearance", {}).get(
                "passed"
            )
            is True
            and float(
                audit["platform_clearance"]["minimum_signed_clearance_m"]
            )
            >= 0.005
            and float(
                audit["visible_assembly_platform_clearance"][
                    "minimum_signed_clearance_m"
                ]
            )
            >= 0.003
        ),
    }


def safe_success_checks(run: dict[str, Any]) -> dict[str, bool]:
    metrics = run["metrics"]
    return {
        "full_swap_succeeds": (
            run["result_success"]
            and not run["result_failed"]
            and run["contact_force_stabilized"]
        ),
        "battery_is_seated_with_sub_0_1mm_final_error": (
            metrics.get("new_battery_seated") == 1.0
            and float(metrics.get("new_lateral_error_mm", 999.0)) <= 0.1
            and float(metrics.get("new_axial_error_mm", 999.0)) <= 0.1
        ),
        "contact_force_stays_below_30N": (
            float(metrics.get("max_axial_force_n", 999.0)) < 30.0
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
        "new_battery_clearance_is_nonnegative": (
            float(metrics.get("min_new_clearance_mm", -999.0)) >= 0.0
        ),
        "new_battery_transit_angle_at_most_2deg": (
            float(
                metrics.get("max_new_battery_transit_angle_deg", 999.0)
            )
            <= 2.0
        ),
    }


def evaluate_zero(run: dict[str, Any]) -> dict[str, Any]:
    runtime = run["runtime"]
    application = runtime["visual_preentry_application"]
    perturbation = runtime["step_24_robustness_perturbation"]
    checks = common_checks(run)
    checks.update(safe_success_checks(run))
    checks.update(
        {
            "zero_environment_shift_is_exact": vector_close(
                perturbation["actual_bay_body_translation_error_mm"],
                ZERO_VECTOR,
            ),
            "zero_case_visual_correction_is_small": (
                application.get("requested") is True
                and application.get("accepted") is True
                and application.get(
                    "applied_to_contact_free_preentry_control"
                )
                is True
                and float(
                    application.get("aggregated_correction_norm_mm", 999.0)
                )
                <= 0.15
            ),
        }
    )
    return case_result("zero_regression", run, checks)


def evaluate_visual(run: dict[str, Any]) -> dict[str, Any]:
    runtime = run["runtime"]
    application = runtime["visual_preentry_application"]
    perturbation = runtime["step_24_robustness_perturbation"]
    correction = application.get("aggregated_correction_yz_mm", [])
    correction_error = (
        vector_norm(
            [
                float(correction[0]) - EXPECTED_SHIFT_MM[1],
                float(correction[1]) - EXPECTED_SHIFT_MM[2],
            ]
        )
        if isinstance(correction, list) and len(correction) == 2
        else 999.0
    )
    checks = common_checks(run)
    checks.update(safe_success_checks(run))
    checks.update(
        {
            "nonzero_environment_shift_is_exact": vector_close(
                perturbation["actual_bay_body_translation_error_mm"],
                EXPECTED_SHIFT_MM,
            ),
            "visual_correction_is_accepted_and_precontact_only": (
                application.get("requested") is True
                and application.get("accepted") is True
                and application.get(
                    "applied_to_contact_free_preentry_control"
                )
                is True
                and application.get("disabled_before_force_insert") is True
                and application.get(
                    "frozen_world_reference_retained_during_force_insert"
                )
                is True
            ),
            "visual_correction_matches_actual_yz_shift_within_0_15mm": (
                correction_error <= 0.15
            ),
            "frozen_reference_error_is_below_0_15mm": (
                float(
                    run["metrics"].get(
                        "frozen_bay_reference_error_mm", 999.0
                    )
                )
                <= 0.15
            ),
        }
    )
    result = case_result("visual_compensation", run, checks)
    result["visual_correction_error_to_actual_yz_mm"] = round(
        correction_error, 6
    )
    return result


def evaluate_control(run: dict[str, Any]) -> dict[str, Any]:
    runtime = run["runtime"]
    application = runtime["visual_preentry_application"]
    perturbation = runtime["step_24_robustness_perturbation"]
    checks = common_checks(run)
    checks.update(
        {
            "same_nonzero_environment_shift_is_exact": vector_close(
                perturbation["actual_bay_body_translation_error_mm"],
                EXPECTED_SHIFT_MM,
            ),
            "visual_application_is_disabled_and_zero": (
                application.get("requested") is False
                and application.get("accepted") is False
                and application.get("reason") == "not_requested"
                and application.get(
                    "applied_to_contact_free_preentry_control"
                )
                is False
                and vector_close(
                    application.get("aggregated_correction_world_m"),
                    ZERO_VECTOR,
                    tolerance=1e-12,
                )
                and vector_close(
                    application.get("applied_control_correction_world_m"),
                    ZERO_VECTOR,
                    tolerance=1e-12,
                )
            ),
            "control_fails_closed_at_safe_insertion_guard": (
                run["result_failed"]
                and not run["result_success"]
                and run["force_insert_timeout"]
                and run["unsafe_failure_text_absent"]
            ),
            "control_hybrid_insertion_clearance_stays_nonnegative": (
                run["minimum_logged_yz_clearance_mm"] is not None
                and run["minimum_logged_yz_clearance_mm"] >= 0.0
            ),
        }
    )
    return case_result("no_visual_control", run, checks)


def case_result(
    name: str,
    run: dict[str, Any],
    checks: dict[str, bool],
) -> dict[str, Any]:
    audit = run["audit"]
    return {
        "case": name,
        "passed": all(checks.values()),
        "checks": checks,
        "directory": run["directory"],
        "perturbation": run["runtime"][
            "step_24_robustness_perturbation"
        ],
        "summary": run["runtime"]["summary"],
        "visual_preentry_application": run["runtime"][
            "visual_preentry_application"
        ],
        "metrics": run["metrics"],
        "minimum_logged_yz_clearance_mm": run[
            "minimum_logged_yz_clearance_mm"
        ],
        "camera_platform_clearance_mm": round(
            1000.0
            * float(
                audit["platform_clearance"]["minimum_signed_clearance_m"]
            ),
            4,
        ),
        "visible_assembly_platform_clearance_mm": round(
            1000.0
            * float(
                audit["visible_assembly_platform_clearance"][
                    "minimum_signed_clearance_m"
                ]
            ),
            4,
        ),
    }


def main() -> int:
    args = parse_args()
    calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    zero_run = load_case(args.zero_dir)
    visual_run = load_case(args.visual_dir)
    control_run = load_case(args.control_dir)
    cases = [
        evaluate_zero(zero_run),
        evaluate_visual(visual_run),
        evaluate_control(control_run),
    ]
    calibration_checks = {
        "schema_is_step24_2_depth_contour_bias_v1": (
            calibration.get("stage") == 7
            and calibration.get("step") == "24.2"
            and calibration.get("schema")
            == "step_24_2_wrist_empty_bay_depth_contour_bias_v1"
        ),
        "runtime_ground_truth_access_is_disabled": (
            calibration.get("ground_truth_accessed_at_runtime") is False
        ),
        "offline_calibration_provenance_is_explicit": (
            calibration.get(
                "ground_truth_accessed_during_offline_calibration"
            )
            is True
            and len(
                calibration.get("depth_contour_rim_center_uv", [])
            )
            == 2
            and len(
                calibration.get("audit_projected_mouth_center_uv", [])
            )
            == 2
            and len(
                calibration.get("detector_to_mouth_pixel_bias_uv", [])
            )
            == 2
        ),
    }
    paired_checks = {
        "visual_and_control_use_identical_nonzero_perturbation": (
            visual_run["runtime"]["step_24_robustness_perturbation"][
                "actual_bay_body_translation_error_mm"
            ]
            == control_run["runtime"]["step_24_robustness_perturbation"][
                "actual_bay_body_translation_error_mm"
            ]
        ),
        "visual_case_succeeds_while_control_fails_closed": (
            visual_run["result_success"]
            and control_run["result_failed"]
            and control_run["force_insert_timeout"]
        ),
    }
    overall_pass = (
        all(case["passed"] for case in cases)
        and all(calibration_checks.values())
        and all(paired_checks.values())
    )
    result = {
        "stage": 7,
        "step": "24.2",
        "schema": "step_24_2_bay_datum_robustness_evaluation_v1",
        "evaluation": "PASS" if overall_pass else "FAIL",
        "objective": (
            "Verify a truth-isolated nominal/actual bay-datum split and "
            "causal wrist RGB-D Y/Z pre-entry compensation without live "
            "visual control during contact."
        ),
        "calibration_path": str(CALIBRATION_PATH),
        "calibration_sha256": sha256(CALIBRATION_PATH),
        "calibration_checks": calibration_checks,
        "paired_checks": paired_checks,
        "cases": cases,
        "scope_boundary": (
            "This evaluation validates zero translation and one paired "
            "+0.6/-0.2 mm Y/Z translation case. It does not establish a "
            "multi-direction, random-seed, X-axis or rotational success rate."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Step 24.2 independent evaluation: {result['evaluation']}")
    print(f"Evaluation JSON: {args.output.resolve()}")
    for case in cases:
        failed = [
            key for key, passed in case["checks"].items() if not passed
        ]
        print(
            f"  {case['case']}: "
            f"{'PASS' if case['passed'] else 'FAIL'}"
            + (f" ({', '.join(failed)})" if failed else "")
        )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
