#!/usr/bin/env python3
"""Evaluate the Step 23.9 wrist empty-bay control/visual pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tools.step_22_10_visual_preentry_gate import (
        aggregate_visual_preentry_correction,
    )
except ModuleNotFoundError:
    from step_22_10_visual_preentry_gate import (
        aggregate_visual_preentry_correction,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = (
    (
        "ypos_zneg",
        [1.5, -0.5],
        PROJECT_ROOT
        / "results/step_23_9_final_safe_control_ypos_zneg",
        PROJECT_ROOT
        / "results/step_23_9_final_safe_visual_ypos_zneg",
    ),
    (
        "yneg_zpos",
        [-1.5, 0.5],
        PROJECT_ROOT
        / "results/step_23_9_final_safe_control_yneg_zpos",
        PROJECT_ROOT
        / "results/step_23_9_final_safe_visual_yneg_zpos",
    ),
    (
        "zpos",
        [0.0, 1.5],
        PROJECT_ROOT
        / "results/step_23_9_final_safe_control_zpos",
        PROJECT_ROOT
        / "results/step_23_9_final_safe_visual_zpos",
    ),
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results/step_23_9_wrist_empty_bay_route_evaluation.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def parse_metrics(log_text: str) -> dict[str, float | str]:
    lines = [
        line for line in log_text.splitlines()
        if line.startswith("RESULT_METRICS ")
    ]
    if not lines:
        raise ValueError("RESULT_METRICS line is missing")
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


def extract_mm(log_text: str, pattern: str) -> float:
    match = re.search(pattern, log_text)
    if match is None:
        raise ValueError(f"Missing log measurement: {pattern}")
    return float(match.group(1))


def load_run(directory: Path) -> dict[str, Any]:
    directory = directory.resolve()
    runtime = json.loads(
        (directory / "step_23_9_runtime.json").read_text(encoding="utf-8")
    )
    log_text = (directory / "run.log").read_text(encoding="utf-8")
    rgb_hashes: list[str] = []
    hashes_match = True
    for frame in runtime["frames"]:
        digest = hashlib.sha256(
            Path(frame["rgb_path"]).read_bytes()
        ).hexdigest()
        rgb_hashes.append(digest)
        hashes_match = hashes_match and digest == frame["rgb_sha256"]
    return {
        "directory": str(directory),
        "runtime": runtime,
        "metrics": parse_metrics(log_text),
        "result_success": "RESULT: SUCCESS" in log_text,
        "camera_platform_clearance_mm": extract_mm(
            log_text,
            r"Camera/platform swept clearance: min=([0-9.]+) mm",
        ),
        "visible_assembly_platform_clearance_mm": extract_mm(
            log_text,
            r"Visible robot/gripper platform clearance across the complete task: min=([0-9.]+) mm",
        ),
        "max_finger_center_deflection_mm": extract_mm(
            log_text,
            r"Maximum finger-center deflection: ([0-9.]+) mm",
        ),
        "unique_rgb_frame_count": len(set(rgb_hashes)),
        "stored_rgb_hashes_match": hashes_match,
    }


def stream_passed(run: dict[str, Any]) -> bool:
    runtime = run["runtime"]
    summary = runtime["summary"]
    route = runtime["route_contract"]
    return bool(
        runtime["step"] == "23.9"
        and runtime["ground_truth_accessed"] is False
        and summary["frame_count"] == 12
        and summary["spatial_accepted_count"] == 12
        and summary["tracking_frame_count"] == 10
        and summary["final_temporal_state"] == "tracking_shadow"
        and summary["all_per_frame_control_outputs_zero"]
        and summary["ground_truth_accessed"] is False
        and run["unique_rgb_frame_count"] == 12
        and run["stored_rgb_hashes_match"]
        and route["sequence"]
        == (
            "open_old -> observe_empty_bay_route -> "
            "depart_empty_bay_safe -> approach_new"
        )
        and route["ordinary_retreat_recycle_replaced"] is True
        and route["safe_departure_before_approach_new"] is True
        and route["return_segment"] is False
        and route["observation_hold_state"] is False
        and route["observation_frames_taken_during_pose_convergence"] is True
    )


def physical_safety_passed(run: dict[str, Any]) -> bool:
    metrics = run["metrics"]
    return bool(
        run["result_success"]
        and run["camera_platform_clearance_mm"] >= 5.0
        and run["visible_assembly_platform_clearance_mm"] >= 3.0
        and run["max_finger_center_deflection_mm"] <= 15.0
        and metrics["new_battery_seated"] == 1.0
        and metrics["max_lateral_force_n"] == 0.0
        and metrics["max_gripper_bay_force_n"] == 0.0
        and metrics["max_battery_carrier_force_n"] == 0.0
        and metrics["max_gripper_carrier_force_n"] == 0.0
        and metrics["max_robot_carrier_force_n"] == 0.0
        and metrics["max_new_battery_transit_angle_deg"] <= 2.0
        and metrics["min_old_clearance_mm"] >= -2.0
        and metrics["min_new_clearance_mm"] >= 0.5
        and metrics["max_axial_force_n"] <= 30.0
        and metrics["wrist_old_grasp_visual_gate_enabled"] == 1.0
        and metrics["wrist_old_grasp_visual_gate_configured"] == 1.0
        and metrics["wrist_old_grasp_visual_gate_executed"] == 1.0
    )


def aggregate_gate_regression() -> tuple[dict[str, Any], bool]:
    cases = {
        "ten_tracking_frames_accepted": (
            [[0.0, -0.0015, 0.0005]] * 10,
            True,
            "tracking_median_within_contact_free_limit",
        ),
        "nine_frames_rejected": (
            [[0.0, -0.0015, 0.0005]] * 9,
            False,
            "insufficient_tracking_frames",
        ),
        "nonfinite_rejected": (
            [[0.0, float("nan"), 0.0]] * 10,
            False,
            "nonfinite_aggregate",
        ),
        "axial_rejected": (
            [[0.00001, -0.0015, 0.0005]] * 10,
            False,
            "axial_correction_forbidden",
        ),
        "over_3mm_rejected": (
            [[0.0, 0.003001, 0.0]] * 10,
            False,
            "aggregate_exceeds_3mm_contact_free_limit",
        ),
    }
    results: dict[str, Any] = {}
    passed = True
    for name, (suggestions, expected, reason) in cases.items():
        decision = aggregate_visual_preentry_correction(suggestions)
        rejected_zero = bool(
            decision["accepted"]
            or np.allclose(
                decision["applied_control_correction_world_m"],
                np.zeros(3),
                atol=0.0,
                rtol=0.0,
            )
        )
        case_passed = bool(
            decision["accepted"] == expected
            and decision["reason"] == reason
            and rejected_zero
        )
        passed = passed and case_passed
        results[name] = {
            "passed": case_passed,
            "decision": decision,
            "rejected_output_is_zero": rejected_zero,
        }
    return results, passed


def evaluate_pair(
    *,
    name: str,
    expected_bias_yz_mm: list[float],
    control_dir: Path,
    visual_dir: Path,
) -> dict[str, Any]:
    control = load_run(control_dir)
    visual = load_run(visual_dir)
    control_runtime = control["runtime"]
    visual_runtime = visual["runtime"]
    control_application = control_runtime["visual_preentry_application"]
    visual_application = visual_runtime["visual_preentry_application"]
    control_error = float(
        control["metrics"]["visual_preentry_true_yz_error_mm"]
    )
    visual_error = float(
        visual["metrics"]["visual_preentry_true_yz_error_mm"]
    )
    improvement = 100.0 * (control_error - visual_error) / control_error
    checks = {
        "identical_expected_bias": (
            control_runtime["experimental_preentry_reference_bias_yz_mm"]
            == expected_bias_yz_mm
            and visual_runtime["experimental_preentry_reference_bias_yz_mm"]
            == expected_bias_yz_mm
        ),
        "both_truth_isolated_streams_pass": (
            stream_passed(control) and stream_passed(visual)
        ),
        "control_does_not_apply_visual": (
            control_application["requested"] is False
            and control_application[
                "applied_to_contact_free_preentry_control"
            ]
            is False
        ),
        "visual_aggregate_accepted_and_applied": (
            visual_application["requested"] is True
            and visual_application["accepted"] is True
            and visual_application[
                "applied_to_contact_free_preentry_control"
            ]
            is True
            and float(
                visual_application["aggregated_correction_norm_mm"]
            )
            <= 3.0
            and abs(
                float(
                    visual_application[
                        "applied_control_correction_world_m"
                    ][0]
                )
            )
            <= 1e-12
        ),
        "visual_disabled_before_contact": (
            visual_application["disabled_before_force_insert"] is True
        ),
        "both_full_routes_are_physically_safe": (
            physical_safety_passed(control)
            and physical_safety_passed(visual)
        ),
        "visual_error_below_0_25mm": visual_error < 0.25,
        "visual_improvement_at_least_90_percent": improvement >= 90.0,
    }
    return {
        "case": name,
        "passed": all(checks.values()),
        "checks": checks,
        "bias_yz_mm": expected_bias_yz_mm,
        "control_error_mm": round(control_error, 4),
        "visual_error_mm": round(visual_error, 4),
        "relative_improvement_percent": round(improvement, 2),
        "visual_correction_yz_mm": visual_application[
            "aggregated_correction_yz_mm"
        ],
        "control": {
            key: control[key]
            for key in (
                "directory",
                "result_success",
                "camera_platform_clearance_mm",
                "visible_assembly_platform_clearance_mm",
                "max_finger_center_deflection_mm",
                "unique_rgb_frame_count",
                "stored_rgb_hashes_match",
            )
        },
        "visual": {
            key: visual[key]
            for key in (
                "directory",
                "result_success",
                "camera_platform_clearance_mm",
                "visible_assembly_platform_clearance_mm",
                "max_finger_center_deflection_mm",
                "unique_rgb_frame_count",
                "stored_rgb_hashes_match",
            )
        },
        "control_metrics": control["metrics"],
        "visual_metrics": visual["metrics"],
    }


def main() -> int:
    args = parse_args()
    pairs = [
        evaluate_pair(
            name=name,
            expected_bias_yz_mm=bias,
            control_dir=control,
            visual_dir=visual,
        )
        for name, bias, control, visual in DEFAULT_CASES
    ]
    gate_cases, gate_passed = aggregate_gate_regression()
    improvements = [
        float(pair["relative_improvement_percent"]) for pair in pairs
    ]
    direction_matrix_rank = int(
        np.linalg.matrix_rank(
            np.asarray([pair["bias_yz_mm"] for pair in pairs])
        )
    )
    evaluation = {
        "stage": 7,
        "step": "23.9",
        "method": (
            "three full-swap control/visual pairs spanning Y/Z using one "
            "route-integrated wrist RGB-D empty-bay observation"
        ),
        "passed": (
            all(pair["passed"] for pair in pairs)
            and gate_passed
            and direction_matrix_rank == 2
        ),
        "pair_count": len(pairs),
        "direction_matrix_rank": direction_matrix_rank,
        "mean_relative_improvement_percent": round(
            float(np.mean(improvements)),
            2,
        ),
        "minimum_relative_improvement_percent": round(
            min(improvements),
            2,
        ),
        "pairs": pairs,
        "failure_closed_aggregate_gate": {
            "passed": gate_passed,
            "case_count": len(gate_cases),
            "cases": gate_cases,
        },
        "boundary": (
            "The wrist estimate is frozen in world coordinates and modifies "
            "only the contact-free pre-entry Y/Z target. The route has no "
            "return segment; Stage 6 contact insertion remains unchanged."
        ),
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_23_9_WRIST_EMPTY_BAY_ROUTE: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"pairs={len(pairs)} "
        f"mean_improvement={evaluation['mean_relative_improvement_percent']:.2f}%"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
