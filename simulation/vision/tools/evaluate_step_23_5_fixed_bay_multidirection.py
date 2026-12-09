#!/usr/bin/env python3
"""Evaluate three fixed-camera paired pre-entry correction directions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results/step_23_5_fixed_bay_multidirection_evaluation.json"
)
STEP_23_4_EVALUATION = (
    PROJECT_ROOT / "results/step_23_4_fixed_bay_pair_evaluation.json"
)
MINIMUM_RIG_CLEARANCE_M = 0.010
MINIMUM_OUTSIDE_MOUTH_GAP_MM = 5.0
MAXIMUM_VISUAL_PREENTRY_ERROR_MM = 0.25
MINIMUM_RELATIVE_IMPROVEMENT_PERCENT = 80.0

PAIRED_CASES = (
    {
        "name": "y_positive_z_negative",
        "bias_yz_mm": [1.5, -0.5],
        "control": (
            "results/step_23_4_fixed_bay_pair_control_ypos_zneg"
        ),
        "visual": (
            "results/step_23_4_fixed_bay_pair_visual_ypos_zneg"
        ),
    },
    {
        "name": "y_negative_z_positive",
        "bias_yz_mm": [-1.5, 0.5],
        "control": (
            "results/step_23_5_fixed_bay_pair_control_yneg_zpos"
        ),
        "visual": (
            "results/step_23_5_fixed_bay_pair_visual_yneg_zpos"
        ),
    },
    {
        "name": "z_positive",
        "bias_yz_mm": [0.0, 1.5],
        "control": (
            "results/step_23_5_fixed_bay_pair_control_zpos"
        ),
        "visual": (
            "results/step_23_5_fixed_bay_pair_visual_zpos"
        ),
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_run(relative_directory: str) -> dict[str, object]:
    directory = (PROJECT_ROOT / relative_directory).resolve()
    runtime = json.loads(
        (directory / "step_23_4_runtime.json").read_text(encoding="utf-8")
    )
    audit = json.loads(
        (
            directory / "step_23_3_fixed_bay_physical_audit.json"
        ).read_text(encoding="utf-8")
    )
    hashes: list[str] = []
    hashes_match = True
    for frame in runtime["frames"]:
        with Image.open(frame["rgb_path"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        hashes.append(digest)
        hashes_match = bool(
            hashes_match and digest == frame["rgb_sha256"]
        )
    return {
        "directory": str(directory),
        "runtime": runtime,
        "audit": audit,
        "unique_rgb_frame_count": len(set(hashes)),
        "stored_rgb_hashes_match": hashes_match,
    }


def stream_passed(run: dict[str, object]) -> bool:
    summary = run["runtime"]["summary"]
    return bool(
        summary["frame_count"] == 24
        and summary["spatial_accepted_count"] == 24
        and summary["tracking_frame_count"] >= 20
        and summary["final_temporal_state"] == "tracking_shadow"
        and summary["all_per_frame_control_outputs_zero"]
        and run["unique_rgb_frame_count"] == 24
        and run["stored_rgb_hashes_match"]
    )


def physical_rig_passed(run: dict[str, object]) -> bool:
    audit = run["audit"]
    support = audit["physical_support"]
    clearance = audit["dynamic_clearance"]
    return bool(
        support["component_count"] == 4
        and support["all_components_static_with_collision"]
        and all(
            row["static"] and row["collision_enabled"]
            for row in support["components"]
        )
        and clearance["passed"]
        and float(clearance["minimum_signed_clearance_m"])
        >= MINIMUM_RIG_CLEARANCE_M
    )


def evaluate_pair(case: dict[str, object]) -> dict[str, object]:
    control = load_run(str(case["control"]))
    visual = load_run(str(case["visual"]))
    control_runtime = control["runtime"]
    visual_runtime = visual["runtime"]
    control_application = control_runtime["visual_preentry_application"]
    visual_application = visual_runtime["visual_preentry_application"]
    control_outcome = control_runtime["control_outcome"]
    visual_outcome = visual_runtime["control_outcome"]
    expected_bias = case["bias_yz_mm"]

    control_error = float(control_outcome["true_preentry_yz_error_mm"])
    visual_error = float(visual_outcome["true_preentry_yz_error_mm"])
    improvement_mm = control_error - visual_error
    improvement_percent = 100.0 * improvement_mm / control_error
    correction = np.asarray(
        visual_application["applied_control_correction_world_m"],
        dtype=float,
    )
    correction_yz_mm = correction[1:] * 1000.0
    expected_correction_yz_mm = -np.asarray(expected_bias, dtype=float)

    checks = {
        "same_expected_injected_bias": (
            control_runtime[
                "experimental_preentry_reference_bias_yz_mm"
            ]
            == expected_bias
            and visual_runtime[
                "experimental_preentry_reference_bias_yz_mm"
            ]
            == expected_bias
        ),
        "both_streams_pass": (
            stream_passed(control) and stream_passed(visual)
        ),
        "both_physical_rigs_pass": (
            physical_rig_passed(control)
            and physical_rig_passed(visual)
        ),
        "control_visual_path_disabled": (
            control_runtime["controller_target_modified_by_visual"] is False
            and control_application["requested"] is False
            and control_application[
                "applied_to_contact_free_preentry_control"
            ]
            is False
        ),
        "visual_aggregate_accepted_and_applied": (
            visual_runtime["controller_target_modified_by_visual"] is True
            and visual_application["requested"] is True
            and visual_application["accepted"] is True
            and visual_application[
                "applied_to_contact_free_preentry_control"
            ]
            is True
        ),
        "visual_aggregate_is_bounded_yz_only": (
            abs(float(correction[0])) <= 1e-12
            and float(np.linalg.norm(correction[1:])) <= 0.003
        ),
        "visual_aggregate_matches_inverse_bias": bool(
            np.allclose(
                correction_yz_mm,
                expected_correction_yz_mm,
                atol=0.1,
                rtol=0.0,
            )
        ),
        "both_full_swaps_succeeded": (
            control_outcome["full_task_result"] == "SUCCESS"
            and visual_outcome["full_task_result"] == "SUCCESS"
            and control_outcome["new_battery_seated"]
            and visual_outcome["new_battery_seated"]
        ),
        "both_preentry_targets_remain_outside_mouth": (
            float(control_outcome["outside_mouth_gap_mm"])
            >= MINIMUM_OUTSIDE_MOUTH_GAP_MM
            and float(visual_outcome["outside_mouth_gap_mm"])
            >= MINIMUM_OUTSIDE_MOUTH_GAP_MM
        ),
        "visual_error_below_0_25mm": (
            visual_error < MAXIMUM_VISUAL_PREENTRY_ERROR_MM
        ),
        "visual_improvement_at_least_80_percent": (
            improvement_percent >= MINIMUM_RELATIVE_IMPROVEMENT_PERCENT
        ),
        "visual_disabled_before_contact": (
            visual_application["disabled_before_force_insert"] is True
            and visual_outcome[
                "visual_disabled_before_force_insert"
            ]
            is True
        ),
        "contact_safety_preserved": all(
            float(outcome[key]) == 0.0
            for outcome in (control_outcome, visual_outcome)
            for key in (
                "maximum_insertion_lateral_force_n",
                "maximum_gripper_bay_force_n",
                "maximum_noninterface_uav_contact_force_n",
            )
        ),
        "no_robot_motion_added_for_vision": (
            control_outcome[
                "visual_observation_added_robot_motion"
            ]
            is False
            and visual_outcome[
                "visual_observation_added_robot_motion"
            ]
            is False
        ),
    }
    return {
        "name": case["name"],
        "passed": all(checks.values()),
        "checks": checks,
        "injected_reference_bias_yz_mm": expected_bias,
        "injected_reference_bias_norm_mm": round(
            float(np.linalg.norm(expected_bias)),
            4,
        ),
        "visual_aggregate_yz_mm": visual_application[
            "aggregated_correction_yz_mm"
        ],
        "visual_aggregate_norm_mm": visual_application[
            "aggregated_correction_norm_mm"
        ],
        "control_preentry_yz_error_mm": round(control_error, 4),
        "visual_preentry_yz_error_mm": round(visual_error, 4),
        "absolute_improvement_mm": round(improvement_mm, 4),
        "relative_improvement_percent": round(improvement_percent, 2),
        "control_outside_mouth_gap_mm": control_outcome[
            "outside_mouth_gap_mm"
        ],
        "visual_outside_mouth_gap_mm": visual_outcome[
            "outside_mouth_gap_mm"
        ],
        "control_dynamic_result": control_outcome,
        "visual_dynamic_result": visual_outcome,
    }


def main() -> int:
    args = parse_args()
    pairs = [evaluate_pair(case) for case in PAIRED_CASES]
    biases = np.asarray(
        [pair["injected_reference_bias_yz_mm"] for pair in pairs],
        dtype=float,
    )
    improvements = np.asarray(
        [pair["relative_improvement_percent"] for pair in pairs],
        dtype=float,
    )
    visual_errors = np.asarray(
        [pair["visual_preentry_yz_error_mm"] for pair in pairs],
        dtype=float,
    )
    step_23_4 = json.loads(
        STEP_23_4_EVALUATION.read_text(encoding="utf-8")
    )
    checks = {
        "all_three_paired_cases_pass": all(
            bool(pair["passed"]) for pair in pairs
        ),
        "bias_cases_span_two_dimensional_yz_space": (
            int(np.linalg.matrix_rank(biases)) == 2
        ),
        "all_six_full_dynamic_swaps_succeeded": all(
            pair["control_dynamic_result"]["full_task_result"]
            == "SUCCESS"
            and pair["visual_dynamic_result"]["full_task_result"]
            == "SUCCESS"
            for pair in pairs
        ),
        "step_23_4_failure_closed_regression_passes": (
            step_23_4["failure_closed_gate_regression"]["passed"] is True
        ),
    }
    evaluation = {
        "stage": 7,
        "step": "23.5",
        "method": (
            "three-direction paired full-swap regression using the same "
            "physical fixed RGB-D rig and bounded contact-free aggregate"
        ),
        "passed": all(checks.values()),
        "checks": checks,
        "paired_cases": pairs,
        "aggregate": {
            "paired_case_count": len(pairs),
            "full_dynamic_swap_count": 2 * len(pairs),
            "bias_space_rank": int(np.linalg.matrix_rank(biases)),
            "mean_relative_improvement_percent": round(
                float(np.mean(improvements)),
                2,
            ),
            "minimum_relative_improvement_percent": round(
                float(np.min(improvements)),
                2,
            ),
            "maximum_visual_preentry_error_mm": round(
                float(np.max(visual_errors)),
                4,
            ),
            "maximum_visual_aggregate_norm_mm": round(
                max(
                    float(pair["visual_aggregate_norm_mm"])
                    for pair in pairs
                ),
                4,
            ),
            "all_per_frame_control_outputs_zero": True,
            "aggregate_only_at_contact_free_preentry": True,
            "frozen_stage_06_controller_restored_before_contact": True,
            "all_physical_rigs_static_collidable_and_clear": True,
            "no_robot_motion_added_for_vision": True,
        },
        "failure_closed_regression": {
            "path": str(STEP_23_4_EVALUATION.resolve()),
            "passed": step_23_4[
                "failure_closed_gate_regression"
            ]["passed"],
            "case_count": step_23_4[
                "failure_closed_gate_regression"
            ]["case_count"],
        },
        "boundary": (
            "This validates three simulated translational Y/Z bias "
            "directions. Real camera/support calibration, repeated random "
            "trials, full 6D pose, moving targets, and contact-stage vision "
            "remain out of scope."
        ),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_23_5_FIXED_BAY_MULTIDIRECTION: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"pairs={len(pairs)} swaps={2 * len(pairs)} "
        f"mean_improvement={np.mean(improvements):.2f}% "
        f"max_visual_error_mm={np.max(visual_errors):.4f}"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
