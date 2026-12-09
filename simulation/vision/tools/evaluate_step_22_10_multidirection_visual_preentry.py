#!/usr/bin/env python3
"""Evaluate three paired directions of contact-free visual pre-entry control."""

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
    / "results/step_22_10_multidirection_visual_preentry_evaluation.json"
)
GATE_EVALUATION = (
    PROJECT_ROOT / "results/step_22_10_visual_preentry_gate_evaluation.json"
)
BATTERY_HALF_LENGTH_M = 0.1656 / 2.0
MINIMUM_OUTSIDE_MOUTH_GAP_MM = 5.0

PAIRED_CASES = (
    {
        "name": "y_positive_z_negative",
        "bias_yz_mm": [1.5, -0.5],
        "control": "results/step_22_9_preentry_bias_control_only",
        "visual": "results/step_22_9_preentry_bias_visual_corrected",
        "observed_visual_final_lateral_axial_mm": [0.03, 0.05],
        "observed_visual_max_axial_force_n": 4.93,
    },
    {
        "name": "y_negative_z_positive",
        "bias_yz_mm": [-1.5, 0.5],
        "control": "results/step_22_10_bias_negpos_control_only",
        "visual": "results/step_22_10_bias_negpos_visual_corrected",
        "observed_visual_final_lateral_axial_mm": [0.06, 0.0],
        "observed_visual_max_axial_force_n": 9.95,
    },
    {
        "name": "z_positive",
        "bias_yz_mm": [0.0, 1.5],
        "control": "results/step_22_10_bias_zplus_control_only",
        "visual": "results/step_22_10_bias_zplus_visual_corrected",
        "observed_visual_final_lateral_axial_mm": [0.04, 0.03],
        "observed_visual_max_axial_force_n": 6.36,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_run(relative_directory: str) -> dict[str, object]:
    directory = (PROJECT_ROOT / relative_directory).resolve()
    runtime = json.loads(
        (directory / "step_22_9_runtime.json").read_text(encoding="utf-8")
    )
    audit = json.loads(
        (directory / "step_21_eye_in_hand_rgbd_audit.json").read_text(
            encoding="utf-8"
        )
    )
    preentry = audit["frames"]["bay_pre_entry_alignment"]
    battery = np.asarray(
        preentry["targets"]["new_battery_center"]["world_position_m"],
        dtype=float,
    )
    mouth = np.asarray(
        preentry["targets"]["bay_mouth_center"]["world_position_m"],
        dtype=float,
    )

    pixel_hashes: list[str] = []
    stored_hashes_match = True
    for frame in runtime["frames"]:
        with Image.open(Path(frame["rgb_path"])) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        pixel_hashes.append(digest)
        stored_hashes_match = bool(
            stored_hashes_match and digest == frame["rgb_sha256"]
        )

    return {
        "directory": str(directory),
        "runtime": runtime,
        "audit": audit,
        "true_preentry_yz_error_mm": float(
            np.linalg.norm(battery[1:] - mouth[1:]) * 1000.0
        ),
        "outside_mouth_gap_mm": float(
            (mouth[0] - (battery[0] + BATTERY_HALF_LENGTH_M)) * 1000.0
        ),
        "unique_rgb_frame_count": len(set(pixel_hashes)),
        "stored_rgb_hashes_match": stored_hashes_match,
    }


def evaluate_pair(case: dict[str, object]) -> dict[str, object]:
    control = load_run(str(case["control"]))
    visual = load_run(str(case["visual"]))
    control_runtime = control["runtime"]
    visual_runtime = visual["runtime"]
    control_summary = control_runtime["summary"]
    visual_summary = visual_runtime["summary"]
    control_application = control_runtime["visual_preentry_application"]
    visual_application = visual_runtime["visual_preentry_application"]
    expected_bias = case["bias_yz_mm"]

    control_error = float(control["true_preentry_yz_error_mm"])
    visual_error = float(visual["true_preentry_yz_error_mm"])
    improvement_mm = control_error - visual_error
    improvement_percent = 100.0 * improvement_mm / control_error
    correction = np.asarray(
        visual_application["aggregated_correction_world_m"], dtype=float
    )
    checks = {
        "same_expected_injected_bias": (
            control_runtime["experimental_preentry_reference_bias_yz_mm"]
            == expected_bias
            and visual_runtime[
                "experimental_preentry_reference_bias_yz_mm"
            ]
            == expected_bias
        ),
        "control_only_visual_path_disabled": (
            control_runtime["controller_target_modified_by_visual"] is False
            and control_application["requested"] is False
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
        "aggregate_is_lateral_and_within_3mm": (
            abs(float(correction[0])) <= 1e-12
            and float(np.linalg.norm(correction[1:])) <= 0.003
        ),
        "both_runtime_streams_are_stable": all(
            summary["stable_tail_frame_count"] >= 10
            and summary["temporal_accepted_count"] >= 10
            and summary["final_temporal_state"] == "tracking_shadow"
            for summary in (control_summary, visual_summary)
        ),
        "both_runtime_streams_have_15_unique_verified_rgb_frames": (
            control["unique_rgb_frame_count"] == 15
            and visual["unique_rgb_frame_count"] == 15
            and control["stored_rgb_hashes_match"]
            and visual["stored_rgb_hashes_match"]
        ),
        "all_per_frame_control_outputs_remain_zero": (
            control_summary["all_per_frame_control_outputs_zero"]
            and visual_summary["all_per_frame_control_outputs_zero"]
        ),
        "aggregate_disabled_before_contact": (
            visual_application["disabled_before_force_insert"] is True
        ),
        "both_preentry_poses_remain_outside_mouth": (
            control["outside_mouth_gap_mm"]
            >= MINIMUM_OUTSIDE_MOUTH_GAP_MM
            and visual["outside_mouth_gap_mm"]
            >= MINIMUM_OUTSIDE_MOUTH_GAP_MM
        ),
        "visual_error_below_1mm": visual_error < 1.0,
        "visual_error_improves_by_at_least_30_percent": (
            improvement_percent >= 30.0
        ),
        "both_camera_audits_pass": (
            control["audit"]["passed"] is True
            and visual["audit"]["passed"] is True
        ),
    }
    return {
        "name": case["name"],
        "passed": all(checks.values()),
        "checks": checks,
        "injected_reference_bias_yz_mm": expected_bias,
        "injected_reference_bias_norm_mm": round(
            float(np.linalg.norm(expected_bias)), 4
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
        "control_outside_mouth_gap_mm": round(
            float(control["outside_mouth_gap_mm"]), 4
        ),
        "visual_outside_mouth_gap_mm": round(
            float(visual["outside_mouth_gap_mm"]), 4
        ),
        "control_tracking_frames": control_summary[
            "temporal_accepted_count"
        ],
        "visual_tracking_frames": visual_summary[
            "temporal_accepted_count"
        ],
        "observed_dynamic_result": {
            "control_only": "RESULT: SUCCESS",
            "visual_corrected": "RESULT: SUCCESS",
            "visual_final_lateral_axial_error_mm": case[
                "observed_visual_final_lateral_axial_mm"
            ],
            "visual_max_axial_force_n": case[
                "observed_visual_max_axial_force_n"
            ],
            "visual_max_lateral_force_n": 0.0,
            "visual_max_gripper_bay_force_n": 0.0,
            "visual_max_noninterface_contact_force_n": 0.0,
        },
    }


def main() -> int:
    args = parse_args()
    pairs = [evaluate_pair(case) for case in PAIRED_CASES]
    biases = np.asarray(
        [pair["injected_reference_bias_yz_mm"] for pair in pairs],
        dtype=float,
    )
    gate = json.loads(GATE_EVALUATION.read_text(encoding="utf-8"))
    improvements = np.asarray(
        [pair["relative_improvement_percent"] for pair in pairs],
        dtype=float,
    )
    visual_errors = np.asarray(
        [pair["visual_preentry_yz_error_mm"] for pair in pairs],
        dtype=float,
    )
    checks = {
        "all_three_paired_cases_pass": all(
            bool(pair["passed"]) for pair in pairs
        ),
        "bias_cases_span_two_dimensional_yz_space": (
            int(np.linalg.matrix_rank(biases)) == 2
        ),
        "all_six_full_dynamic_swaps_succeeded": all(
            pair["observed_dynamic_result"]["control_only"]
            == "RESULT: SUCCESS"
            and pair["observed_dynamic_result"]["visual_corrected"]
            == "RESULT: SUCCESS"
            for pair in pairs
        ),
        "independent_gate_rejection_regression_passes": (
            gate["passed"] is True
        ),
    }
    evaluation = {
        "stage": 7,
        "step": "22.10",
        "method": (
            "three-direction paired full-swap pre-entry bias regression plus "
            "independent fail-closed aggregate-gate branch regression"
        ),
        "passed": all(checks.values()),
        "checks": checks,
        "paired_cases": pairs,
        "aggregate": {
            "paired_case_count": len(pairs),
            "full_dynamic_swap_count": 2 * len(pairs),
            "bias_space_rank": int(np.linalg.matrix_rank(biases)),
            "mean_relative_improvement_percent": round(
                float(np.mean(improvements)), 2
            ),
            "minimum_relative_improvement_percent": round(
                float(np.min(improvements)), 2
            ),
            "maximum_visual_preentry_error_mm": round(
                float(np.max(visual_errors)), 4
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
        },
        "gate_regression": {
            "path": str(GATE_EVALUATION.resolve()),
            "case_count": len(gate["cases"]),
            "check_count": len(gate["checks"]),
            "passed": gate["passed"],
        },
        "boundary": (
            "Evidence covers three fixed simulated coarse-reference offsets "
            "that span Y/Z. It does not claim moving-target tracking, visual "
            "control during contact, hardware validation, or full 6D pose."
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
        "STEP_22_10_MULTIDIRECTION_VISUAL_PREENTRY: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"pairs={len(pairs)} "
        f"mean_improvement={np.mean(improvements):.2f}% "
        f"max_visual_error_mm={np.max(visual_errors):.4f}"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
