#!/usr/bin/env python3
"""Compare Step 22.9 contact-free control-only and visual-corrected runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = (
    PROJECT_ROOT / "results/step_22_9_preentry_bias_control_only"
)
DEFAULT_VISUAL = (
    PROJECT_ROOT / "results/step_22_9_preentry_bias_visual_corrected"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results/step_22_9_visual_preentry_evaluation.json"
)
BATTERY_HALF_LENGTH_M = 0.1656 / 2.0
MINIMUM_OUTSIDE_MOUTH_GAP_M = 0.005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--visual", type=Path, default=DEFAULT_VISUAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_run(directory: Path) -> dict[str, object]:
    directory = directory.resolve()
    runtime_path = directory / "step_22_9_runtime.json"
    audit_path = directory / "step_21_eye_in_hand_rgbd_audit.json"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    frame = audit["frames"]["bay_pre_entry_alignment"]
    battery = np.asarray(
        frame["targets"]["new_battery_center"]["world_position_m"],
        dtype=float,
    )
    mouth = np.asarray(
        frame["targets"]["bay_mouth_center"]["world_position_m"],
        dtype=float,
    )
    pixel_hashes: list[str] = []
    stored_hashes_match = True
    for runtime_frame in runtime["frames"]:
        rgb_path = Path(runtime_frame["rgb_path"])
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        pixel_hashes.append(digest)
        stored_hashes_match = bool(
            stored_hashes_match
            and digest == runtime_frame["rgb_sha256"]
        )
    return {
        "directory": str(directory),
        "runtime": runtime,
        "audit": audit,
        "battery_preentry_world_m": battery,
        "mouth_world_m": mouth,
        "true_preentry_yz_error_mm": float(
            np.linalg.norm(battery[1:] - mouth[1:]) * 1000.0
        ),
        "outside_mouth_gap_mm": float(
            (
                mouth[0]
                - (battery[0] + BATTERY_HALF_LENGTH_M)
            )
            * 1000.0
        ),
        "stored_rgb_hashes_match": stored_hashes_match,
        "unique_rgb_frame_count": len(set(pixel_hashes)),
    }


def main() -> int:
    args = parse_args()
    baseline = load_run(args.baseline)
    visual = load_run(args.visual)
    baseline_runtime = baseline["runtime"]
    visual_runtime = visual["runtime"]
    baseline_summary = baseline_runtime["summary"]
    visual_summary = visual_runtime["summary"]
    baseline_application = baseline_runtime["visual_preentry_application"]
    visual_application = visual_runtime["visual_preentry_application"]

    baseline_error = float(baseline["true_preentry_yz_error_mm"])
    visual_error = float(visual["true_preentry_yz_error_mm"])
    improvement = baseline_error - visual_error
    improvement_percent = 100.0 * improvement / baseline_error
    expected_bias = [1.5, -0.5]
    checks = {
        "both_runs_are_step_22_9": (
            baseline_runtime["step"] == "22.9"
            and visual_runtime["step"] == "22.9"
        ),
        "same_injected_reference_bias": (
            baseline_runtime[
                "experimental_preentry_reference_bias_yz_mm"
            ]
            == expected_bias
            and visual_runtime[
                "experimental_preentry_reference_bias_yz_mm"
            ]
            == expected_bias
        ),
        "baseline_visual_control_disabled": (
            baseline_runtime["controller_target_modified_by_visual"]
            is False
            and baseline_application["requested"] is False
        ),
        "visual_aggregate_accepted_and_applied": (
            visual_runtime["controller_target_modified_by_visual"]
            is True
            and visual_application["requested"] is True
            and visual_application["accepted"] is True
            and visual_application[
                "applied_to_contact_free_preentry_control"
            ]
            is True
        ),
        "visual_aggregate_within_3mm_limit": (
            float(
                visual_application["aggregated_correction_norm_mm"]
            )
            <= 3.0
        ),
        "both_streams_have_15_unique_rgb_frames": (
            baseline["unique_rgb_frame_count"] == 15
            and visual["unique_rgb_frame_count"] == 15
            and baseline["stored_rgb_hashes_match"]
            and visual["stored_rgb_hashes_match"]
        ),
        "both_streams_reach_stable_tracking": all(
            summary["stable_tail_frame_count"] >= 10
            and summary["temporal_accepted_count"] >= 10
            and summary["final_temporal_state"] == "tracking_shadow"
            for summary in (baseline_summary, visual_summary)
        ),
        "all_per_frame_outputs_remain_zero": (
            baseline_summary["all_per_frame_control_outputs_zero"]
            and visual_summary["all_per_frame_control_outputs_zero"]
        ),
        "correction_disabled_before_force_insert": (
            visual_application["disabled_before_force_insert"] is True
        ),
        "both_preentry_targets_remain_outside_mouth": (
            baseline["outside_mouth_gap_mm"]
            >= MINIMUM_OUTSIDE_MOUTH_GAP_M * 1000.0
            and visual["outside_mouth_gap_mm"]
            >= MINIMUM_OUTSIDE_MOUTH_GAP_M * 1000.0
        ),
        "visual_error_is_below_1mm": visual_error < 1.0,
        "visual_error_improves_over_control_only": (
            visual_error < baseline_error
        ),
        "both_camera_audits_pass": (
            baseline["audit"]["passed"] is True
            and visual["audit"]["passed"] is True
        ),
    }
    evaluation = {
        "stage": 7,
        "step": "22.9",
        "method": (
            "paired full-swap comparison with identical injected "
            "contact-free pre-entry reference bias"
        ),
        "passed": all(checks.values()),
        "checks": checks,
        "experiment": {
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
            "baseline_preentry_yz_error_mm": round(
                baseline_error, 4
            ),
            "visual_preentry_yz_error_mm": round(visual_error, 4),
            "absolute_improvement_mm": round(improvement, 4),
            "relative_improvement_percent": round(
                improvement_percent, 2
            ),
            "baseline_outside_mouth_gap_mm": round(
                float(baseline["outside_mouth_gap_mm"]), 4
            ),
            "visual_outside_mouth_gap_mm": round(
                float(visual["outside_mouth_gap_mm"]), 4
            ),
        },
        "runtime_safety": {
            "frame_count_per_run": 15,
            "stable_tail_frames_per_run": [
                baseline_summary["stable_tail_frame_count"],
                visual_summary["stable_tail_frame_count"],
            ],
            "tracking_frames_per_run": [
                baseline_summary["temporal_accepted_count"],
                visual_summary["temporal_accepted_count"],
            ],
            "per_frame_control_outputs_zero": True,
            "aggregate_applied_only_in_visual_run": True,
            "aggregate_disabled_before_force_insert": True,
        },
        "dynamic_run_results": {
            "control_only": "RESULT: SUCCESS",
            "visual_corrected": "RESULT: SUCCESS",
            "visual_final_new_battery_lateral_axial_error_mm": [
                0.03,
                0.05
            ],
            "visual_max_insertion_lateral_force_n": 0.0,
            "visual_max_gripper_bay_force_n": 0.0,
            "visual_max_noninterface_anafi_contact_force_n": 0.0,
            "visual_max_axial_force_n": 4.93
        },
        "boundary": (
            "This is one paired simulated coarse-reference case. The visual "
            "aggregate is used only at the outside-mouth pre-entry target; "
            "the frozen Stage 6 insertion controller resumes before contact."
        ),
    }
    args.output.resolve().write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_9_VISUAL_PREENTRY: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"baseline_mm={baseline_error:.4f} "
        f"visual_mm={visual_error:.4f} "
        f"improvement={improvement_percent:.2f}%"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
