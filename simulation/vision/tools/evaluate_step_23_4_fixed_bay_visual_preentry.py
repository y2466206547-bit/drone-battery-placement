#!/usr/bin/env python3
"""Evaluate the Step 23.4 fixed-camera control/visual full-swap pair."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from tools.step_22_10_visual_preentry_gate import (
        aggregate_visual_preentry_correction,
    )
except ModuleNotFoundError:
    from step_22_10_visual_preentry_gate import (
        aggregate_visual_preentry_correction,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTROL = (
    PROJECT_ROOT / "results/step_23_4_fixed_bay_pair_control_ypos_zneg"
)
DEFAULT_VISUAL = (
    PROJECT_ROOT / "results/step_23_4_fixed_bay_pair_visual_ypos_zneg"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results/step_23_4_fixed_bay_pair_evaluation.json"
)
EXPECTED_BIAS_YZ_MM = [1.5, -0.5]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=DEFAULT_CONTROL)
    parser.add_argument("--visual", type=Path, default=DEFAULT_VISUAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_run(directory: Path) -> dict[str, object]:
    directory = directory.resolve()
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
        hashes_match = hashes_match and digest == frame["rgb_sha256"]
    return {
        "directory": str(directory),
        "runtime": runtime,
        "audit": audit,
        "unique_rgb_frame_count": len(set(hashes)),
        "stored_rgb_hashes_match": hashes_match,
    }


def exercise_failure_closed_gate() -> tuple[dict[str, object], bool]:
    def repeated(
        vector: list[float],
        count: int = 10,
    ) -> list[list[float]]:
        return [vector.copy() for _ in range(count)]

    cases = {
        "nominal_accepted": (
            repeated([0.0, -0.0015, 0.0005]),
            True,
            "tracking_median_within_contact_free_limit",
        ),
        "insufficient_frames_rejected": (
            repeated([0.0, -0.0015, 0.0005], count=9),
            False,
            "insufficient_tracking_frames",
        ),
        "nonfinite_rejected": (
            repeated([0.0, float("nan"), 0.0]),
            False,
            "nonfinite_aggregate",
        ),
        "axial_component_rejected": (
            repeated([0.00001, -0.0015, 0.0005]),
            False,
            "axial_correction_forbidden",
        ),
        "over_3mm_rejected": (
            repeated([0.0, 0.003001, 0.0]),
            False,
            "aggregate_exceeds_3mm_contact_free_limit",
        ),
    }
    evaluated: dict[str, object] = {}
    passed = True
    for name, (suggestions, expected_accepted, expected_reason) in cases.items():
        decision = aggregate_visual_preentry_correction(suggestions)
        rejected_output_is_finite_zero = bool(
            decision["accepted"]
            or (
                np.all(
                    np.isfinite(
                        decision["applied_control_correction_world_m"]
                    )
                )
                and np.allclose(
                    decision["applied_control_correction_world_m"],
                    np.zeros(3),
                    atol=0.0,
                    rtol=0.0,
                )
            )
        )
        case_passed = bool(
            decision["accepted"] == expected_accepted
            and decision["reason"] == expected_reason
            and rejected_output_is_finite_zero
        )
        passed = passed and case_passed
        evaluated[name] = {
            "passed": case_passed,
            "expected_accepted": expected_accepted,
            "expected_reason": expected_reason,
            "decision": decision,
            "rejected_output_is_finite_zero": (
                rejected_output_is_finite_zero
            ),
        }
    return evaluated, passed


def main() -> int:
    args = parse_args()
    control = load_run(args.control)
    visual = load_run(args.visual)
    control_runtime = control["runtime"]
    visual_runtime = visual["runtime"]
    control_summary = control_runtime["summary"]
    visual_summary = visual_runtime["summary"]
    control_application = control_runtime["visual_preentry_application"]
    visual_application = visual_runtime["visual_preentry_application"]
    control_outcome = control_runtime["control_outcome"]
    visual_outcome = visual_runtime["control_outcome"]
    control_audit = control["audit"]
    visual_audit = visual["audit"]

    control_error = float(control_outcome["true_preentry_yz_error_mm"])
    visual_error = float(visual_outcome["true_preentry_yz_error_mm"])
    absolute_improvement = control_error - visual_error
    relative_improvement = 100.0 * absolute_improvement / control_error
    gate_cases, gate_passed = exercise_failure_closed_gate()

    def stream_passed(
        summary: dict[str, object],
        run: dict[str, object],
    ) -> bool:
        return bool(
            summary["frame_count"] == 24
            and summary["spatial_accepted_count"] == 24
            and summary["tracking_frame_count"] >= 20
            and summary["final_temporal_state"] == "tracking_shadow"
            and summary["all_per_frame_control_outputs_zero"]
            and run["unique_rgb_frame_count"] == 24
            and run["stored_rgb_hashes_match"]
        )

    def physical_rig_passed(audit: dict[str, object]) -> bool:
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
            and float(clearance["minimum_signed_clearance_m"]) >= 0.010
        )

    checks = {
        "both_runs_are_step_23_4": (
            control_runtime["step"] == "23.4"
            and visual_runtime["step"] == "23.4"
        ),
        "same_injected_reference_bias": (
            control_runtime["experimental_preentry_reference_bias_yz_mm"]
            == EXPECTED_BIAS_YZ_MM
            and visual_runtime["experimental_preentry_reference_bias_yz_mm"]
            == EXPECTED_BIAS_YZ_MM
        ),
        "both_physical_rigs_static_collidable_and_clear": (
            physical_rig_passed(control_audit)
            and physical_rig_passed(visual_audit)
        ),
        "both_live_streams_pass": (
            stream_passed(control_summary, control)
            and stream_passed(visual_summary, visual)
        ),
        "control_visual_application_disabled": (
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
            float(visual_application["aggregated_correction_norm_mm"]) <= 3.0
            and abs(
                float(
                    visual_application[
                        "applied_control_correction_world_m"
                    ][0]
                )
            )
            <= 1e-12
        ),
        "both_full_swaps_succeeded": (
            control_outcome["full_task_result"] == "SUCCESS"
            and visual_outcome["full_task_result"] == "SUCCESS"
            and control_outcome["new_battery_seated"]
            and visual_outcome["new_battery_seated"]
        ),
        "both_preentry_targets_remain_outside_mouth": (
            float(control_outcome["outside_mouth_gap_mm"]) >= 5.0
            and float(visual_outcome["outside_mouth_gap_mm"]) >= 5.0
        ),
        "visual_error_below_0_25mm": visual_error < 0.25,
        "visual_improvement_at_least_80_percent": (
            relative_improvement >= 80.0
        ),
        "visual_disabled_before_contact": (
            visual_application["disabled_before_force_insert"] is True
            and visual_outcome["visual_disabled_before_force_insert"] is True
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
            control_outcome["visual_observation_added_robot_motion"] is False
            and visual_outcome[
                "visual_observation_added_robot_motion"
            ]
            is False
        ),
        "fixed_camera_aggregate_gate_fails_closed": gate_passed,
    }
    evaluation = {
        "stage": 7,
        "step": "23.4",
        "method": (
            "paired full-swap comparison using the same fixed physical RGB-D "
            "rig and identical bounded contact-free pre-entry reference bias"
        ),
        "passed": all(checks.values()),
        "checks": checks,
        "experiment": {
            "injected_reference_bias_yz_mm": EXPECTED_BIAS_YZ_MM,
            "injected_reference_bias_norm_mm": round(
                float(np.linalg.norm(EXPECTED_BIAS_YZ_MM)),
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
            "absolute_improvement_mm": round(absolute_improvement, 4),
            "relative_improvement_percent": round(relative_improvement, 2),
            "control_outside_mouth_gap_mm": control_outcome[
                "outside_mouth_gap_mm"
            ],
            "visual_outside_mouth_gap_mm": visual_outcome[
                "outside_mouth_gap_mm"
            ],
        },
        "physical_rig": {
            "component_count": 4,
            "all_components_static_with_collision": True,
            "minimum_dynamic_clearance_mm": round(
                min(
                    float(
                        control_audit["dynamic_clearance"][
                            "minimum_signed_clearance_m"
                        ]
                    ),
                    float(
                        visual_audit["dynamic_clearance"][
                            "minimum_signed_clearance_m"
                        ]
                    ),
                )
                * 1000.0,
                4,
            ),
        },
        "dynamic_results": {
            "control": control_outcome,
            "visual": visual_outcome,
        },
        "failure_closed_gate_regression": {
            "passed": gate_passed,
            "case_count": len(gate_cases),
            "cases": gate_cases,
        },
        "boundary": (
            "This validates one simulated Y/Z bias pair. The fixed camera "
            "aggregate is applied once outside the mouth and disabled before "
            "the frozen Stage 6 contact controller."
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
        "STEP_23_4_FIXED_BAY_PAIR: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"control_mm={control_error:.4f} "
        f"visual_mm={visual_error:.4f} "
        f"improvement={relative_improvement:.2f}%"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
