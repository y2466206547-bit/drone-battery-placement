#!/usr/bin/env python3
"""Evaluate Step 22.6 shadow corrections and explicit safety rejections."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    from tools.run_step_22_6_visual_shadow import (
        DEFAULT_BAY_CENTER_WORLD_M,
        DEFAULT_MODEL,
        run_shadow,
    )
    from tools.step_22_6_visual_correction import build_shadow_correction
except ModuleNotFoundError:
    from run_step_22_6_visual_shadow import (
        DEFAULT_BAY_CENTER_WORLD_M,
        DEFAULT_MODEL,
        run_shadow,
    )
    from step_22_6_visual_correction import build_shadow_correction

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_22_6_visual_shadow_evaluation.json"
CASES = [
    {
        "view": ROOT / "results/step_22_5_dynamic_perturb_dyplus10",
        "camera_offset_yz_m": [0.010, 0.0],
        "controller_reference_offset_yz_mm": [2.0, -2.0],
    },
    {
        "view": ROOT / "results/step_22_5_dynamic_perturb_dzminus10",
        "camera_offset_yz_m": [0.0, -0.010],
        "controller_reference_offset_yz_mm": [-2.0, 2.0],
    },
    {
        "view": ROOT / "results/step_22_5_dynamic_perturb_dyplus6_dzminus4",
        "camera_offset_yz_m": [0.006, -0.004],
        "controller_reference_offset_yz_mm": [1.5, 1.0],
    },
    {
        "view": ROOT / "results/step_22_5_dynamic_camera_yaw_plus2",
        "camera_offset_yz_m": [0.0, 0.0],
        "controller_reference_offset_yz_mm": [-1.5, -1.0],
    },
]

rows = []
errors = []
for case in CASES:
    reference = DEFAULT_BAY_CENTER_WORLD_M.copy()
    reference[1:] += (
        np.asarray(case["controller_reference_offset_yz_mm"], dtype=float)
        / 1000.0
    )
    shadow = run_shadow(
        view=case["view"],
        model_path=DEFAULT_MODEL,
        camera_offset_yz_m=np.asarray(case["camera_offset_yz_m"]),
        controller_reference_world_m=reference,
    )
    recommendation = shadow["recommendation"]

    # Ground truth is accessed only after the shadow output has been produced.
    audit = json.loads(
        (case["view"] / "step_21_eye_in_hand_rgbd_audit.json").read_text()
    )
    ground_truth_center = np.asarray(
        audit["frames"]["empty_bay_observation"]["targets"]["bay_mouth_center"][
            "world_position_m"
        ]
    )
    ground_truth_correction = np.zeros(3)
    ground_truth_correction[1:] = ground_truth_center[1:] - reference[1:]
    suggested = np.asarray(
        recommendation["suggested_correction_world_m"], dtype=float
    )
    error = float(np.linalg.norm(suggested[1:] - ground_truth_correction[1:]))
    errors.append(error)
    rows.append(
        {
            "view": case["view"].name,
            "camera_offset_yz_m": case["camera_offset_yz_m"],
            "controller_reference_offset_yz_mm": case[
                "controller_reference_offset_yz_mm"
            ],
            "corrected_center_uv": shadow["corrected_center_uv"],
            "suggested_correction_yz_mm": recommendation[
                "suggested_correction_yz_mm"
            ],
            "ground_truth_correction_yz_mm": np.round(
                ground_truth_correction[1:] * 1000.0, 4
            ).tolist(),
            "correction_error_mm": round(error * 1000.0, 4),
            "accepted": recommendation[
                "accepted_for_future_contact_free_use"
            ],
            "applied_to_control": recommendation["applied_to_control"],
        }
    )

reference = DEFAULT_BAY_CENTER_WORLD_M.copy()
safety_rejections = {}
for name, estimated, uncertainty, observation_valid in [
    (
        "over_5mm_norm",
        reference + np.asarray([0.0, 0.006, 0.0]),
        0.0015,
        True,
    ),
    (
        "uncertainty_over_2mm",
        reference + np.asarray([0.0, 0.001, 0.001]),
        0.0030,
        True,
    ),
    (
        "invalid_observation",
        reference + np.asarray([0.0, 0.001, 0.001]),
        0.0015,
        False,
    ),
    (
        "nonfinite_estimate",
        reference + np.asarray([0.0, np.nan, 0.001]),
        0.0015,
        True,
    ),
]:
    result = build_shadow_correction(
        estimated_bay_center_world_m=estimated,
        controller_reference_world_m=reference,
        corrected_center_uv=np.asarray([320.0, 240.0]),
        image_size_wh=(640, 480),
        uncertainty_m=uncertainty,
        observation_valid=observation_valid,
    )
    safety_rejections[name] = {
        "accepted": result["accepted_for_future_contact_free_use"],
        "rejection_reasons": result["rejection_reasons"],
        "applied_to_control": result["applied_to_control"],
    }

errors_array = np.asarray(errors)
all_normal_accepted = all(row["accepted"] for row in rows)
all_shadow_only = all(not row["applied_to_control"] for row in rows)
all_rejections_worked = all(
    not row["accepted"] and not row["applied_to_control"]
    for row in safety_rejections.values()
)
output = {
    "stage": 7,
    "step": "22.6",
    "method": "held-out shadow correction and safety-gate evaluation",
    "normal_case_count": len(rows),
    "cases": rows,
    "summary": {
        "mean_correction_error_mm": round(
            float(errors_array.mean() * 1000.0), 4
        ),
        "max_correction_error_mm": round(
            float(errors_array.max() * 1000.0), 4
        ),
        "all_normal_cases_accepted": all_normal_accepted,
        "all_outputs_shadow_only": all_shadow_only,
        "all_errors_under_2mm": bool(np.all(errors_array <= 0.002)),
    },
    "safety_rejection_tests": safety_rejections,
    "all_safety_rejections_worked": all_rejections_worked,
    "passed": bool(
        all_normal_accepted
        and all_shadow_only
        and np.all(errors_array <= 0.002)
        and all_rejections_worked
    ),
    "boundary": (
        "The interface estimates contact-free Y/Z correction only and never "
        "modifies control. Dynamic visual closed-loop application, delay, "
        "dropout, larger rotations, and hardware remain unvalidated."
    ),
}
OUTPUT.write_text(
    json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
)
print(
    "STEP_22_6_VISUAL_SHADOW_EVALUATION: "
    f"{'SUCCESS' if output['passed'] else 'FAILED'} "
    f"mean_error_mm={errors_array.mean() * 1000.0:.3f} "
    f"max_error_mm={errors_array.max() * 1000.0:.3f} "
    f"safety_rejections={len(safety_rejections)}"
)
print(OUTPUT)
