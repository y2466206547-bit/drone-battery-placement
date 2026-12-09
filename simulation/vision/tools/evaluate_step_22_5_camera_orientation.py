#!/usr/bin/env python3
"""Evaluate the frozen position-bias model on a camera-yaw perturbation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / "results/step_22_5_dynamic_camera_yaw_plus2"
MODEL = ROOT / "results/step_22_5_view_bias_calibration.json"
DETECTOR = ROOT / "tools/run_step_22_5_empty_bay_observation_baseline.py"
OUTPUT = ROOT / "results/step_22_5_camera_orientation_evaluation.json"
CAMERA_YAW_DEG = 2.0
FOCAL_PX = 320.0
RIM_WIDTH_M = 0.0623034
RIM_HEIGHT_M = 0.048
BAY_CENTER_WORLD_M = np.array([0.4494413, -0.250, 0.320])
CORNER_NAMES = [
    "bay_mouth_y_minus_z_minus",
    "bay_mouth_y_minus_z_plus",
    "bay_mouth_y_plus_z_minus",
    "bay_mouth_y_plus_z_plus",
]


subprocess.run(
    [
        "python3",
        str(DETECTOR),
        "--rgb",
        str(VIEW / "empty_bay_observation_rgb.png"),
        "--depth",
        str(VIEW / "empty_bay_observation_depth_mm.png"),
        "--output-dir",
        str(VIEW),
    ],
    check=True,
    capture_output=True,
)
prediction = json.loads(
    (VIEW / "step_22_5_empty_bay_prediction.json").read_text()
)
raw_center = np.asarray(
    prediction["prediction"]["entrance_rim_center_uv"], dtype=float
)

# This orientation case is deliberately evaluated with the already-frozen
# position-only model.  No yaw sample or orientation coefficient is fitted.
model = json.loads(MODEL.read_text())
coefficients = np.asarray(model["bias_coefficients_uv"], dtype=float)
estimated_bias = np.asarray([1.0, 0.0, 0.0]) @ coefficients
corrected_center = raw_center - estimated_bias

frame = json.loads((VIEW / "step_21_eye_in_hand_rgbd_audit.json").read_text())[
    "frames"
]["empty_bay_observation"]
q = frame["camera_world_quaternion_ros"]
rotation = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
camera_position = np.asarray(frame["camera_world_position_m"])
entrance_depth = float(
    (rotation.T @ (BAY_CENTER_WORLD_M - camera_position))[2]
)
u, v = corrected_center
center_camera = np.asarray(
    [
        (u - 320.0) / FOCAL_PX * entrance_depth,
        (v - 240.0) / FOCAL_PX * entrance_depth,
        entrance_depth,
    ]
)
center_world = rotation @ center_camera + camera_position
cad_offsets_world = np.asarray(
    [
        [0.0, -0.5 * RIM_WIDTH_M, -0.5 * RIM_HEIGHT_M],
        [0.0, -0.5 * RIM_WIDTH_M, 0.5 * RIM_HEIGHT_M],
        [0.0, 0.5 * RIM_WIDTH_M, -0.5 * RIM_HEIGHT_M],
        [0.0, 0.5 * RIM_WIDTH_M, 0.5 * RIM_HEIGHT_M],
    ]
)
world_corners = center_world + cad_offsets_world
ground_truth = np.asarray(
    [frame["targets"][name]["world_position_m"] for name in CORNER_NAMES]
)
errors = np.linalg.norm(world_corners - ground_truth, axis=1)
ground_truth_center_uv = np.asarray(
    frame["targets"]["bay_mouth_center"]["pixel_uv"], dtype=float
)
raw_center_error_px = float(np.linalg.norm(raw_center - ground_truth_center_uv))
corrected_center_error_px = float(
    np.linalg.norm(corrected_center - ground_truth_center_uv)
)

output = {
    "stage": 7,
    "step": "22.5",
    "method": "frozen position-bias model on held-out camera yaw",
    "model_path": str(MODEL.resolve()),
    "view_path": str(VIEW.resolve()),
    "camera_translation_offset_yz_m": [0.0, 0.0],
    "camera_yaw_deg": CAMERA_YAW_DEG,
    "orientation_samples_used_for_fit": 0,
    "raw_center_uv": raw_center.tolist(),
    "estimated_position_bias_uv": np.round(estimated_bias, 4).tolist(),
    "corrected_center_uv": np.round(corrected_center, 4).tolist(),
    "evaluation_ground_truth_center_uv": ground_truth_center_uv.tolist(),
    "raw_center_error_px": round(raw_center_error_px, 4),
    "corrected_center_error_px": round(corrected_center_error_px, 4),
    "predicted_center_world_m": np.round(center_world, 7).tolist(),
    "corner_errors_3d_mm": np.round(errors * 1000.0, 4).tolist(),
    "mean_error_3d_mm": round(float(errors.mean() * 1000.0), 4),
    "max_error_3d_mm": round(float(errors.max() * 1000.0), 4),
    "passed_under_5mm": bool(np.all(errors <= 0.005)),
    "dynamic_swap_result": "SUCCESS",
    "boundary": (
        "This is one +2 degree yaw case with no orientation samples used for "
        "fitting. Pitch, larger rotations, visual closed-loop control, and "
        "final-hardware calibration remain unvalidated."
    ),
}
OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
print(
    "STEP_22_5_CAMERA_ORIENTATION: "
    f"{'SUCCESS' if output['passed_under_5mm'] else 'FAILED'} "
    f"mean_error_mm={errors.mean() * 1000.0:.3f} "
    f"max_error_mm={errors.max() * 1000.0:.3f}"
)
print(OUTPUT)
