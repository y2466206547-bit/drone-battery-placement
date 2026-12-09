#!/usr/bin/env python3
"""Predict bay-rim corners from a no-GT center and known CAD dimensions."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "results/step_22_5_empty_bay_observation_baseline"
AUDIT_PATH = (
    ROOT
    / "results/step_22_4_rear_empty_bay_observation"
    / "step_21_eye_in_hand_rgbd_audit.json"
)

FOCAL_LENGTH_PX = 320.0
RIM_WIDTH_M = 0.0623034
RIM_HEIGHT_M = 0.048
NOMINAL_ENTRANCE_DEPTH_M = 0.18929

prediction = json.loads(
    (BASELINE_DIR / "step_22_5_empty_bay_prediction.json").read_text()
)
center = np.asarray(prediction["prediction"]["entrance_rim_center_uv"], dtype=float)
half_width_px = 0.5 * FOCAL_LENGTH_PX * RIM_WIDTH_M / NOMINAL_ENTRANCE_DEPTH_M
half_height_px = 0.5 * FOCAL_LENGTH_PX * RIM_HEIGHT_M / NOMINAL_ENTRANCE_DEPTH_M
u, v = center
corners = np.asarray(
    [
        [u - half_width_px, v - half_height_px],
        [u - half_width_px, v + half_height_px],
        [u + half_width_px, v - half_height_px],
        [u + half_width_px, v + half_height_px],
    ]
)

# Evaluation is deliberately separated from the prediction calculation above.
audit_frame = json.loads(AUDIT_PATH.read_text())["frames"]["empty_bay_observation"]
audit = audit_frame["targets"]
names = [
    "bay_mouth_y_minus_z_minus",
    "bay_mouth_y_minus_z_plus",
    "bay_mouth_y_plus_z_minus",
    "bay_mouth_y_plus_z_plus",
]
ground_truth = np.asarray([audit[name]["pixel_uv"] for name in names])
errors = np.linalg.norm(corners - ground_truth, axis=1)
camera_points = np.column_stack(
    (
        (corners[:, 0] - 320.0) / FOCAL_LENGTH_PX * NOMINAL_ENTRANCE_DEPTH_M,
        (corners[:, 1] - 240.0) / FOCAL_LENGTH_PX * NOMINAL_ENTRANCE_DEPTH_M,
        np.full(4, NOMINAL_ENTRANCE_DEPTH_M),
    )
)
q = audit_frame["camera_world_quaternion_ros"]
rotation_world_camera = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
camera_position_world = np.asarray(audit_frame["camera_world_position_m"])
world_corners = (
    rotation_world_camera @ camera_points.T
).T + camera_position_world
ground_truth_world = np.asarray([audit[name]["world_position_m"] for name in names])
world_errors = np.linalg.norm(world_corners - ground_truth_world, axis=1)

output = {
    "stage": 7,
    "step": "22.5",
    "method": "no-GT center plus known CAD rim dimensions",
    "ground_truth_accessed_during_prediction": False,
    "cad_prior": {
        "rim_width_m": RIM_WIDTH_M,
        "rim_height_m": RIM_HEIGHT_M,
        "nominal_entrance_depth_m": NOMINAL_ENTRANCE_DEPTH_M,
        "focal_length_px": FOCAL_LENGTH_PX,
    },
    "predicted_center_uv": center.tolist(),
    "predicted_corners_uv": np.round(corners, 3).tolist(),
    "predicted_corners_world_m": np.round(world_corners, 6).tolist(),
    "evaluation": {
        "ground_truth_read_after_prediction": True,
        "corner_errors_px": np.round(errors, 4).tolist(),
        "mean_corner_error_px": round(float(errors.mean()), 4),
        "max_corner_error_px": round(float(errors.max()), 4),
        "passed_under_10px": bool(np.all(errors <= 10.0)),
        "corner_errors_3d_mm": np.round(world_errors * 1000.0, 4).tolist(),
        "mean_corner_error_3d_mm": round(float(world_errors.mean() * 1000.0), 4),
        "max_corner_error_3d_mm": round(float(world_errors.max() * 1000.0), 4),
        "passed_under_5mm_3d": bool(np.all(world_errors <= 0.005)),
    },
    "boundary": (
        "This is CAD-assisted perception, not geometry recovered from image edges alone. "
        "The physical rim dimensions must be recalibrated for final hardware."
    ),
}
path = BASELINE_DIR / "step_22_5_cad_prior_rim_corners.json"
path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
print(
    "STEP_22_5_CAD_RIM_CORNERS: "
    f"{'SUCCESS' if output['evaluation']['passed_under_10px'] else 'FAILED'} "
    f"mean_error_px={errors.mean():.3f} max_error_px={errors.max():.3f}"
)
print(path)
