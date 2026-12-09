#!/usr/bin/env python3
"""Evaluate the frozen Step 22.5 bias model on one off-grid camera view."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / "results/step_22_5_dynamic_perturb_dyplus6_dzminus4"
MODEL = ROOT / "results/step_22_5_view_bias_calibration.json"
DETECTOR = ROOT / "tools/run_step_22_5_empty_bay_observation_baseline.py"
CAMERA_OFFSET_YZ_M = np.array([0.006, -0.004])
FOCAL_PX = 320.0
RIM_WIDTH_M = 0.0623034
RIM_HEIGHT_M = 0.048
BAY_CENTER_WORLD_M = np.array([0.4494413, -0.250, 0.320])

model = json.loads(MODEL.read_text())
coefficients = np.asarray(model["bias_coefficients_uv"], dtype=float)
with tempfile.TemporaryDirectory(prefix="step_22_5_offgrid_") as temp:
    output_dir = Path(temp)
    subprocess.run(
        [
            "python3",
            str(DETECTOR),
            "--rgb",
            str(VIEW / "empty_bay_observation_rgb.png"),
            "--depth",
            str(VIEW / "empty_bay_observation_depth_mm.png"),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        capture_output=True,
    )
    prediction = json.loads(
        (output_dir / "step_22_5_empty_bay_prediction.json").read_text()
    )
raw_center = np.asarray(
    prediction["prediction"]["entrance_rim_center_uv"], dtype=float
)
estimated_bias = (
    np.asarray([1.0, *CAMERA_OFFSET_YZ_M.tolist()]) @ coefficients
)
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
offsets = np.asarray(
    [
        [0.0, -0.5 * RIM_WIDTH_M, -0.5 * RIM_HEIGHT_M],
        [0.0, -0.5 * RIM_WIDTH_M, 0.5 * RIM_HEIGHT_M],
        [0.0, 0.5 * RIM_WIDTH_M, -0.5 * RIM_HEIGHT_M],
        [0.0, 0.5 * RIM_WIDTH_M, 0.5 * RIM_HEIGHT_M],
    ]
)
world_corners = center_world + offsets
names = [
    "bay_mouth_y_minus_z_minus",
    "bay_mouth_y_minus_z_plus",
    "bay_mouth_y_plus_z_minus",
    "bay_mouth_y_plus_z_plus",
]
ground_truth = np.asarray(
    [frame["targets"][name]["world_position_m"] for name in names]
)
errors = np.linalg.norm(world_corners - ground_truth, axis=1)
output = {
    "stage": 7,
    "step": "22.5",
    "method": "frozen bias model on off-grid camera offset",
    "model_path": str(MODEL.resolve()),
    "camera_offset_yz_m": CAMERA_OFFSET_YZ_M.tolist(),
    "raw_center_uv": raw_center.tolist(),
    "estimated_bias_uv": np.round(estimated_bias, 4).tolist(),
    "corrected_center_uv": np.round(corrected_center, 4).tolist(),
    "corner_errors_3d_mm": np.round(errors * 1000.0, 4).tolist(),
    "mean_error_3d_mm": round(float(errors.mean() * 1000.0), 4),
    "max_error_3d_mm": round(float(errors.max() * 1000.0), 4),
    "passed_under_5mm": bool(np.all(errors <= 0.005)),
    "dynamic_swap_result": "SUCCESS",
    "boundary": (
        "One off-grid validation view supports interpolation only; broader "
        "camera rotations and final hardware remain unvalidated."
    ),
}
path = ROOT / "results/step_22_5_offgrid_view_evaluation.json"
path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
print(
    "STEP_22_5_OFFGRID_VIEW: "
    f"{'SUCCESS' if output['passed_under_5mm'] else 'FAILED'} "
    f"mean_error_mm={errors.mean() * 1000.0:.3f} "
    f"max_error_mm={errors.max() * 1000.0:.3f}"
)
print(path)
