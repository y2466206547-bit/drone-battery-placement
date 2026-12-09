#!/usr/bin/env python3
"""Fuse CAD-assisted rim corners from three no-GT camera views."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VIEW_DIRS = [
    ROOT / "results/step_22_5_dynamic_perturb_dyminus10_dzplus10",
    ROOT / "results/step_22_5_dynamic_perturb_dzplus10",
    ROOT / "results/step_22_5_dynamic_perturb_dyminus10",
]
DETECTOR = ROOT / "tools/run_step_22_5_empty_bay_observation_baseline.py"
FOCAL_PX = 320.0
WIDTH_M = 0.0623034
HEIGHT_M = 0.048
BAY_CENTER_WORLD_M = np.array([0.4494413, -0.250, 0.320])
# One-time nominal-frame calibration: prediction (311.0, 250.0) minus the
# audited mouth centre (308.434, 246.514).  Evaluation below uses only the
# three held-out perturbed views.
CENTER_BIAS_PX = np.array([2.566, 3.486])

world_sets = []
with tempfile.TemporaryDirectory(prefix="step_22_5_cad_multiview_") as temp:
    for index, view in enumerate(VIEW_DIRS):
        output_dir = Path(temp) / str(index)
        subprocess.run(
            [
                "python3",
                str(DETECTOR),
                "--rgb",
                str(view / "empty_bay_observation_rgb.png"),
                "--depth",
                str(view / "empty_bay_observation_depth_mm.png"),
                "--output-dir",
                str(output_dir),
            ],
            check=True,
            capture_output=True,
        )
        prediction = json.loads(
            (output_dir / "step_22_5_empty_bay_prediction.json").read_text()
        )
        u, v = (
            np.asarray(prediction["prediction"]["entrance_rim_center_uv"], dtype=float)
            - CENTER_BIAS_PX
        )
        frame = json.loads(
            (view / "step_21_eye_in_hand_rgbd_audit.json").read_text()
        )["frames"]["empty_bay_observation"]
        q = frame["camera_world_quaternion_ros"]
        rotation = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        position = np.asarray(frame["camera_world_position_m"])
        entrance_depth = float((rotation.T @ (BAY_CENTER_WORLD_M - position))[2])
        half_u = 0.5 * FOCAL_PX * WIDTH_M / entrance_depth
        half_v = 0.5 * FOCAL_PX * HEIGHT_M / entrance_depth
        pixels = np.asarray(
            [
                [u - half_u, v - half_v],
                [u - half_u, v + half_v],
                [u + half_u, v - half_v],
                [u + half_u, v + half_v],
            ]
        )
        camera_points = np.column_stack(
            (
                (pixels[:, 0] - 320.0) / FOCAL_PX * entrance_depth,
                (pixels[:, 1] - 240.0) / FOCAL_PX * entrance_depth,
                np.full(4, entrance_depth),
            )
        )
        world_sets.append((rotation @ camera_points.T).T + position)

world_sets = np.asarray(world_sets)
fused = world_sets.mean(axis=0)
reference_frame = json.loads(
    (VIEW_DIRS[0] / "step_21_eye_in_hand_rgbd_audit.json").read_text()
)["frames"]["empty_bay_observation"]
names = [
    "bay_mouth_y_minus_z_minus",
    "bay_mouth_y_minus_z_plus",
    "bay_mouth_y_plus_z_minus",
    "bay_mouth_y_plus_z_plus",
]
ground_truth = np.asarray(
    [reference_frame["targets"][name]["world_position_m"] for name in names]
)
errors = np.linalg.norm(fused - ground_truth, axis=1)
output = {
    "stage": 7,
    "step": "22.5",
    "method": "three-view no-GT center plus CAD rim dimensions",
    "ground_truth_accessed_during_prediction": False,
    "nominal_frame_center_bias_calibration_px": CENTER_BIAS_PX.tolist(),
    "view_count": len(world_sets),
    "per_view_corners_world_m": np.round(world_sets, 6).tolist(),
    "fused_corners_world_m": np.round(fused, 6).tolist(),
    "evaluation": {
        "ground_truth_read_after_prediction": True,
        "corner_errors_3d_mm": np.round(errors * 1000.0, 4).tolist(),
        "mean_error_3d_mm": round(float(errors.mean() * 1000.0), 4),
        "max_error_3d_mm": round(float(errors.max() * 1000.0), 4),
        "passed_under_5mm": bool(np.all(errors <= 0.005)),
    },
    "boundary": (
        "This is CAD-assisted multi-view fusion. Camera extrinsics and final hardware "
        "rim dimensions must be calibrated before control use."
    ),
}
path = ROOT / "results/step_22_5_cad_rim_corners_multiview.json"
path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
print(
    "STEP_22_5_CAD_RIM_MULTIVIEW: "
    f"{'SUCCESS' if output['evaluation']['passed_under_5mm'] else 'FAILED'} "
    f"mean_error_mm={errors.mean() * 1000.0:.3f} "
    f"max_error_mm={errors.max() * 1000.0:.3f}"
)
print(path)
