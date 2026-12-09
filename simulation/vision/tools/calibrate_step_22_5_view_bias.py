#!/usr/bin/env python3
"""Fit camera-offset-dependent pixel bias and evaluate on held-out views."""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DETECTOR = ROOT / "tools/run_step_22_5_empty_bay_observation_baseline.py"
FOCAL_PX = 320.0
RIM_WIDTH_M = 0.0623034
RIM_HEIGHT_M = 0.048
BAY_CENTER_WORLD_M = np.array([0.4494413, -0.250, 0.320])

TRAIN = [
    (
        ROOT / "results/step_22_4_rear_empty_bay_observation",
        0.0,
        0.0,
    ),
    (
        ROOT / "results/step_22_5_dynamic_perturb_dyminus10_dzplus10",
        -0.01,
        0.01,
    ),
    (
        ROOT / "results/step_22_5_dynamic_perturb_dzplus10",
        0.0,
        0.01,
    ),
    (
        ROOT / "results/step_22_5_dynamic_perturb_dyminus10",
        -0.01,
        0.0,
    ),
]
VALIDATION = [
    (
        ROOT / "results/step_22_5_dynamic_perturb_dyplus10",
        0.01,
        0.0,
    ),
    (
        ROOT / "results/step_22_5_dynamic_perturb_dzminus10",
        0.0,
        -0.01,
    ),
]


def infer_center(view: Path, output_dir: Path) -> np.ndarray:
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
    result = json.loads(
        (output_dir / "step_22_5_empty_bay_prediction.json").read_text()
    )
    return np.asarray(result["prediction"]["entrance_rim_center_uv"], dtype=float)


def audit_frame(view: Path) -> dict:
    return json.loads((view / "step_21_eye_in_hand_rgbd_audit.json").read_text())[
        "frames"
    ]["empty_bay_observation"]


with tempfile.TemporaryDirectory(prefix="step_22_5_bias_") as temp:
    temp = Path(temp)
    train_rows = []
    design = []
    bias = []
    for index, (view, dy, dz) in enumerate(TRAIN):
        predicted = infer_center(view, temp / f"train_{index}")
        frame = audit_frame(view)
        ground_truth = np.asarray(
            frame["targets"]["bay_mouth_center"]["pixel_uv"], dtype=float
        )
        design.append([1.0, dy, dz])
        bias.append(predicted - ground_truth)
        train_rows.append(
            {
                "view": view.name,
                "camera_offset_yz_m": [dy, dz],
                "predicted_center_uv": predicted.tolist(),
                "ground_truth_center_uv": ground_truth.tolist(),
                "bias_uv": np.round(predicted - ground_truth, 4).tolist(),
            }
        )
    coefficients = np.linalg.lstsq(
        np.asarray(design), np.asarray(bias), rcond=None
    )[0]

    validation_rows = []
    all_corner_errors = []
    for index, (view, dy, dz) in enumerate(VALIDATION):
        predicted = infer_center(view, temp / f"validation_{index}")
        estimated_bias = np.asarray([1.0, dy, dz]) @ coefficients
        corrected = predicted - estimated_bias
        frame = audit_frame(view)
        q = frame["camera_world_quaternion_ros"]
        rotation = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        camera_position = np.asarray(frame["camera_world_position_m"])
        entrance_depth = float(
            (rotation.T @ (BAY_CENTER_WORLD_M - camera_position))[2]
        )
        u, v = corrected
        center_camera = np.asarray(
            [
                (u - 320.0) / FOCAL_PX * entrance_depth,
                (v - 240.0) / FOCAL_PX * entrance_depth,
                entrance_depth,
            ]
        )
        predicted_center_world = rotation @ center_camera + camera_position
        cad_offsets_world = np.asarray(
            [
                [0.0, -0.5 * RIM_WIDTH_M, -0.5 * RIM_HEIGHT_M],
                [0.0, -0.5 * RIM_WIDTH_M, 0.5 * RIM_HEIGHT_M],
                [0.0, 0.5 * RIM_WIDTH_M, -0.5 * RIM_HEIGHT_M],
                [0.0, 0.5 * RIM_WIDTH_M, 0.5 * RIM_HEIGHT_M],
            ]
        )
        world = predicted_center_world + cad_offsets_world
        names = [
            "bay_mouth_y_minus_z_minus",
            "bay_mouth_y_minus_z_plus",
            "bay_mouth_y_plus_z_minus",
            "bay_mouth_y_plus_z_plus",
        ]
        ground_truth_world = np.asarray(
            [frame["targets"][name]["world_position_m"] for name in names]
        )
        corner_errors = np.linalg.norm(world - ground_truth_world, axis=1)
        all_corner_errors.extend(corner_errors.tolist())
        validation_rows.append(
            {
                "view": view.name,
                "camera_offset_yz_m": [dy, dz],
                "raw_center_uv": predicted.tolist(),
                "estimated_bias_uv": np.round(estimated_bias, 4).tolist(),
                "corrected_center_uv": np.round(corrected, 4).tolist(),
                "corner_errors_3d_mm": np.round(
                    corner_errors * 1000.0, 4
                ).tolist(),
                "mean_corner_error_3d_mm": round(
                    float(corner_errors.mean() * 1000.0), 4
                ),
                "max_corner_error_3d_mm": round(
                    float(corner_errors.max() * 1000.0), 4
                ),
            }
        )

errors = np.asarray(all_corner_errors)
output = {
    "stage": 7,
    "step": "22.5",
    "method": "linear camera-offset-to-pixel-bias calibration",
    "training_view_count": len(TRAIN),
    "held_out_validation_view_count": len(VALIDATION),
    "coefficient_layout": ["intercept", "camera_dy_m", "camera_dz_m"],
    "bias_coefficients_uv": np.round(coefficients, 6).tolist(),
    "training": train_rows,
    "validation": validation_rows,
    "summary": {
        "mean_corner_error_3d_mm": round(float(errors.mean() * 1000.0), 4),
        "max_corner_error_3d_mm": round(float(errors.max() * 1000.0), 4),
        "all_corners_under_5mm": bool(np.all(errors <= 0.005)),
    },
    "boundary": (
        "The model is calibrated only over +/-10 mm camera offsets. "
        "Final hardware requires fresh camera and rim calibration."
    ),
}
path = ROOT / "results/step_22_5_view_bias_calibration.json"
path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
print(
    "STEP_22_5_VIEW_BIAS_CALIBRATION: "
    f"{'SUCCESS' if output['summary']['all_corners_under_5mm'] else 'FAILED'} "
    f"mean_error_mm={errors.mean() * 1000.0:.3f} "
    f"max_error_mm={errors.max() * 1000.0:.3f}"
)
print(path)
