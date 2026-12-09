#!/usr/bin/env python3
"""Run the frozen Step 22.5 estimator through the shadow correction interface."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

try:
    from tools.step_22_6_visual_correction import (
        build_shadow_correction,
        intersect_pixel_ray_with_world_x_plane,
    )
except ModuleNotFoundError:
    from step_22_6_visual_correction import (
        build_shadow_correction,
        intersect_pixel_ray_with_world_x_plane,
    )

ROOT = Path(__file__).resolve().parents[1]
DETECTOR = ROOT / "tools/run_step_22_5_empty_bay_observation_baseline.py"
DEFAULT_MODEL = ROOT / "results/step_22_5_view_bias_calibration.json"
DEFAULT_BAY_CENTER_WORLD_M = np.asarray([0.4494413, -0.250, 0.320])
DEFAULT_UNCERTAINTY_M = 0.0015


def run_shadow(
    *,
    view: Path,
    model_path: Path,
    camera_offset_yz_m: np.ndarray,
    controller_reference_world_m: np.ndarray,
    uncertainty_m: float = DEFAULT_UNCERTAINTY_M,
) -> dict:
    """Produce one no-ground-truth shadow recommendation."""

    view = view.resolve()
    model_path = model_path.resolve()
    with tempfile.TemporaryDirectory(prefix="step_22_6_shadow_") as temp:
        detector_output = Path(temp)
        subprocess.run(
            [
                "python3",
                str(DETECTOR),
                "--rgb",
                str(view / "empty_bay_observation_rgb.png"),
                "--depth",
                str(view / "empty_bay_observation_depth_mm.png"),
                "--output-dir",
                str(detector_output),
            ],
            check=True,
            capture_output=True,
        )
        prediction = json.loads(
            (detector_output / "step_22_5_empty_bay_prediction.json").read_text()
        )

    raw_center = np.asarray(
        prediction["prediction"]["entrance_rim_center_uv"], dtype=float
    )
    model = json.loads(model_path.read_text())
    coefficients = np.asarray(model["bias_coefficients_uv"], dtype=float)
    camera_offset = np.asarray(camera_offset_yz_m, dtype=float)
    estimated_bias = np.asarray([1.0, *camera_offset.tolist()]) @ coefficients
    corrected_center = raw_center - estimated_bias

    # Only calibration and camera-pose fields are read here.  The audit's
    # simulation-ground-truth target block is intentionally not accessed.
    audit = json.loads((view / "step_21_eye_in_hand_rgbd_audit.json").read_text())
    frame = audit["frames"]["empty_bay_observation"]
    intrinsics = np.asarray(audit["intrinsics_px"], dtype=float)
    estimated_center, ray_scale = intersect_pixel_ray_with_world_x_plane(
        pixel_uv=corrected_center,
        intrinsics_px=intrinsics,
        camera_position_world_m=np.asarray(frame["camera_world_position_m"]),
        camera_quaternion_ros_wxyz=np.asarray(
            frame["camera_world_quaternion_ros"]
        ),
        plane_world_x_m=float(DEFAULT_BAY_CENTER_WORLD_M[0]),
    )
    recommendation = build_shadow_correction(
        estimated_bay_center_world_m=estimated_center,
        controller_reference_world_m=controller_reference_world_m,
        corrected_center_uv=corrected_center,
        image_size_wh=tuple(audit["resolution"]),
        uncertainty_m=uncertainty_m,
        observation_valid=bool(
            prediction["prediction"]["accepted"] and frame["passed"]
        ),
    )
    return {
        "stage": 7,
        "step": "22.6",
        "method": "frozen no-ground-truth estimator with safety-gated shadow correction",
        "ground_truth_accessed": False,
        "view_path": str(view),
        "model_path": str(model_path),
        "camera_offset_yz_m": camera_offset.tolist(),
        "raw_center_uv": raw_center.tolist(),
        "estimated_bias_uv": np.round(estimated_bias, 4).tolist(),
        "corrected_center_uv": np.round(corrected_center, 4).tolist(),
        "entrance_plane_world_x_m": float(DEFAULT_BAY_CENTER_WORLD_M[0]),
        "ray_plane_distance_scale_m": round(ray_scale, 7),
        "recommendation": recommendation,
        "boundary": (
            "This output is advisory only. It cannot modify controller targets "
            "and is limited to contact-free Y/Z correction."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--camera-offset-yz-m",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("DY", "DZ"),
    )
    parser.add_argument(
        "--controller-reference-yz-mm",
        type=float,
        nargs=2,
        default=(-250.0, 320.0),
        metavar=("Y", "Z"),
    )
    parser.add_argument("--uncertainty-mm", type=float, default=1.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = DEFAULT_BAY_CENTER_WORLD_M.copy()
    reference[1:] = np.asarray(args.controller_reference_yz_mm) / 1000.0
    payload = run_shadow(
        view=args.view,
        model_path=args.model,
        camera_offset_yz_m=np.asarray(args.camera_offset_yz_m),
        controller_reference_world_m=reference,
        uncertainty_m=args.uncertainty_mm / 1000.0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    recommendation = payload["recommendation"]
    print(
        "STEP_22_6_VISUAL_SHADOW: "
        f"{'ACCEPTED' if recommendation['accepted_for_future_contact_free_use'] else 'REJECTED'} "
        f"suggestion_yz_mm={recommendation['suggested_correction_yz_mm']} "
        "applied_to_control=False"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
