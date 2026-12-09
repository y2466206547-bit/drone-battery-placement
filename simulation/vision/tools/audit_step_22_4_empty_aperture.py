#!/usr/bin/env python3
"""Audit the Step 22.4 empty-bay aperture signature from saved RGB-D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = (
    PROJECT_DIR / "results/step_22_4_rear_empty_bay_observation"
)
MIN_IMAGE_MARGIN_PX = 24.0
MAX_VIEW_OBLIQUITY_DEG = 20.0
MIN_PROJECTED_WIDTH_PX = 60.0
MIN_PROJECTED_HEIGHT_PX = 40.0
MIN_APERTURE_DEPTH_STEP_M = 0.050
MIN_CENTER_PATCH_VALID_FRACTION = 0.95
CENTER_PATCH_RADIUS_PX = 5


def rotation_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=float)
    w, x, y, z = np.array([w, x, y, z]) / np.linalg.norm([w, x, y, z])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--audit", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    result_dir = args.result_dir.resolve()
    audit_path = (
        args.audit.resolve()
        if args.audit is not None
        else result_dir / "step_21_eye_in_hand_rgbd_audit.json"
    )
    output_path = (
        args.output.resolve()
        if args.output is not None
        else result_dir / "step_22_4_empty_aperture_audit.json"
    )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    frame = audit["frames"]["empty_bay_observation"]
    targets = frame["targets"]
    center = targets["bay_mouth_center"]
    corner_names = [
        "bay_mouth_y_minus_z_minus",
        "bay_mouth_y_minus_z_plus",
        "bay_mouth_y_plus_z_minus",
        "bay_mouth_y_plus_z_plus",
    ]

    pixels = np.asarray(
        [targets[name]["pixel_uv"] for name in corner_names],
        dtype=float,
    )
    projected_width = float(np.ptp(pixels[:, 0]))
    projected_height = float(np.ptp(pixels[:, 1]))
    center_depth_step = float(center["sampled_depth_m"] - center["camera_depth_m"])

    camera_rotation = rotation_from_quaternion(
        np.asarray(frame["camera_world_quaternion_ros"], dtype=float)
    )
    camera_forward = camera_rotation[:, 2]
    view_obliquity = float(
        np.rad2deg(
            np.arccos(
                np.clip(
                    np.dot(camera_forward, np.array([1.0, 0.0, 0.0])),
                    -1.0,
                    1.0,
                )
            )
        )
    )

    depth_path = Path(frame["depth_path"])
    rgb_path = Path(frame["rgb_path"])
    depth_mm = np.asarray(Image.open(depth_path), dtype=np.uint16)
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
    center_u, center_v = np.rint(center["pixel_uv"]).astype(int)
    radius = CENTER_PATCH_RADIUS_PX
    depth_patch = depth_mm[
        center_v - radius : center_v + radius + 1,
        center_u - radius : center_u + radius + 1,
    ]
    rgb_patch = rgb[
        center_v - radius : center_v + radius + 1,
        center_u - radius : center_u + radius + 1,
    ]
    valid_patch = depth_patch > 0
    patch_valid_fraction = float(np.mean(valid_patch))
    valid_depths = depth_patch[valid_patch]
    patch_depth_median_m = (
        None if not len(valid_depths) else float(np.median(valid_depths) / 1000.0)
    )
    patch_luminance_median = float(np.median(np.mean(rgb_patch, axis=2)))

    checks = {
        "camera_audit_complete": bool(audit["complete"] and audit["passed"]),
        "center_inside_image_margin": bool(center["inside_image_margin"]),
        "all_mouth_targets_inside_image_margin": all(
            bool(targets[name]["inside_image_margin"])
            for name in ["bay_mouth_center", *corner_names]
        ),
        "near_axis_view": view_obliquity <= MAX_VIEW_OBLIQUITY_DEG,
        "projected_extent_sufficient": bool(
            projected_width >= MIN_PROJECTED_WIDTH_PX
            and projected_height >= MIN_PROJECTED_HEIGHT_PX
        ),
        "center_ray_passes_behind_entrance_plane": (
            center_depth_step >= MIN_APERTURE_DEPTH_STEP_M
        ),
        "center_depth_patch_valid": (
            patch_valid_fraction >= MIN_CENTER_PATCH_VALID_FRACTION
        ),
    }
    aperture_center_visibility_passed = all(checks.values())
    output = {
        "stage": 7,
        "step": "22.4",
        "source_audit": str(audit_path),
        "criterion": (
            "An empty opening is not a surface at its entrance plane. Visibility "
            "therefore requires a valid center ray that travels meaningfully behind "
            "the entrance plane, together with image coverage and a near-axis view."
        ),
        "measurements": {
            "camera_forward_world": np.round(camera_forward, 7).tolist(),
            "view_obliquity_deg": round(view_obliquity, 4),
            "projected_mouth_width_px": round(projected_width, 3),
            "projected_mouth_height_px": round(projected_height, 3),
            "center_pixel_uv": center["pixel_uv"],
            "center_geometric_entrance_depth_m": center["camera_depth_m"],
            "center_sampled_depth_m": center["sampled_depth_m"],
            "center_depth_step_behind_entrance_m": round(center_depth_step, 5),
            "center_11px_patch_valid_fraction": round(patch_valid_fraction, 6),
            "center_11px_patch_depth_median_m": (
                None
                if patch_depth_median_m is None
                else round(patch_depth_median_m, 5)
            ),
            "center_11px_patch_rgb_luminance_median": round(
                patch_luminance_median, 3
            ),
        },
        "thresholds": {
            "maximum_view_obliquity_deg": MAX_VIEW_OBLIQUITY_DEG,
            "minimum_projected_width_px": MIN_PROJECTED_WIDTH_PX,
            "minimum_projected_height_px": MIN_PROJECTED_HEIGHT_PX,
            "minimum_center_depth_step_m": MIN_APERTURE_DEPTH_STEP_M,
            "minimum_center_patch_valid_fraction": MIN_CENTER_PATCH_VALID_FRACTION,
        },
        "checks": checks,
        "aperture_center_visibility_passed": aperture_center_visibility_passed,
        "rim_pose_localization_proven": False,
        "boundary": (
            "This proves an unobstructed, measurable central empty-aperture view. "
            "It does not yet prove no-ground-truth rim segmentation or 6D bay-pose accuracy."
        ),
    }
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_4_EMPTY_APERTURE_AUDIT: "
        f"{'SUCCESS' if aperture_center_visibility_passed else 'FAILED'} "
        f"view_obliquity_deg={view_obliquity:.3f} "
        f"center_depth_step_mm={center_depth_step * 1000.0:.2f} "
        f"projected_extent_px={projected_width:.1f}x{projected_height:.1f}"
    )
    print(output_path)
    return 0 if aperture_center_visibility_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
