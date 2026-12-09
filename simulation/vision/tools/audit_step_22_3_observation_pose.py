#!/usr/bin/env python3
"""Offline geometry audit for the Step 22.3 empty-bay observation pose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CURRENT_AUDIT = (
    PROJECT_DIR
    / "results/step_21_3_eye_in_hand_rgbd/step_21_eye_in_hand_rgbd_audit.json"
)
DEFAULT_OUTPUT = (
    PROJECT_DIR
    / "results/step_22_3_reversible_empty_bay_observation"
    / "step_22_3_observation_pose_audit.json"
)

# Compact evidence retained after the rejected Step 21 image directories were
# removed.  These values are the recovered flange pose and five ray-depth
# residuals previously derived from
# results/step_21_mount_fov_candidate_5/step_21_eye_in_hand_rgbd_audit.json.
# Keeping only the numerical evidence preserves the Step 22.3 cross-check
# without retaining the rejected RGB/depth image set.
LEGACY_EMPTY_BAY_BASELINE = {
    "source": "embedded baseline from removed Step 21 rejected candidate",
    "recovered_flange_world_position_m": [0.4297, -0.249775, 0.6422356],
    "recovered_flange_world_quaternion_wxyz": [
        0.0025356,
        -0.0004788,
        0.9999962,
        0.0009769,
    ],
    "bay_ray_depth_residual_m": {
        "bay_mouth_center": 0.06999,
        "bay_mouth_y_minus_z_minus": 0.04210,
        "bay_mouth_y_minus_z_plus": 0.08899,
        "bay_mouth_y_plus_z_minus": 0.04818,
        "bay_mouth_y_plus_z_plus": 0.10372,
    },
}

# These values mirror the frozen task geometry in pick_place_ik.py.  Keeping
# this audit independent of Isaac Sim lets it run while the GPU driver is down.
PLANNED_FLANGE_POSITION_M = np.array([0.4312113, -0.25, 0.64])
PLANNED_FLANGE_QUATERNION_WXYZ = np.array([0.0, 0.0, 1.0, 0.0])
IMAGE_MARGIN_PX = 24.0
SURFACE_DEPTH_TOLERANCE_M = 0.020


def rotation_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
    """Return a rotation matrix from a normalized scalar-first quaternion."""

    w, x, y, z = np.asarray(quaternion, dtype=float)
    norm = float(np.linalg.norm([w, x, y, z]))
    if norm <= 0.0:
        raise ValueError("Quaternion norm must be positive")
    w, x, y, z = np.array([w, x, y, z]) / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def quaternion_from_rotation(rotation: np.ndarray) -> np.ndarray:
    """Return a normalized scalar-first quaternion from a rotation matrix."""

    matrix = np.asarray(rotation, dtype=float)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        result = np.array(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            result = np.array(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif index == 1:
            scale = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            result = np.array(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            result = np.array(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    result /= np.linalg.norm(result)
    return result if result[0] >= 0.0 else -result


def compose_pose(
    parent_position: np.ndarray,
    parent_quaternion: np.ndarray,
    local_position: np.ndarray,
    local_quaternion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    parent_rotation = rotation_from_quaternion(parent_quaternion)
    world_rotation = parent_rotation @ rotation_from_quaternion(local_quaternion)
    return (
        np.asarray(parent_position) + parent_rotation @ np.asarray(local_position),
        quaternion_from_rotation(world_rotation),
    )


def recover_parent_pose(
    world_position: np.ndarray,
    world_quaternion: np.ndarray,
    local_position: np.ndarray,
    local_quaternion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    world_rotation = rotation_from_quaternion(world_quaternion)
    parent_rotation = world_rotation @ rotation_from_quaternion(local_quaternion).T
    parent_position = np.asarray(world_position) - parent_rotation @ np.asarray(local_position)
    return parent_position, quaternion_from_rotation(parent_rotation)


def orientation_error_deg(first: np.ndarray, second: np.ndarray) -> float:
    relative = rotation_from_quaternion(first).T @ rotation_from_quaternion(second)
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cosine)))


def project_ros_camera(
    world_point: np.ndarray,
    camera_position: np.ndarray,
    camera_quaternion: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, float]:
    camera_point = rotation_from_quaternion(camera_quaternion).T @ (
        np.asarray(world_point) - np.asarray(camera_position)
    )
    if camera_point[2] <= 0.0:
        return np.array([np.nan, np.nan]), float(camera_point[2])
    pixel = np.array(
        [
            intrinsics[0, 0] * camera_point[0] / camera_point[2] + intrinsics[0, 2],
            intrinsics[1, 2] - intrinsics[1, 1] * camera_point[1] / camera_point[2],
        ]
    )
    return pixel, float(camera_point[2])


def bay_targets(audit: dict[str, object]) -> dict[str, np.ndarray]:
    frame = audit["frames"]["bay_observation_alignment"]
    return {
        name: np.asarray(target["world_position_m"], dtype=float)
        for name, target in frame["targets"].items()
        if name.startswith("bay_mouth")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current-audit", type=Path, default=DEFAULT_CURRENT_AUDIT)
    parser.add_argument(
        "--legacy-audit",
        type=Path,
        default=None,
        help=(
            "Optional rejected Step 21 audit to recompute the historical "
            "cross-check; otherwise use the compact embedded baseline"
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    current = json.loads(args.current_audit.read_text(encoding="utf-8"))
    intrinsics = np.asarray(current["intrinsics_px"], dtype=float)
    resolution = np.asarray(current["resolution"], dtype=float)

    local_position = np.asarray(current["flange_to_camera_translation_m"], dtype=float)
    local_quaternion = np.asarray(current["flange_to_camera_quaternion_ros"], dtype=float)
    planned_camera_position, planned_camera_quaternion = compose_pose(
        PLANNED_FLANGE_POSITION_M,
        PLANNED_FLANGE_QUATERNION_WXYZ,
        local_position,
        local_quaternion,
    )

    projections: dict[str, object] = {}
    for name, point in bay_targets(current).items():
        pixel, depth = project_ros_camera(
            point,
            planned_camera_position,
            planned_camera_quaternion,
            intrinsics,
        )
        inside = bool(
            depth > 0.03
            and IMAGE_MARGIN_PX <= pixel[0] < resolution[0] - IMAGE_MARGIN_PX
            and IMAGE_MARGIN_PX <= pixel[1] < resolution[1] - IMAGE_MARGIN_PX
        )
        projections[name] = {
            "world_position_m": np.round(point, 7).tolist(),
            "pixel_uv": np.round(pixel, 3).tolist(),
            "geometric_camera_depth_m": round(depth, 5),
            "inside_24px_margin": inside,
        }

    if args.legacy_audit is not None:
        legacy = json.loads(args.legacy_audit.read_text(encoding="utf-8"))
        legacy_local_position = np.asarray(
            legacy["flange_to_camera_translation_m"], dtype=float
        )
        legacy_local_quaternion = np.asarray(
            legacy["flange_to_camera_quaternion_ros"], dtype=float
        )
        legacy_empty = legacy["frames"]["empty_bay_observation"]
        recovered_position, recovered_quaternion = recover_parent_pose(
            np.asarray(legacy_empty["camera_world_position_m"], dtype=float),
            np.asarray(legacy_empty["camera_world_quaternion_ros"], dtype=float),
            legacy_local_position,
            legacy_local_quaternion,
        )
        legacy_residuals = {}
        for name, target in legacy_empty["targets"].items():
            sampled = target.get("sampled_depth_m")
            geometric = target.get("camera_depth_m")
            residual = (
                None
                if sampled is None or geometric is None
                else abs(float(sampled) - float(geometric))
            )
            legacy_residuals[name] = (
                None if residual is None else round(residual, 5)
            )
        legacy_source = str(args.legacy_audit.resolve())
    else:
        recovered_position = np.asarray(
            LEGACY_EMPTY_BAY_BASELINE["recovered_flange_world_position_m"],
            dtype=float,
        )
        recovered_quaternion = np.asarray(
            LEGACY_EMPTY_BAY_BASELINE[
                "recovered_flange_world_quaternion_wxyz"
            ],
            dtype=float,
        )
        legacy_residuals = dict(
            LEGACY_EMPTY_BAY_BASELINE["bay_ray_depth_residual_m"]
        )
        legacy_source = str(LEGACY_EMPTY_BAY_BASELINE["source"])
    finite_residuals = [value for value in legacy_residuals.values() if value is not None]

    output = {
        "stage": 7,
        "step": "22.3",
        "purpose": "offline geometry check before GPU-dependent dynamic validation",
        "planned_observation": {
            "reuses_step_20_approach_old_pose": True,
            "flange_world_position_m": PLANNED_FLANGE_POSITION_M.tolist(),
            "flange_world_quaternion_wxyz": PLANNED_FLANGE_QUATERNION_WXYZ.tolist(),
            "camera_world_position_m": np.round(planned_camera_position, 7).tolist(),
            "camera_world_quaternion_wxyz": np.round(planned_camera_quaternion, 7).tolist(),
            "bay_mouth_projections": projections,
            "all_bay_targets_inside_24px_margin": all(
                item["inside_24px_margin"] for item in projections.values()
            ),
        },
        "legacy_empty_bay_pose_cross_check": {
            "source": legacy_source,
            "recovered_flange_world_position_m": np.round(recovered_position, 7).tolist(),
            "recovered_flange_world_quaternion_wxyz": np.round(
                recovered_quaternion, 7
            ).tolist(),
            "planned_position_delta_mm": round(
                float(np.linalg.norm(recovered_position - PLANNED_FLANGE_POSITION_M))
                * 1000.0,
                3,
            ),
            "planned_orientation_delta_deg": round(
                orientation_error_deg(
                    recovered_quaternion, PLANNED_FLANGE_QUATERNION_WXYZ
                ),
                4,
            ),
            "bay_ray_depth_residual_m": legacy_residuals,
            "minimum_depth_residual_mm": round(min(finite_residuals) * 1000.0, 2),
            "all_rays_surface_consistent_at_20mm": all(
                value <= SURFACE_DEPTH_TOLERANCE_M for value in finite_residuals
            ),
        },
        "interpretation": {
            "geometry_passed": all(
                item["inside_24px_margin"] for item in projections.values()
            ),
            "surface_visibility_proven": False,
            "reason": (
                "Projection coverage does not prove that the CAD bay-mouth plane is "
                "the first RGB-D surface. A clean empty-bay capture is still required."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_3_POSE_AUDIT: SUCCESS "
        f"all_projected={output['planned_observation']['all_bay_targets_inside_24px_margin']} "
        f"legacy_pose_delta_mm={output['legacy_empty_bay_pose_cross_check']['planned_position_delta_mm']:.3f} "
        "surface_visibility_proven=False"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
