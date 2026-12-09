#!/usr/bin/env python3
"""Safety-gated shadow interface for contact-free visual Y/Z correction."""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_MAX_COMPONENT_M = 0.004
DEFAULT_MAX_NORM_M = 0.005
DEFAULT_MAX_UNCERTAINTY_M = 0.002
DEFAULT_IMAGE_MARGIN_PX = 24.0


def _json_vector(values: np.ndarray, decimals: int = 7) -> list[float | None]:
    """Return a strict-JSON vector, replacing non-finite values with null."""

    result: list[float | None] = []
    for value in np.asarray(values, dtype=float):
        result.append(
            round(float(value), decimals) if np.isfinite(value) else None
        )
    return result


def quaternion_ros_to_matrix(quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Convert a ROS-camera world quaternion in wxyz order to a matrix."""

    w, x, y, z = np.asarray(quaternion_wxyz, dtype=float)
    norm = float(np.linalg.norm([w, x, y, z]))
    if norm <= 0.0:
        raise ValueError("Camera quaternion has zero norm")
    w, x, y, z = np.asarray([w, x, y, z]) / norm
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def intersect_pixel_ray_with_world_x_plane(
    pixel_uv: np.ndarray,
    intrinsics_px: np.ndarray,
    camera_position_world_m: np.ndarray,
    camera_quaternion_ros_wxyz: np.ndarray,
    plane_world_x_m: float,
) -> tuple[np.ndarray, float]:
    """Back-project one pixel onto the known axial entrance plane."""

    intrinsics = np.asarray(intrinsics_px, dtype=float)
    u, v = np.asarray(pixel_uv, dtype=float)
    ray_camera = np.asarray(
        [
            (u - intrinsics[0, 2]) / intrinsics[0, 0],
            (v - intrinsics[1, 2]) / intrinsics[1, 1],
            1.0,
        ]
    )
    rotation = quaternion_ros_to_matrix(camera_quaternion_ros_wxyz)
    ray_world = rotation @ ray_camera
    camera_position = np.asarray(camera_position_world_m, dtype=float)
    if abs(float(ray_world[0])) < 1e-9:
        raise ValueError("Pixel ray is parallel to the bay entrance plane")
    distance_scale = (float(plane_world_x_m) - float(camera_position[0])) / float(
        ray_world[0]
    )
    if distance_scale <= 0.0:
        raise ValueError("Bay entrance plane lies behind the camera ray")
    return camera_position + distance_scale * ray_world, float(distance_scale)


def build_shadow_correction(
    *,
    estimated_bay_center_world_m: np.ndarray,
    controller_reference_world_m: np.ndarray,
    corrected_center_uv: np.ndarray,
    image_size_wh: tuple[int, int],
    uncertainty_m: float,
    observation_valid: bool,
    max_component_m: float = DEFAULT_MAX_COMPONENT_M,
    max_norm_m: float = DEFAULT_MAX_NORM_M,
    max_uncertainty_m: float = DEFAULT_MAX_UNCERTAINTY_M,
    image_margin_px: float = DEFAULT_IMAGE_MARGIN_PX,
) -> dict[str, Any]:
    """Build a correction recommendation without ever applying it to control."""

    estimated = np.asarray(estimated_bay_center_world_m, dtype=float)
    reference = np.asarray(controller_reference_world_m, dtype=float)
    pixel = np.asarray(corrected_center_uv, dtype=float)
    width, height = image_size_wh
    finite = bool(
        np.all(np.isfinite(estimated))
        and np.all(np.isfinite(reference))
        and np.all(np.isfinite(pixel))
        and np.isfinite(uncertainty_m)
    )
    inside_margin = bool(
        finite
        and image_margin_px <= pixel[0] < width - image_margin_px
        and image_margin_px <= pixel[1] < height - image_margin_px
    )
    suggested = np.zeros(3)
    if finite:
        suggested[1:] = estimated[1:] - reference[1:]
    lateral_norm = float(np.linalg.norm(suggested[1:]))
    component_bounded = bool(
        finite and np.all(np.abs(suggested[1:]) <= max_component_m)
    )
    norm_bounded = bool(finite and lateral_norm <= max_norm_m)
    uncertainty_bounded = bool(
        finite and 0.0 <= uncertainty_m <= max_uncertainty_m
    )
    gates = {
        "observation_valid": bool(observation_valid),
        "finite": finite,
        "inside_image_margin": inside_margin,
        "component_bounded": component_bounded,
        "norm_bounded": norm_bounded,
        "uncertainty_bounded": uncertainty_bounded,
    }
    accepted = all(gates.values())
    rejection_reasons = [name for name, passed in gates.items() if not passed]
    return {
        "mode": "shadow_only",
        "estimated_bay_center_world_m": _json_vector(estimated),
        "controller_reference_world_m": _json_vector(reference),
        "suggested_correction_world_m": _json_vector(suggested),
        "suggested_correction_yz_mm": _json_vector(
            suggested[1:] * 1000.0, decimals=4
        ),
        "suggested_correction_norm_mm": round(lateral_norm * 1000.0, 4),
        "uncertainty_mm": (
            round(float(uncertainty_m) * 1000.0, 4)
            if np.isfinite(uncertainty_m)
            else None
        ),
        "gates": gates,
        "accepted_for_future_contact_free_use": accepted,
        "rejection_reasons": rejection_reasons,
        "applied_to_control": False,
        "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        "safety_limits": {
            "max_component_mm": max_component_m * 1000.0,
            "max_norm_mm": max_norm_m * 1000.0,
            "max_uncertainty_mm": max_uncertainty_m * 1000.0,
            "image_margin_px": image_margin_px,
        },
    }
