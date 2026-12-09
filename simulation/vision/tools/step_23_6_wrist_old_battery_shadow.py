#!/usr/bin/env python3
"""Truth-isolated wrist RGB-D shadow localization for the installed battery.

The inference path reads only sanitized sensor-frame packets, clean RGB/depth
images and frozen nominal CAD dimensions.  It never reads the Isaac Sim audit
targets or applies a correction to robot control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    from step_22_6_visual_correction import quaternion_ros_to_matrix
except ModuleNotFoundError:
    from tools.step_22_6_visual_correction import quaternion_ros_to_matrix


NOMINAL_OLD_BATTERY_CENTER_WORLD_M = np.array([0.500, -0.250, 0.318])
NOMINAL_OLD_BATTERY_SIZE_M = np.array([0.1656, 0.0583, 0.0563])
CAD_MASK_EXPANSION_M = np.array([0.008, 0.006, 0.008])
MAX_CORRECTION_COMPONENT_M = 0.003
MAX_CORRECTION_NORM_M = 0.0035
MAX_FLOW_PX = 8.0
MIN_FLOW_PX = 0.30
MAX_FORWARD_BACKWARD_ERROR_PX = 0.50
FLOW_CLUSTER_RADIUS_PX = 0.65
MIN_CLUSTER_SUPPORT = 12
MIN_CLUSTER_FRACTION = 0.45
MAX_CLUSTER_MAD_PX = 0.85


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_vector(values: np.ndarray, decimals: int = 7) -> list[float | None]:
    return [
        round(float(value), decimals) if np.isfinite(value) else None
        for value in np.asarray(values, dtype=float)
    ]


def load_sensor_frame(path: Path) -> dict[str, Any]:
    """Load and validate one target-free RGB-D inference packet."""

    packet = json.loads(path.read_text(encoding="utf-8"))
    isolation = packet.get("truth_isolation", {})
    if packet.get("schema") != "eye_in_hand_rgbd_sensor_frame_v1":
        raise ValueError(f"Unsupported sensor-frame schema: {path}")
    if isolation.get("contains_projected_targets") is not False:
        raise ValueError(f"Sensor frame does not certify target isolation: {path}")
    if isolation.get("contains_runtime_object_pose") is not False:
        raise ValueError(f"Sensor frame contains a runtime object pose: {path}")
    forbidden = {"targets", "target_points", "runtime_object_pose"}
    if forbidden.intersection(packet):
        raise ValueError(f"Forbidden truth fields found in sensor frame: {path}")
    rgb_path = Path(packet["rgb_path"])
    depth_path = Path(packet["depth_path"])
    if not rgb_path.is_file() or not depth_path.is_file():
        raise FileNotFoundError(f"Sensor image missing for packet: {path}")
    if _sha256(rgb_path) != packet["rgb_sha256"]:
        raise ValueError(f"RGB hash mismatch: {rgb_path}")
    if _sha256(depth_path) != packet["depth_sha256"]:
        raise ValueError(f"Depth hash mismatch: {depth_path}")
    packet["_packet_path"] = str(path.resolve())
    packet["_rgb_path"] = rgb_path
    packet["_depth_path"] = depth_path
    return packet


def _camera_pose(packet: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    intrinsics = np.asarray(packet["intrinsics_px"], dtype=float)
    position = np.asarray(packet["camera_world_position_m"], dtype=float)
    rotation_camera_to_world = quaternion_ros_to_matrix(
        np.asarray(packet["camera_world_quaternion_ros_wxyz"], dtype=float)
    )
    return intrinsics, position, rotation_camera_to_world


def _load_images(packet: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    rgb_bgr = cv2.imread(str(packet["_rgb_path"]), cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise ValueError(f"Could not read RGB image: {packet['_rgb_path']}")
    depth_m = (
        np.asarray(Image.open(packet["_depth_path"]), dtype=np.float32) / 1000.0
    )
    width, height = [int(value) for value in packet["image_size_wh"]]
    if rgb_bgr.shape[:2] != (height, width) or depth_m.shape != (height, width):
        raise ValueError("Sensor-frame image size does not match packet calibration")
    return rgb_bgr, depth_m


def build_nominal_cad_supported_mask(
    depth_m: np.ndarray,
    intrinsics_px: np.ndarray,
    camera_position_world_m: np.ndarray,
    rotation_camera_to_world: np.ndarray,
) -> np.ndarray:
    """Select nominal RGB-D surface samples lying inside an expanded CAD box."""

    height, width = depth_m.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    z = depth_m
    camera_points = np.stack(
        (
            (xx - intrinsics_px[0, 2]) * z / intrinsics_px[0, 0],
            (yy - intrinsics_px[1, 2]) * z / intrinsics_px[1, 1],
            z,
        ),
        axis=-1,
    )
    world_points = (
        camera_points @ rotation_camera_to_world.T
        + camera_position_world_m
    )
    half_size = 0.5 * NOMINAL_OLD_BATTERY_SIZE_M + CAD_MASK_EXPANSION_M
    finite_depth = np.isfinite(z) & (z > 0.05) & (z < 1.0)
    inside_box = np.all(
        np.abs(world_points - NOMINAL_OLD_BATTERY_CENTER_WORLD_M) <= half_size,
        axis=-1,
    )
    return finite_depth & inside_box


def _connected_flow_clusters(flow_vectors: np.ndarray) -> list[np.ndarray]:
    """Group mutually connected flow vectors without an external ML dependency."""

    count = len(flow_vectors)
    visited = np.zeros(count, dtype=bool)
    clusters: list[np.ndarray] = []
    for seed in range(count):
        if visited[seed]:
            continue
        visited[seed] = True
        pending = [seed]
        members: list[int] = []
        while pending:
            current = pending.pop()
            members.append(current)
            distances = np.linalg.norm(
                flow_vectors - flow_vectors[current], axis=1
            )
            neighbours = np.flatnonzero(
                (~visited) & (distances <= FLOW_CLUSTER_RADIUS_PX)
            )
            visited[neighbours] = True
            pending.extend(neighbours.tolist())
        clusters.append(np.asarray(members, dtype=int))
    clusters.sort(key=len, reverse=True)
    return clusters


def _project_world_point(
    point_world_m: np.ndarray,
    intrinsics_px: np.ndarray,
    camera_position_world_m: np.ndarray,
    rotation_camera_to_world: np.ndarray,
) -> np.ndarray:
    camera_point = rotation_camera_to_world.T @ (
        np.asarray(point_world_m, dtype=float) - camera_position_world_m
    )
    if camera_point[2] <= 0.0:
        raise ValueError("Nominal battery center lies behind the wrist camera")
    return np.array(
        [
            intrinsics_px[0, 0] * camera_point[0] / camera_point[2]
            + intrinsics_px[0, 2],
            intrinsics_px[1, 1] * camera_point[1] / camera_point[2]
            + intrinsics_px[1, 2],
        ]
    )


def _projection_xy_jacobian(
    intrinsics_px: np.ndarray,
    camera_position_world_m: np.ndarray,
    rotation_camera_to_world: np.ndarray,
) -> np.ndarray:
    delta_m = 0.0001
    columns = []
    for axis in (0, 1):
        offset = np.zeros(3)
        offset[axis] = delta_m
        plus = _project_world_point(
            NOMINAL_OLD_BATTERY_CENTER_WORLD_M + offset,
            intrinsics_px,
            camera_position_world_m,
            rotation_camera_to_world,
        )
        minus = _project_world_point(
            NOMINAL_OLD_BATTERY_CENTER_WORLD_M - offset,
            intrinsics_px,
            camera_position_world_m,
            rotation_camera_to_world,
        )
        columns.append((plus - minus) / (2.0 * delta_m))
    return np.column_stack(columns)


def localize_old_battery_shadow(
    nominal_packet: dict[str, Any],
    query_packet: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Estimate world X/Y displacement while keeping every output shadow-only."""

    nominal_rgb, nominal_depth = _load_images(nominal_packet)
    query_rgb, _ = _load_images(query_packet)
    intrinsics, camera_position, rotation = _camera_pose(nominal_packet)
    query_intrinsics, query_position, query_rotation = _camera_pose(query_packet)
    calibration_delta = max(
        float(np.max(np.abs(query_intrinsics - intrinsics))),
        float(np.max(np.abs(query_position - camera_position))),
        float(np.max(np.abs(query_rotation - rotation))),
    )
    mask = build_nominal_cad_supported_mask(
        nominal_depth, intrinsics, camera_position, rotation
    )
    nominal_gray = cv2.cvtColor(nominal_rgb, cv2.COLOR_BGR2GRAY)
    query_gray = cv2.cvtColor(query_rgb, cv2.COLOR_BGR2GRAY)
    features = cv2.goodFeaturesToTrack(
        nominal_gray,
        maxCorners=1000,
        qualityLevel=0.0001,
        minDistance=2,
        mask=(mask.astype(np.uint8) * 255),
        blockSize=3,
    )
    if features is None:
        features = np.empty((0, 1, 2), dtype=np.float32)
    lk_options = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            40,
            0.005,
        ),
    }
    if len(features):
        tracked, forward_status, _ = cv2.calcOpticalFlowPyrLK(
            nominal_gray, query_gray, features, None, **lk_options
        )
        returned, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            query_gray, nominal_gray, tracked, None, **lk_options
        )
        source = features.reshape(-1, 2)
        destination = tracked.reshape(-1, 2)
        returned = returned.reshape(-1, 2)
        flows = destination - source
        flow_norm = np.linalg.norm(flows, axis=1)
        forward_backward_error = np.linalg.norm(returned - source, axis=1)
        valid = (
            (forward_status.reshape(-1) > 0)
            & (backward_status.reshape(-1) > 0)
            & np.all(np.isfinite(flows), axis=1)
            & (forward_backward_error <= MAX_FORWARD_BACKWARD_ERROR_PX)
            & (flow_norm >= MIN_FLOW_PX)
            & (flow_norm <= MAX_FLOW_PX)
        )
        valid_source = source[valid]
        valid_flows = flows[valid]
    else:
        valid_source = np.empty((0, 2), dtype=float)
        valid_flows = np.empty((0, 2), dtype=float)

    clusters = _connected_flow_clusters(valid_flows)
    selected = clusters[0] if clusters else np.empty(0, dtype=int)
    selected_flows = valid_flows[selected]
    pixel_displacement = (
        np.median(selected_flows, axis=0)
        if len(selected_flows)
        else np.full(2, np.nan)
    )
    residuals = (
        np.linalg.norm(selected_flows - pixel_displacement, axis=1)
        if len(selected_flows)
        else np.empty(0)
    )
    cluster_mad_px = (
        float(np.median(residuals)) if len(residuals) else float("inf")
    )
    cluster_fraction = (
        float(len(selected) / len(valid_flows)) if len(valid_flows) else 0.0
    )
    jacobian = _projection_xy_jacobian(
        intrinsics, camera_position, rotation
    )
    correction_xy_m = (
        np.linalg.solve(jacobian, pixel_displacement)
        if np.all(np.isfinite(pixel_displacement))
        else np.full(2, np.nan)
    )
    correction_norm_m = float(np.linalg.norm(correction_xy_m))
    gates = {
        "truth_isolated_sensor_packets": True,
        "matching_camera_calibration": calibration_delta <= 1e-5,
        "cad_supported_mask_nonempty": int(np.count_nonzero(mask)) >= 500,
        "feature_count": len(features) >= MIN_CLUSTER_SUPPORT,
        "valid_flow_count": len(valid_flows) >= MIN_CLUSTER_SUPPORT,
        "cluster_support": len(selected) >= MIN_CLUSTER_SUPPORT,
        "cluster_fraction": cluster_fraction >= MIN_CLUSTER_FRACTION,
        "cluster_dispersion": cluster_mad_px <= MAX_CLUSTER_MAD_PX,
        "finite_correction": bool(np.all(np.isfinite(correction_xy_m))),
        "component_bounded": bool(
            np.all(np.abs(correction_xy_m) <= MAX_CORRECTION_COMPONENT_M)
        ),
        "norm_bounded": bool(correction_norm_m <= MAX_CORRECTION_NORM_M),
    }
    accepted = all(gates.values())
    result = {
        "step": "23.6",
        "mode": "shadow_only",
        "algorithm": (
            "nominal_CAD_supported_RGBD_mask_plus_bidirectional_LK_flow"
        ),
        "truth_isolation": {
            "inference_opened_audit_file": False,
            "runtime_object_pose_used": False,
            "projected_target_used": False,
            "nominal_sensor_packet": nominal_packet["_packet_path"],
            "query_sensor_packet": query_packet["_packet_path"],
        },
        "nominal_battery_center_world_m": _strict_vector(
            NOMINAL_OLD_BATTERY_CENTER_WORLD_M
        ),
        "cad_mask_pixel_count": int(np.count_nonzero(mask)),
        "feature_count": int(len(features)),
        "valid_flow_count": int(len(valid_flows)),
        "selected_cluster_support": int(len(selected)),
        "selected_cluster_fraction": round(cluster_fraction, 6),
        "selected_cluster_mad_px": (
            round(cluster_mad_px, 5) if np.isfinite(cluster_mad_px) else None
        ),
        "pixel_displacement_uv": _strict_vector(pixel_displacement, 5),
        "projection_xy_jacobian_px_per_m": np.round(jacobian, 5).tolist(),
        "suggested_correction_world_xy_mm": _strict_vector(
            correction_xy_m * 1000.0, 4
        ),
        "suggested_correction_norm_mm": (
            round(correction_norm_m * 1000.0, 4)
            if np.isfinite(correction_norm_m)
            else None
        ),
        "estimated_old_battery_center_world_m": _strict_vector(
            NOMINAL_OLD_BATTERY_CENTER_WORLD_M
            + np.r_[correction_xy_m, 0.0]
        ),
        "gates": gates,
        "accepted_for_future_contact_free_use": accepted,
        "rejection_reasons": [name for name, passed in gates.items() if not passed],
        "applied_to_control": False,
        "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        "safety_limits": {
            "maximum_component_mm": MAX_CORRECTION_COMPONENT_M * 1000.0,
            "maximum_norm_mm": MAX_CORRECTION_NORM_M * 1000.0,
            "minimum_cluster_support": MIN_CLUSTER_SUPPORT,
            "minimum_cluster_fraction": MIN_CLUSTER_FRACTION,
            "maximum_cluster_mad_px": MAX_CLUSTER_MAD_PX,
        },
    }
    return result, valid_source, selected


def render_overlay(
    query_packet: dict[str, Any],
    valid_source: np.ndarray,
    selected: np.ndarray,
    pixel_displacement_uv: np.ndarray,
) -> Image.Image:
    rgb_bgr, _ = _load_images(query_packet)
    overlay = rgb_bgr.copy()
    selected_set = set(selected.tolist())
    for index, source in enumerate(valid_source):
        start = tuple(np.round(source).astype(int))
        color = (40, 220, 40) if index in selected_set else (30, 160, 255)
        cv2.circle(overlay, start, 2, color, -1, lineType=cv2.LINE_AA)
        if np.all(np.isfinite(pixel_displacement_uv)):
            end = tuple(np.round(source + pixel_displacement_uv).astype(int))
            cv2.line(overlay, start, end, color, 1, lineType=cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nominal_sensor_frame", type=Path)
    parser.add_argument("query_sensor_frame", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    nominal = load_sensor_frame(args.nominal_sensor_frame)
    query = load_sensor_frame(args.query_sensor_frame)
    result, valid_source, selected = localize_old_battery_shadow(
        nominal, query
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "step_23_6_wrist_old_battery_shadow.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    overlay = render_overlay(
        query,
        valid_source,
        selected,
        np.asarray(result["pixel_displacement_uv"], dtype=float),
    )
    overlay.save(args.output_dir / "step_23_6_wrist_old_battery_shadow_overlay.png")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Result: {result_path.resolve()}")
    return 0 if result["accepted_for_future_contact_free_use"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
