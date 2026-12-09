#!/usr/bin/env python3
"""Truth-isolated geometric wrist RGB-D shadow localization for Step 23.7.

The existing ``approach_old`` trajectory supplies three late approach frames
plus the stable pre-grasp frame.  Occluded early frames are not fused.  The
stable frame observes the exposed removal-side battery end and estimates world
X; all four eligible frames estimate world Y and must agree.  No waypoint,
hold, runtime object truth or control correction is introduced.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    from step_23_6_wrist_old_battery_shadow import (
        NOMINAL_OLD_BATTERY_CENTER_WORLD_M,
        NOMINAL_OLD_BATTERY_SIZE_M,
        _camera_pose,
        _load_images,
        _strict_vector,
        load_sensor_frame,
    )
except ModuleNotFoundError:
    from tools.step_23_6_wrist_old_battery_shadow import (
        NOMINAL_OLD_BATTERY_CENTER_WORLD_M,
        NOMINAL_OLD_BATTERY_SIZE_M,
        _camera_pose,
        _load_images,
        _strict_vector,
        load_sensor_frame,
    )


LATERAL_VIEW_LABELS = (
    "old_battery_approach_stream_0200",
    "old_battery_approach_stream_0220",
    "old_battery_approach_stream_0240",
    "old_battery_pregrasp_observation",
)
AXIAL_VIEW_LABEL = "old_battery_pregrasp_observation"
AXIAL_QUANTILES = np.array([0.01, 0.05, 0.10, 0.25])
LATERAL_QUANTILES = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
HEIGHT_QUANTILES = np.array([0.10, 0.50, 0.90])
CAD_MASK_EXPANSION_M = np.array([0.010, 0.010, 0.010])
MIN_GRAY_LEVEL = 150.0
MAX_GRAY_LEVEL = 242.0
MAX_RGB_CHROMA = 22.0
# The adopted battery stage renders only the official factory mesh.  The old
# values (1500/5000) were calibrated while a coincident collision cuboid was
# accidentally visible and therefore counted a large synthetic gray surface.
# With the proxy correctly hidden, the nearer lateral views carry 300--760
# factory-surface points and the terminal axial view about 760.  RTX/TAA can
# move a thin shell edge enough to reject one otherwise useful approach view,
# so the control gate requires the stable terminal frame plus at least one
# independent accepted approach frame.  It still cannot authorize from one
# frame, and every accepted view retains the point, quantile and consistency
# gates below.
MIN_LATERAL_POINT_COUNT = 300
MIN_AXIAL_POINT_COUNT = 650
MAX_POINT_COUNT_RATIO_ERROR = 0.20
MAX_AXIAL_ROBUST_QUANTILE_SPREAD_M = 0.00100
# The smaller official rear shell produces sub-millimetre within-view edge
# quantile spread across repeated RTX captures.  The adopted short-history TAA
# review configuration measured 0.9403 mm on the 749-point stable GUI
# pre-grasp view versus 1.1526 mm on the sparse far view.  A 1.05 mm bound
# retains that independently supported terminal view while still rejecting the
# far-view edge instability; the stable-view, multiview-count and cross-view
# consistency gates below remain mandatory.
MAX_LATERAL_ROBUST_QUANTILE_SPREAD_M = 0.00105
MAX_HEIGHT_DRIFT_M = 0.00050
MAX_CAMERA_CALIBRATION_COMPONENT_DELTA = 5e-5
MIN_ACCEPTED_LATERAL_VIEWS = 2
MAX_CROSS_VIEW_LATERAL_MAD_M = 0.00025
MAX_CORRECTION_COMPONENT_M = 0.003
MAX_CORRECTION_NORM_M = 0.0035
STEP_24_3_MAX_BAY_DATUM_COMPONENT_M = 0.0015
STEP_24_3_MAX_BAY_DATUM_NORM_M = 0.0020
STEP_24_3_MAX_CROSS_VIEW_HEIGHT_MAD_M = 0.00020
# Frozen from the first Step 24.3 four-quadrant exploratory matrix.  The
# CAD-supported visible shell slightly compresses lateral displacement in
# both signs.  This scalar is an offline calibration; runtime still reads only
# target-free sensor packets and never reads the injected bay translation.
STEP_24_3_BAY_DATUM_Y_SCALE = 1.08
# Height remains a distribution-shift diagnostic for the stable pre-grasp
# frame, but has no Z control authority.  The 0.8 mm bound contains the
# observed 0.6752 mm render/settling drift of the frozen low-mass/high-friction
# in-domain case while rejecting both -Y outer-envelope cases above 0.94 mm.
STEP_27_3_MAX_BAY_DATUM_HEIGHT_DIAGNOSTIC_M = 0.00080
# The supported +Y/+Z corner produces a 1.2494 mm stable-frame lateral spread,
# while the corresponding +0.60/+0.20 mm outer-envelope frame reaches
# 1.4561 mm.  This bay-datum-only bound does not alter the legacy 1.05 mm
# multiview estimator and is paired with an absolute 0.50 mm raw-Y authority
# limit so the +0.60/-0.20 outer case cannot be mistaken for an in-domain pose.
STEP_27_3_MAX_STABLE_PREGRASP_LATERAL_SPREAD_M = 0.00130
STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M = 0.00050


def _sensor_path(directory: Path, label: str) -> Path:
    return directory / f"{label}_sensor_frame.json"


def _surface_points(
    packet: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return gray CAD-supported world points and their image mask."""

    rgb_bgr, depth_m = _load_images(packet)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    intrinsics, camera_position, rotation = _camera_pose(packet)
    height, width = depth_m.shape
    yy, xx = np.indices((height, width), dtype=np.float32)
    camera_points = np.stack(
        (
            (xx - intrinsics[0, 2]) * depth_m / intrinsics[0, 0],
            (yy - intrinsics[1, 2]) * depth_m / intrinsics[1, 1],
            depth_m,
        ),
        axis=-1,
    )
    world_points = camera_points @ rotation.T + camera_position
    half_size = 0.5 * NOMINAL_OLD_BATTERY_SIZE_M + CAD_MASK_EXPANSION_M
    inside_cad = np.all(
        np.abs(world_points - NOMINAL_OLD_BATTERY_CENTER_WORLD_M) <= half_size,
        axis=-1,
    )
    rgb_float = rgb.astype(np.float32)
    gray_level = np.mean(rgb_float, axis=-1)
    chroma = np.max(rgb_float, axis=-1) - np.min(rgb_float, axis=-1)
    valid_depth = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 1.0)
    gray_shell = (
        (gray_level >= MIN_GRAY_LEVEL)
        & (gray_level <= MAX_GRAY_LEVEL)
        & (chroma <= MAX_RGB_CHROMA)
    )
    mask = valid_depth & inside_cad & gray_shell
    return world_points[mask], mask, rgb


def _view_measurement(
    nominal_packet: dict[str, Any],
    query_packet: dict[str, Any],
    label: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    nominal_points, nominal_mask, _ = _surface_points(nominal_packet)
    query_points, query_mask, query_rgb = _surface_points(query_packet)
    nominal_intrinsics, nominal_position, nominal_rotation = _camera_pose(
        nominal_packet
    )
    query_intrinsics, query_position, query_rotation = _camera_pose(query_packet)
    calibration_delta = max(
        float(np.max(np.abs(query_intrinsics - nominal_intrinsics))),
        float(np.max(np.abs(query_position - nominal_position))),
        float(np.max(np.abs(query_rotation - nominal_rotation))),
    )
    point_count_ratio = (
        float(len(query_points) / len(nominal_points))
        if len(nominal_points)
        else float("inf")
    )
    enough_for_quantiles = bool(len(nominal_points) and len(query_points))
    if enough_for_quantiles:
        axial_deltas = (
            np.quantile(query_points[:, 0], AXIAL_QUANTILES)
            - np.quantile(nominal_points[:, 0], AXIAL_QUANTILES)
        )
        lateral_deltas = (
            np.quantile(query_points[:, 1], LATERAL_QUANTILES)
            - np.quantile(nominal_points[:, 1], LATERAL_QUANTILES)
        )
        height_deltas = (
            np.quantile(query_points[:, 2], HEIGHT_QUANTILES)
            - np.quantile(nominal_points[:, 2], HEIGHT_QUANTILES)
        )
    else:
        axial_deltas = np.full(len(AXIAL_QUANTILES), np.nan)
        lateral_deltas = np.full(len(LATERAL_QUANTILES), np.nan)
        height_deltas = np.full(len(HEIGHT_QUANTILES), np.nan)
    axial_estimate = float(np.median(axial_deltas))
    lateral_estimate = float(np.median(lateral_deltas))
    height_drift = float(np.median(height_deltas))
    axial_spread = float(np.ptp(axial_deltas))
    lateral_spread = float(np.ptp(lateral_deltas))
    # RTX/TAA occasionally changes one thin silhouette edge while the shell's
    # other quantiles remain coincident.  Full peak-to-peak spread turns that
    # single raster edge into a false control rejection.  Twice the median
    # absolute deviation preserves a physical spread scale, rejects views with
    # broadly inconsistent geometry, and is insensitive to one edge outlier.
    axial_robust_spread = float(
        2.0 * np.median(np.abs(axial_deltas - np.median(axial_deltas)))
    )
    lateral_robust_spread = float(
        2.0
        * np.median(
            np.abs(lateral_deltas - np.median(lateral_deltas))
        )
    )
    common_gates = {
        "truth_isolated_sensor_packets": True,
        "matching_frame_label": bool(
            nominal_packet.get("label") == label
            and query_packet.get("label") == label
        ),
        "matching_camera_calibration": (
            calibration_delta
            <= MAX_CAMERA_CALIBRATION_COMPONENT_DELTA
        ),
        "finite_quantiles": bool(
            np.all(np.isfinite(axial_deltas))
            and np.all(np.isfinite(lateral_deltas))
            and np.all(np.isfinite(height_deltas))
        ),
        "point_count_ratio": bool(
            np.isfinite(point_count_ratio)
            and abs(point_count_ratio - 1.0) <= MAX_POINT_COUNT_RATIO_ERROR
        ),
        "height_consistency": bool(abs(height_drift) <= MAX_HEIGHT_DRIFT_M),
    }
    lateral_gates = {
        **common_gates,
        "lateral_point_support": (
            len(nominal_points) >= MIN_LATERAL_POINT_COUNT
            and len(query_points) >= MIN_LATERAL_POINT_COUNT
        ),
        "lateral_quantile_consistency": (
            lateral_robust_spread
            <= MAX_LATERAL_ROBUST_QUANTILE_SPREAD_M
        ),
    }
    axial_gates = {
        **common_gates,
        "axial_point_support": (
            len(nominal_points) >= MIN_AXIAL_POINT_COUNT
            and len(query_points) >= MIN_AXIAL_POINT_COUNT
        ),
        "axial_quantile_consistency": (
            axial_robust_spread <= MAX_AXIAL_ROBUST_QUANTILE_SPREAD_M
        ),
    }
    measurement = {
        "label": label,
        "nominal_sensor_packet": nominal_packet["_packet_path"],
        "query_sensor_packet": query_packet["_packet_path"],
        "nominal_surface_point_count": int(len(nominal_points)),
        "query_surface_point_count": int(len(query_points)),
        "point_count_ratio": (
            round(point_count_ratio, 6)
            if np.isfinite(point_count_ratio)
            else None
        ),
        "camera_calibration_component_delta": round(
            calibration_delta, 8
        ),
        "camera_calibration_component_delta_limit": (
            MAX_CAMERA_CALIBRATION_COMPONENT_DELTA
        ),
        "axial_quantile_deltas_mm": _strict_vector(
            axial_deltas * 1000.0, 4
        ),
        "lateral_quantile_deltas_mm": _strict_vector(
            lateral_deltas * 1000.0, 4
        ),
        "height_quantile_deltas_mm": _strict_vector(
            height_deltas * 1000.0, 4
        ),
        "axial_estimate_mm": (
            round(axial_estimate * 1000.0, 4)
            if np.isfinite(axial_estimate)
            else None
        ),
        "lateral_estimate_mm": (
            round(lateral_estimate * 1000.0, 4)
            if np.isfinite(lateral_estimate)
            else None
        ),
        "height_drift_mm": (
            round(height_drift * 1000.0, 4)
            if np.isfinite(height_drift)
            else None
        ),
        "axial_quantile_spread_mm": (
            round(axial_spread * 1000.0, 4)
            if np.isfinite(axial_spread)
            else None
        ),
        "axial_robust_quantile_spread_mm": (
            round(axial_robust_spread * 1000.0, 4)
            if np.isfinite(axial_robust_spread)
            else None
        ),
        "lateral_quantile_spread_mm": (
            round(lateral_spread * 1000.0, 4)
            if np.isfinite(lateral_spread)
            else None
        ),
        "lateral_robust_quantile_spread_mm": (
            round(lateral_robust_spread * 1000.0, 4)
            if np.isfinite(lateral_robust_spread)
            else None
        ),
        "lateral_gates": lateral_gates,
        "accepted_for_lateral_fusion": all(lateral_gates.values()),
        "axial_gates": axial_gates,
        "accepted_for_axial_estimate": all(axial_gates.values()),
    }
    return measurement, query_mask, query_rgb


def _render_mask_overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    overlay = rgb.copy()
    tint = np.array([25, 230, 220], dtype=np.float32)
    overlay[mask] = np.clip(
        0.55 * overlay[mask].astype(np.float32) + 0.45 * tint,
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(overlay, mode="RGB")


def localize_multiview_shadow(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    measurements: list[dict[str, Any]] = []
    overlays: dict[str, Image.Image] = {}
    nominal_rgb_hashes: list[str] = []
    query_rgb_hashes: list[str] = []
    nominal_timestamps: list[float] = []
    query_timestamps: list[float] = []
    for label in LATERAL_VIEW_LABELS:
        nominal_packet = load_sensor_frame(_sensor_path(nominal_directory, label))
        query_packet = load_sensor_frame(_sensor_path(query_directory, label))
        nominal_rgb_hashes.append(str(nominal_packet["rgb_sha256"]))
        query_rgb_hashes.append(str(query_packet["rgb_sha256"]))
        nominal_timestamps.append(float(nominal_packet["captured_unix_s"]))
        query_timestamps.append(float(query_packet["captured_unix_s"]))
        measurement, query_mask, query_rgb = _view_measurement(
            nominal_packet, query_packet, label
        )
        measurements.append(measurement)
        overlays[label] = _render_mask_overlay(query_rgb, query_mask)

    accepted_lateral = [
        measurement
        for measurement in measurements
        if measurement["accepted_for_lateral_fusion"]
    ]
    stable_pregrasp_measurement = next(
        measurement
        for measurement in measurements
        if measurement["label"] == AXIAL_VIEW_LABEL
    )
    stable_pregrasp_y_gates = {
        name: passed
        for name, passed in stable_pregrasp_measurement[
            "lateral_gates"
        ].items()
        if name not in {"height_consistency", "lateral_quantile_consistency"}
    }
    stable_pregrasp_y_gates[
        "height_diagnostic_within_supported_envelope"
    ] = bool(
        abs(float(stable_pregrasp_measurement["height_drift_mm"]))
        <= STEP_27_3_MAX_BAY_DATUM_HEIGHT_DIAGNOSTIC_M * 1000.0
    )
    stable_pregrasp_y_gates[
        "stable_lateral_spread_within_supported_envelope"
    ] = bool(
        float(
            stable_pregrasp_measurement[
                "lateral_robust_quantile_spread_mm"
            ]
        )
        <= STEP_27_3_MAX_STABLE_PREGRASP_LATERAL_SPREAD_M * 1000.0
    )
    stable_pregrasp_y_gates[
        "raw_y_within_supported_envelope"
    ] = bool(
        abs(float(stable_pregrasp_measurement["lateral_estimate_mm"]))
        <= STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M * 1000.0
    )
    stable_pregrasp_y_eligible = all(stable_pregrasp_y_gates.values())
    approach_visibility_views = []
    for measurement in measurements:
        if measurement["label"] == AXIAL_VIEW_LABEL:
            continue
        visibility_gates = {
            name: passed
            for name, passed in measurement["lateral_gates"].items()
            if name != "height_consistency"
        }
        visibility_gates[
            "height_diagnostic_within_supported_envelope"
        ] = bool(
            abs(float(measurement["height_drift_mm"]))
            <= STEP_27_3_MAX_BAY_DATUM_HEIGHT_DIAGNOSTIC_M * 1000.0
        )
        measurement["step_27_3_approach_visibility_gates"] = (
            visibility_gates
        )
        measurement["accepted_for_step_27_3_approach_visibility"] = all(
            visibility_gates.values()
        )
        if measurement[
            "accepted_for_step_27_3_approach_visibility"
        ]:
            approach_visibility_views.append(measurement)
    # Approach views supply visibility evidence only.  Height never commands
    # Z, so their separately bounded height drift cannot veto a valid Y datum.
    bay_datum_views = [
        *approach_visibility_views,
    ]
    if stable_pregrasp_y_eligible:
        bay_datum_views.append(stable_pregrasp_measurement)
    lateral_estimates_m = np.asarray(
        [
            float(measurement["lateral_estimate_mm"]) / 1000.0
            for measurement in accepted_lateral
        ],
        dtype=float,
    )
    lateral_correction_m = (
        float(np.median(lateral_estimates_m))
        if len(lateral_estimates_m)
        else float("nan")
    )
    lateral_cross_view_mad_m = (
        float(
            np.median(
                np.abs(lateral_estimates_m - lateral_correction_m)
            )
        )
        if len(lateral_estimates_m)
        else float("inf")
    )
    axial_measurement = next(
        measurement
        for measurement in measurements
        if measurement["label"] == AXIAL_VIEW_LABEL
    )
    axial_correction_m = (
        float(axial_measurement["axial_estimate_mm"]) / 1000.0
        if axial_measurement["axial_estimate_mm"] is not None
        else float("nan")
    )
    correction_xy_m = np.array([axial_correction_m, lateral_correction_m])
    correction_norm_m = float(np.linalg.norm(correction_xy_m))
    fusion_gates = {
        "unique_nominal_rgb_frames": (
            len(set(nominal_rgb_hashes)) == len(nominal_rgb_hashes)
        ),
        "unique_query_rgb_frames": (
            len(set(query_rgb_hashes)) == len(query_rgb_hashes)
        ),
        "monotonic_nominal_timestamps": bool(
            np.all(np.diff(nominal_timestamps) > 0.0)
        ),
        "monotonic_query_timestamps": bool(
            np.all(np.diff(query_timestamps) > 0.0)
        ),
        "stable_pregrasp_axial_view": bool(
            axial_measurement["accepted_for_axial_estimate"]
        ),
        "stable_pregrasp_lateral_view": bool(
            axial_measurement["accepted_for_lateral_fusion"]
        ),
        "independent_approach_lateral_view": bool(
            any(
                measurement["accepted_for_lateral_fusion"]
                and measurement["label"] != AXIAL_VIEW_LABEL
                for measurement in measurements
            )
        ),
        "minimum_lateral_view_count": (
            len(accepted_lateral) >= MIN_ACCEPTED_LATERAL_VIEWS
        ),
        "cross_view_lateral_consistency": (
            lateral_cross_view_mad_m <= MAX_CROSS_VIEW_LATERAL_MAD_M
        ),
        "finite_correction": bool(np.all(np.isfinite(correction_xy_m))),
        "component_bounded": bool(
            np.all(np.abs(correction_xy_m) <= MAX_CORRECTION_COMPONENT_M)
        ),
        "norm_bounded": bool(correction_norm_m <= MAX_CORRECTION_NORM_M),
    }
    accepted = all(fusion_gates.values())
    bay_y_estimates_m = np.asarray(
        [
            float(measurement["lateral_estimate_mm"]) / 1000.0
            for measurement in bay_datum_views
        ],
        dtype=float,
    )
    bay_z_estimates_m = np.asarray(
        [
            float(measurement["height_drift_mm"]) / 1000.0
            for measurement in bay_datum_views
        ],
        dtype=float,
    )
    # Only the final high-support pre-grasp view receives bounded lateral
    # authority.  Approach views still have to pass independently, proving
    # continuous target visibility, but the thin official rear shell makes
    # their oblique edge quantiles unsuitable for numerical fusion.
    raw_bay_y_correction_m = (
        float(stable_pregrasp_measurement["lateral_estimate_mm"]) / 1000.0
        if stable_pregrasp_y_eligible
        else float("nan")
    )
    bay_y_correction_m = (
        STEP_24_3_BAY_DATUM_Y_SCALE * raw_bay_y_correction_m
    )
    raw_bay_z_diagnostic_m = (
        float(np.median(bay_z_estimates_m))
        if len(bay_z_estimates_m)
        else float("nan")
    )
    # Z is deliberately zero-authority in Step 27.3.  The adopted official
    # shell supplies repeatable lateral guide information, but its thin
    # horizontal edge is not cross-view stable enough to command height.
    # Vertical centring remains protected by the existing geometric clearance,
    # lower-guide support-force and upright closed loops after grasp.
    bay_z_correction_m = 0.0
    bay_y_mad_m = (
        float(np.median(np.abs(bay_y_estimates_m - bay_y_correction_m)))
        if len(bay_y_estimates_m)
        else float("inf")
    )
    bay_z_mad_m = (
        float(np.median(np.abs(bay_z_estimates_m - raw_bay_z_diagnostic_m)))
        if len(bay_z_estimates_m)
        else float("inf")
    )
    bay_datum_yz_m = np.array(
        [bay_y_correction_m, bay_z_correction_m],
        dtype=float,
    )
    bay_datum_norm_m = float(np.linalg.norm(bay_datum_yz_m))
    bay_datum_gates = {
        "explicit_step_24_3_mode": bool(
            enable_step_24_3_bay_datum_estimate
        ),
        "stable_pregrasp_lateral_view": bool(
            any(
                measurement["label"] == AXIAL_VIEW_LABEL
                for measurement in bay_datum_views
            )
        ),
        "independent_approach_lateral_view": bool(
            any(
                measurement["label"] != AXIAL_VIEW_LABEL
                for measurement in bay_datum_views
            )
        ),
        "minimum_multiview_support": (
            len(bay_datum_views) >= MIN_ACCEPTED_LATERAL_VIEWS
        ),
        "stable_pregrasp_y_authority": bool(
            stable_pregrasp_y_eligible
        ),
        "z_visual_authority_disabled": bay_z_correction_m == 0.0,
        "finite_yz_correction": bool(
            np.all(np.isfinite(bay_datum_yz_m))
        ),
        "component_bounded": bool(
            np.all(
                np.abs(bay_datum_yz_m)
                <= STEP_24_3_MAX_BAY_DATUM_COMPONENT_M
            )
        ),
        "norm_bounded": bool(
            bay_datum_norm_m <= STEP_24_3_MAX_BAY_DATUM_NORM_M
        ),
    }
    accepted_bay_datum = all(bay_datum_gates.values())
    result = {
        "step": "23.7",
        "mode": "shadow_only",
        "algorithm": (
            "CAD_supported_gray_RGBD_world_quantiles_with_late_approach_"
            "visibility_and_stable_pregrasp_lateral_authority"
        ),
        "truth_isolation": {
            "inference_opened_audit_file": False,
            "runtime_object_pose_used": False,
            "projected_target_used": False,
            "nominal_directory": str(nominal_directory.resolve()),
            "query_directory": str(query_directory.resolve()),
        },
        "trajectory": {
            "controller_state": "approach_old",
            "added_waypoint": False,
            "added_hold": False,
            "added_return_motion": False,
            "lateral_view_labels": list(LATERAL_VIEW_LABELS),
            "axial_view_label": AXIAL_VIEW_LABEL,
        },
        "view_measurements": measurements,
        "accepted_lateral_view_labels": [
            measurement["label"] for measurement in accepted_lateral
        ],
        "accepted_lateral_view_count": len(accepted_lateral),
        "lateral_cross_view_mad_mm": (
            round(lateral_cross_view_mad_m * 1000.0, 4)
            if np.isfinite(lateral_cross_view_mad_m)
            else None
        ),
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
        "fusion_gates": fusion_gates,
        "accepted_for_future_contact_free_use": accepted,
        "rejection_reasons": [
            name for name, passed in fusion_gates.items() if not passed
        ],
        "applied_to_control": False,
        "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        "step_24_3_bay_datum_estimate": {
            "requested": bool(enable_step_24_3_bay_datum_estimate),
            "method": (
                "installed_pack_stable_pregrasp_world_Y_with_independent_approach_support_and_zero_XZ_authority"
            ),
            "interpretation": (
                "the constrained installed pack is used as a visual proxy "
                "for the lateral bay guide datum; Z remains under geometric "
                "clearance and support-force control rather than image control; "
                "approach views authorize visibility but do not numerically fuse"
            ),
            "accepted_view_labels": [
                measurement["label"] for measurement in bay_datum_views
            ],
            "accepted_view_count": len(bay_datum_views),
            "per_view_y_mm": _strict_vector(
                bay_y_estimates_m * 1000.0, 4
            ),
            "per_view_z_mm": _strict_vector(
                bay_z_estimates_m * 1000.0, 4
            ),
            "raw_stable_pregrasp_y_mm": (
                round(raw_bay_y_correction_m * 1000.0, 4)
                if np.isfinite(raw_bay_y_correction_m)
                else None
            ),
            "y_authority_view_label": AXIAL_VIEW_LABEL,
            "y_authority_gates": stable_pregrasp_y_gates,
            "approach_views_used_for_visibility_only": True,
            "frozen_y_scale": STEP_24_3_BAY_DATUM_Y_SCALE,
            "cross_view_y_mad_mm": (
                round(bay_y_mad_m * 1000.0, 4)
                if np.isfinite(bay_y_mad_m)
                else None
            ),
            "cross_view_y_mad_is_diagnostic_only": True,
            "cross_view_z_mad_mm": (
                round(bay_z_mad_m * 1000.0, 4)
                if np.isfinite(bay_z_mad_m)
                else None
            ),
            "raw_median_z_diagnostic_mm": (
                round(raw_bay_z_diagnostic_m * 1000.0, 4)
                if np.isfinite(raw_bay_z_diagnostic_m)
                else None
            ),
            "z_visual_control_authority": False,
            "suggested_correction_world_yz_mm": _strict_vector(
                bay_datum_yz_m * 1000.0, 4
            ),
            "suggested_correction_norm_mm": (
                round(bay_datum_norm_m * 1000.0, 4)
                if np.isfinite(bay_datum_norm_m)
                else None
            ),
            "gates": bay_datum_gates,
            "accepted": accepted_bay_datum,
            "rejection_reasons": [
                name
                for name, passed in bay_datum_gates.items()
                if not passed
            ],
            "applied_to_control": False,
            "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        },
        "safety_limits": {
            "minimum_lateral_point_count": MIN_LATERAL_POINT_COUNT,
            "minimum_axial_point_count": MIN_AXIAL_POINT_COUNT,
            "maximum_point_count_ratio_error": MAX_POINT_COUNT_RATIO_ERROR,
            "maximum_axial_robust_quantile_spread_mm": (
                MAX_AXIAL_ROBUST_QUANTILE_SPREAD_M * 1000.0
            ),
            "maximum_lateral_robust_quantile_spread_mm": (
                MAX_LATERAL_ROBUST_QUANTILE_SPREAD_M * 1000.0
            ),
            "maximum_height_drift_mm": MAX_HEIGHT_DRIFT_M * 1000.0,
            "minimum_accepted_lateral_views": MIN_ACCEPTED_LATERAL_VIEWS,
            "maximum_cross_view_lateral_mad_mm": (
                MAX_CROSS_VIEW_LATERAL_MAD_M * 1000.0
            ),
            "maximum_component_mm": MAX_CORRECTION_COMPONENT_M * 1000.0,
            "maximum_norm_mm": MAX_CORRECTION_NORM_M * 1000.0,
            "step_24_3_maximum_bay_datum_component_mm": (
                STEP_24_3_MAX_BAY_DATUM_COMPONENT_M * 1000.0
            ),
            "step_24_3_maximum_bay_datum_norm_mm": (
                STEP_24_3_MAX_BAY_DATUM_NORM_M * 1000.0
            ),
            "step_24_3_maximum_cross_view_height_mad_mm": (
                STEP_24_3_MAX_CROSS_VIEW_HEIGHT_MAD_M * 1000.0
            ),
            "step_24_3_bay_datum_y_scale": (
                STEP_24_3_BAY_DATUM_Y_SCALE
            ),
            "step_27_3_maximum_bay_datum_height_diagnostic_mm": (
                STEP_27_3_MAX_BAY_DATUM_HEIGHT_DIAGNOSTIC_M
                * 1000.0
            ),
            "step_27_3_maximum_stable_pregrasp_lateral_spread_mm": (
                STEP_27_3_MAX_STABLE_PREGRASP_LATERAL_SPREAD_M
                * 1000.0
            ),
            "step_27_3_maximum_stable_pregrasp_raw_y_mm": (
                STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M * 1000.0
            ),
        },
    }
    return result, overlays


def write_multiview_shadow_result(
    result: dict[str, Any],
    overlays: dict[str, Image.Image],
    output_directory: Path,
) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    result_path = (
        output_directory
        / "step_23_7_wrist_old_battery_multiview_shadow.json"
    )
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for label, overlay in overlays.items():
        overlay.save(output_directory / f"{label}_surface_overlay.png")
    return result_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nominal_directory", type=Path)
    parser.add_argument("query_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    result, overlays = localize_multiview_shadow(
        args.nominal_directory, args.query_directory
    )
    result_path = write_multiview_shadow_result(
        result, overlays, args.output_directory
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Result: {result_path.resolve()}")
    return 0 if result["accepted_for_future_contact_free_use"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
