#!/usr/bin/env python3
"""Step-28.4 dense, route-only wrist RGB-D bay-datum candidate.

The candidate keeps the existing ``approach_old`` trajectory and terminal
pre-grasp observation.  It adds no physics step, hold, waypoint or return
motion: it only samples the already-rendered trajectory every ten controller
steps.  The single terminal frame remains mandatory quality evidence, while
bounded Y authority comes from a robust spatial median of independently
accepted late-route views and that terminal frame.

This module deliberately wraps, rather than edits, the frozen Step-23.7/27.3
implementation so Step-28.3 can remain reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools.step_23_6_wrist_old_battery_shadow import load_sensor_frame
from tools.step_23_7_wrist_old_battery_multiview_shadow import (
    AXIAL_VIEW_LABEL,
    STEP_24_3_BAY_DATUM_Y_SCALE,
    STEP_24_3_MAX_BAY_DATUM_COMPONENT_M,
    STEP_24_3_MAX_BAY_DATUM_NORM_M,
    STEP_27_3_MAX_BAY_DATUM_HEIGHT_DIAGNOSTIC_M,
    STEP_27_3_MAX_STABLE_PREGRASP_LATERAL_SPREAD_M,
    STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M,
    _render_mask_overlay,
    _sensor_path,
    _strict_vector,
    _view_measurement,
    localize_multiview_shadow as frozen_localize_multiview_shadow,
)


DENSE_APPROACH_VIEW_LABELS = tuple(
    f"old_battery_approach_stream_{step:04d}"
    for step in range(190, 241, 10)
)
MIN_DENSE_APPROACH_SUPPORT = 2
MIN_DENSE_CONSENSUS_SUPPORT = 3
# This is an evidence-consistency gate, not a control-authority enlargement.
# It is tighter than the full 1.0 mm supported Y span and is applied before
# the unchanged +/-0.50 mm fused raw-Y authority envelope.
MAX_DENSE_CONSENSUS_MAD_M = 0.00030


def _quality_without_single_frame_authority(
    measurement: dict[str, Any],
) -> dict[str, bool]:
    gates = {
        name: bool(passed)
        for name, passed in measurement["lateral_gates"].items()
        if name not in {"height_consistency", "lateral_quantile_consistency"}
    }
    gates["height_diagnostic_within_supported_envelope"] = bool(
        abs(float(measurement["height_drift_mm"]))
        <= STEP_27_3_MAX_BAY_DATUM_HEIGHT_DIAGNOSTIC_M * 1000.0
    )
    gates["lateral_spread_within_supported_envelope"] = bool(
        float(measurement["lateral_robust_quantile_spread_mm"])
        <= STEP_27_3_MAX_STABLE_PREGRASP_LATERAL_SPREAD_M * 1000.0
    )
    return gates


def localize_multiview_shadow(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    """Evaluate the frozen result and the Step-28.4 dense consensus."""

    result, overlays = frozen_localize_multiview_shadow(
        nominal_directory,
        query_directory,
        enable_step_24_3_bay_datum_estimate=(
            enable_step_24_3_bay_datum_estimate
        ),
    )
    dense_measurements: list[dict[str, Any]] = []
    missing_labels: list[str] = []
    for label in DENSE_APPROACH_VIEW_LABELS:
        nominal_path = _sensor_path(nominal_directory, label)
        query_path = _sensor_path(query_directory, label)
        if not nominal_path.is_file() or not query_path.is_file():
            missing_labels.append(label)
            continue
        nominal_packet = load_sensor_frame(nominal_path)
        query_packet = load_sensor_frame(query_path)
        measurement, query_mask, query_rgb = _view_measurement(
            nominal_packet, query_packet, label
        )
        quality_gates = _quality_without_single_frame_authority(measurement)
        measurement["step_28_4_dense_quality_gates"] = quality_gates
        measurement["accepted_for_step_28_4_dense_consensus"] = all(
            quality_gates.values()
        )
        dense_measurements.append(measurement)
        overlays[label] = _render_mask_overlay(query_rgb, query_mask)

    frozen_measurements = {
        row["label"]: row for row in result["view_measurements"]
    }
    stable = frozen_measurements[AXIAL_VIEW_LABEL]
    stable_quality_gates = _quality_without_single_frame_authority(stable)
    stable_quality_accepted = all(stable_quality_gates.values())
    accepted_approach = [
        row
        for row in dense_measurements
        if row["accepted_for_step_28_4_dense_consensus"]
    ]
    consensus_measurements = [*accepted_approach]
    if stable_quality_accepted:
        consensus_measurements.append(stable)
    raw_y_values_m = np.asarray(
        [float(row["lateral_estimate_mm"]) / 1000.0 for row in consensus_measurements],
        dtype=float,
    )
    fused_raw_y_m = (
        float(np.median(raw_y_values_m))
        if len(raw_y_values_m)
        else float("nan")
    )
    consensus_mad_m = (
        float(np.median(np.abs(raw_y_values_m - fused_raw_y_m)))
        if len(raw_y_values_m)
        else float("inf")
    )
    correction_y_m = STEP_24_3_BAY_DATUM_Y_SCALE * fused_raw_y_m
    correction_yz_m = np.asarray([correction_y_m, 0.0], dtype=float)
    correction_norm_m = float(np.linalg.norm(correction_yz_m))
    gates = {
        "explicit_step_24_3_mode": bool(enable_step_24_3_bay_datum_estimate),
        "all_dense_reference_and_query_frames_present": not missing_labels,
        "stable_pregrasp_quality_evidence": stable_quality_accepted,
        "minimum_independent_dense_approach_support": (
            len(accepted_approach) >= MIN_DENSE_APPROACH_SUPPORT
        ),
        "minimum_dense_consensus_support": (
            len(consensus_measurements) >= MIN_DENSE_CONSENSUS_SUPPORT
        ),
        "dense_consensus_mad_bounded": (
            consensus_mad_m <= MAX_DENSE_CONSENSUS_MAD_M
        ),
        "fused_raw_y_within_frozen_supported_envelope": bool(
            np.isfinite(fused_raw_y_m)
            and abs(fused_raw_y_m) <= STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M
        ),
        "z_visual_authority_disabled": bool(correction_yz_m[1] == 0.0),
        "finite_yz_correction": bool(np.all(np.isfinite(correction_yz_m))),
        "component_bounded": bool(
            np.all(np.abs(correction_yz_m) <= STEP_24_3_MAX_BAY_DATUM_COMPONENT_M)
        ),
        "norm_bounded": correction_norm_m <= STEP_24_3_MAX_BAY_DATUM_NORM_M,
    }
    accepted = all(gates.values())
    datum = result["step_24_3_bay_datum_estimate"]
    datum.update(
        {
            "method": (
                "step28_4_existing_route_dense_spatial_median_with_"
                "mandatory_terminal_quality_and_zero_XZ_authority"
            ),
            "accepted_view_labels": [
                row["label"] for row in consensus_measurements
            ],
            "accepted_view_count": len(consensus_measurements),
            "per_view_y_mm": _strict_vector(raw_y_values_m * 1000.0, 4),
            "raw_stable_pregrasp_y_mm": stable["lateral_estimate_mm"],
            "raw_fused_y_mm": (
                round(fused_raw_y_m * 1000.0, 4)
                if np.isfinite(fused_raw_y_m)
                else None
            ),
            "y_authority_view_label": "dense_route_spatial_median",
            "y_authority_gates": stable_quality_gates,
            "approach_views_used_for_visibility_only": False,
            "dense_consensus_mad_mm": (
                round(consensus_mad_m * 1000.0, 4)
                if np.isfinite(consensus_mad_m)
                else None
            ),
            "suggested_correction_world_yz_mm": _strict_vector(
                correction_yz_m * 1000.0, 4
            ),
            "suggested_correction_norm_mm": (
                round(correction_norm_m * 1000.0, 4)
                if np.isfinite(correction_norm_m)
                else None
            ),
            "gates": gates,
            "accepted": accepted,
            "rejection_reasons": [name for name, passed in gates.items() if not passed],
            "applied_to_control": False,
            "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        }
    )
    result["algorithm"] = (
        "step28_4_dense_existing_route_RGBD_spatial_consensus_with_frozen_authority"
    )
    result["trajectory"].update(
        {
            "added_waypoint": False,
            "added_hold": False,
            "added_return_motion": False,
            "dense_sampling_only": True,
            "dense_lateral_view_labels": list(DENSE_APPROACH_VIEW_LABELS),
        }
    )
    result["step_28_4_dense_consensus"] = {
        "missing_labels": missing_labels,
        "measurements": dense_measurements,
        "stable_pregrasp_quality_gates": stable_quality_gates,
        "accepted_approach_count": len(accepted_approach),
        "accepted_consensus_count": len(consensus_measurements),
        "fused_raw_y_mm": datum["raw_fused_y_mm"],
        "consensus_mad_mm": datum["dense_consensus_mad_mm"],
        "frozen_raw_y_authority_limit_mm": (
            STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M * 1000.0
        ),
        "maximum_consensus_mad_mm": MAX_DENSE_CONSENSUS_MAD_M * 1000.0,
        "accepted": accepted,
    }
    return result, overlays
