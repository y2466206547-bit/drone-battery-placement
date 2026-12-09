#!/usr/bin/env python3
"""Step-28.4 terminal-or-final-route RGB-D quality-anchor consensus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools import step_28_4_wrist_old_battery_dense_consensus as _v1
from tools import step_28_4_wrist_old_battery_dense_consensus_v2 as _v2


FINAL_ROUTE_LABEL = "old_battery_approach_stream_0250"
MIN_INDEPENDENT_LATE_SUPPORT = 1
MIN_TOTAL_CONSENSUS_SUPPORT = 2


def localize_multiview_shadow(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    """Use the terminal frame or existing route frame 0250 as quality anchor."""

    result, overlays = _v2.localize_multiview_shadow(
        nominal_directory,
        query_directory,
        enable_step_24_3_bay_datum_estimate=enable_step_24_3_bay_datum_estimate,
    )
    dense = result["step_28_4_dense_consensus"]
    datum = result["step_24_3_bay_datum_estimate"]
    measurements = {row["label"]: row for row in dense["measurements"]}
    stable = next(
        row
        for row in result["view_measurements"]
        if row["label"] == _v1.AXIAL_VIEW_LABEL
    )
    stable_quality = all(dense["stable_pregrasp_quality_gates"].values())
    final_route = measurements.get(FINAL_ROUTE_LABEL)
    final_route_quality = bool(
        final_route is not None
        and final_route.get("accepted_for_step_28_4_dense_consensus") is True
    )
    if stable_quality:
        anchor = stable
        anchor_source = "terminal_pregrasp"
        anchor_quality_gates = dense["stable_pregrasp_quality_gates"]
    elif final_route_quality:
        anchor = final_route
        anchor_source = "existing_final_route_0250"
        anchor_quality_gates = final_route["step_28_4_dense_quality_gates"]
    else:
        anchor = None
        anchor_source = "unavailable"
        anchor_quality_gates = {}

    accepted_approach = [
        row
        for row in dense["measurements"]
        if row.get("accepted_for_step_28_4_dense_consensus") is True
    ]
    consensus = [*accepted_approach]
    if stable_quality:
        consensus.append(stable)
    independent_late = [
        row
        for row in accepted_approach
        if anchor is None or row["label"] != anchor["label"]
    ]
    raw_y_m = np.asarray(
        [float(row["lateral_estimate_mm"]) / 1000.0 for row in consensus],
        dtype=float,
    )
    fused_raw_y_m = float(np.median(raw_y_m)) if len(raw_y_m) else float("nan")
    mad_m = (
        float(np.median(np.abs(raw_y_m - fused_raw_y_m)))
        if len(raw_y_m)
        else float("inf")
    )
    correction_y_m = _v1.STEP_24_3_BAY_DATUM_Y_SCALE * fused_raw_y_m
    correction_yz_m = np.asarray([correction_y_m, 0.0], dtype=float)
    correction_norm_m = float(np.linalg.norm(correction_yz_m))
    gates = {
        "explicit_step_24_3_mode": bool(enable_step_24_3_bay_datum_estimate),
        "all_dense_reference_and_query_frames_present": not dense["missing_labels"],
        "terminal_or_final_route_quality_anchor_available": anchor is not None,
        "minimum_independent_late_route_support": (
            len(independent_late) >= MIN_INDEPENDENT_LATE_SUPPORT
        ),
        "minimum_terminal_anchor_consensus_support": (
            len(consensus) >= MIN_TOTAL_CONSENSUS_SUPPORT
        ),
        "dense_consensus_mad_bounded": mad_m <= _v1.MAX_DENSE_CONSENSUS_MAD_M,
        "fused_raw_y_within_frozen_supported_envelope": bool(
            np.isfinite(fused_raw_y_m)
            and abs(fused_raw_y_m) <= _v1.STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M
        ),
        "z_visual_authority_disabled": bool(correction_yz_m[1] == 0.0),
        "finite_yz_correction": bool(np.all(np.isfinite(correction_yz_m))),
        "component_bounded": bool(
            np.all(
                np.abs(correction_yz_m)
                <= _v1.STEP_24_3_MAX_BAY_DATUM_COMPONENT_M
            )
        ),
        "norm_bounded": (
            correction_norm_m <= _v1.STEP_24_3_MAX_BAY_DATUM_NORM_M
        ),
    }
    accepted = all(gates.values())
    datum.update(
        {
            "method": (
                "step28_4_terminal_or_existing_0250_quality_anchor_with_"
                "independent_late_route_support_and_zero_XZ_authority"
            ),
            "quality_anchor_source": anchor_source,
            "quality_anchor_label": anchor["label"] if anchor is not None else None,
            "quality_anchor_gates": anchor_quality_gates,
            "accepted_view_labels": [row["label"] for row in consensus],
            "accepted_view_count": len(consensus),
            "per_view_y_mm": _v1._strict_vector(raw_y_m * 1000.0, 4),
            "raw_fused_y_mm": (
                round(fused_raw_y_m * 1000.0, 4)
                if np.isfinite(fused_raw_y_m)
                else None
            ),
            "dense_consensus_mad_mm": (
                round(mad_m * 1000.0, 4) if np.isfinite(mad_m) else None
            ),
            "suggested_correction_world_yz_mm": _v1._strict_vector(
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
        "step28_4_terminal_or_existing_0250_quality_anchor_dense_consensus"
    )
    result["trajectory"].update(
        {
            "added_waypoint": False,
            "added_hold": False,
            "added_return_motion": False,
            "dense_sampling_only": True,
            "terminal_anchor_fallback_changes_robot_motion": False,
        }
    )
    result["step_28_4_terminal_anchor"] = {
        "quality_anchor_source": anchor_source,
        "quality_anchor_label": datum["quality_anchor_label"],
        "stable_pregrasp_quality_accepted": stable_quality,
        "final_route_0250_quality_accepted": final_route_quality,
        "accepted_approach_count": len(accepted_approach),
        "independent_late_support_count": len(independent_late),
        "accepted_consensus_count": len(consensus),
        "fused_raw_y_mm": datum["raw_fused_y_mm"],
        "consensus_mad_mm": datum["dense_consensus_mad_mm"],
        "accepted": accepted,
    }
    return result, overlays
