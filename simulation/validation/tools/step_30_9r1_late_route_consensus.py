#!/usr/bin/env python3
"""Step30.9-R1 late-route multi-frame old-battery visual consensus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools import step_28_4_wrist_old_battery_dense_consensus as dense_v1
from tools import step_28_4_wrist_old_battery_terminal_anchor_consensus as parent


LATE_ROUTE_LABELS = tuple(
    f"old_battery_approach_stream_{step:04d}" for step in (220, 230, 240, 250)
)
MIN_ACCEPTED_LATE_ROUTE_VIEWS = 2
MAX_CONSENSUS_MAD_M = dense_v1.MAX_DENSE_CONSENSUS_MAD_M
RAW_Y_AUTHORITY_LIMIT_M = 0.00075


def localize_multiview_shadow(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    """Replace mandatory single terminal anchoring with strict late consensus."""

    result, overlays = parent.localize_multiview_shadow(
        nominal_directory,
        query_directory,
        enable_step_24_3_bay_datum_estimate=enable_step_24_3_bay_datum_estimate,
    )
    dense = result["step_28_4_dense_consensus"]
    datum = result["step_24_3_bay_datum_estimate"]
    late_packets: list[dict[str, Any]] = []
    late_packet_errors: list[str] = []
    for label in LATE_ROUTE_LABELS:
        path = dense_v1._sensor_path(query_directory, label)
        if not path.is_file():
            late_packet_errors.append(f"{label}:missing")
            continue
        try:
            packet = dense_v1.load_sensor_frame(path)
        except (FileNotFoundError, KeyError, TypeError, ValueError) as exc:
            late_packet_errors.append(f"{label}:{type(exc).__name__}")
            continue
        if packet.get("label") != label:
            late_packet_errors.append(f"{label}:label_mismatch")
            continue
        late_packets.append(packet)
    late_rgb_hashes = [str(packet["rgb_sha256"]) for packet in late_packets]
    try:
        late_timestamps = np.asarray(
            [float(packet["captured_unix_s"]) for packet in late_packets],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError):
        late_timestamps = np.asarray([], dtype=float)
        late_packet_errors.append("late_route:invalid_timestamp")
    measurements = {row["label"]: row for row in dense["measurements"]}
    present = [measurements[label] for label in LATE_ROUTE_LABELS if label in measurements]
    accepted = [
        row
        for row in present
        if row.get("accepted_for_step_28_4_dense_consensus") is True
    ]
    raw_y_m = np.asarray(
        [float(row["lateral_estimate_mm"]) / 1000.0 for row in accepted],
        dtype=float,
    )
    fused_raw_y_m = float(np.median(raw_y_m)) if len(raw_y_m) else float("nan")
    mad_m = (
        float(np.median(np.abs(raw_y_m - fused_raw_y_m)))
        if len(raw_y_m)
        else float("inf")
    )
    correction_y_m = dense_v1.STEP_24_3_BAY_DATUM_Y_SCALE * fused_raw_y_m
    correction_yz_m = np.asarray([correction_y_m, 0.0], dtype=float)
    correction_norm_m = float(np.linalg.norm(correction_yz_m))
    fusion = result["fusion_gates"]
    gates = {
        "explicit_step_24_3_mode": bool(enable_step_24_3_bay_datum_estimate),
        "all_four_late_route_frames_present": len(present) == len(LATE_ROUTE_LABELS),
        "all_four_late_route_packets_valid": (
            len(late_packets) == len(LATE_ROUTE_LABELS) and not late_packet_errors
        ),
        "unique_query_rgb_frames": (
            len(late_rgb_hashes) == len(LATE_ROUTE_LABELS)
            and len(set(late_rgb_hashes)) == len(LATE_ROUTE_LABELS)
            and bool(fusion["unique_query_rgb_frames"])
        ),
        "monotonic_query_timestamps": (
            len(late_timestamps) == len(LATE_ROUTE_LABELS)
            and bool(np.all(np.isfinite(late_timestamps)))
            and bool(np.all(np.diff(late_timestamps) > 0.0))
            and bool(fusion["monotonic_query_timestamps"])
        ),
        "minimum_two_strict_late_route_views": (
            len(accepted) >= MIN_ACCEPTED_LATE_ROUTE_VIEWS
        ),
        "late_route_consensus_mad_bounded": mad_m <= MAX_CONSENSUS_MAD_M,
        "fused_raw_y_within_v9_supported_envelope": bool(
            np.isfinite(fused_raw_y_m)
            and abs(fused_raw_y_m) <= RAW_Y_AUTHORITY_LIMIT_M
        ),
        "z_visual_authority_disabled": bool(correction_yz_m[1] == 0.0),
        "finite_yz_correction": bool(np.all(np.isfinite(correction_yz_m))),
        "component_bounded": bool(
            np.all(
                np.abs(correction_yz_m)
                <= dense_v1.STEP_24_3_MAX_BAY_DATUM_COMPONENT_M
            )
        ),
        "norm_bounded": (
            correction_norm_m <= dense_v1.STEP_24_3_MAX_BAY_DATUM_NORM_M
        ),
    }
    candidate_accepted = all(gates.values())
    datum.update(
        {
            "method": (
                "step30_9r1_strict_0220_to_0250_late_route_median_"
                "without_single_terminal_veto_and_zero_XZ_authority"
            ),
            "quality_anchor_source": "late_route_multi_frame_consensus",
            "quality_anchor_label": None,
            "quality_anchor_gates": {},
            "terminal_pregrasp_is_diagnostic_only": True,
            "accepted_view_labels": [row["label"] for row in accepted],
            "accepted_view_count": len(accepted),
            "per_view_y_mm": dense_v1._strict_vector(raw_y_m * 1000.0, 4),
            "raw_fused_y_mm": (
                round(fused_raw_y_m * 1000.0, 4)
                if np.isfinite(fused_raw_y_m)
                else None
            ),
            "dense_consensus_mad_mm": (
                round(mad_m * 1000.0, 4) if np.isfinite(mad_m) else None
            ),
            "suggested_correction_world_yz_mm": dense_v1._strict_vector(
                correction_yz_m * 1000.0, 4
            ),
            "suggested_correction_norm_mm": (
                round(correction_norm_m * 1000.0, 4)
                if np.isfinite(correction_norm_m)
                else None
            ),
            "gates": gates,
            "accepted": candidate_accepted,
            "rejection_reasons": [
                name for name, passed in gates.items() if not passed
            ],
            "applied_to_control": False,
            "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        }
    )
    result["algorithm"] = "step30_9r1_strict_late_route_multiframe_consensus"
    result["trajectory"].update(
        {
            "added_waypoint": False,
            "added_hold": False,
            "added_return_motion": False,
            "dense_sampling_only": True,
            "step30_9r1_changes_robot_motion": False,
        }
    )
    result["step_30_9r1_late_route_consensus"] = {
        "required_labels": list(LATE_ROUTE_LABELS),
        "present_labels": [row["label"] for row in present],
        "late_packet_errors": late_packet_errors,
        "late_rgb_sha256": late_rgb_hashes,
        "late_captured_unix_s": dense_v1._strict_vector(late_timestamps, 6),
        "accepted_labels": [row["label"] for row in accepted],
        "accepted_count": len(accepted),
        "minimum_accepted_count": MIN_ACCEPTED_LATE_ROUTE_VIEWS,
        "fused_raw_y_mm": datum["raw_fused_y_mm"],
        "consensus_mad_mm": datum["dense_consensus_mad_mm"],
        "maximum_consensus_mad_mm": MAX_CONSENSUS_MAD_M * 1000.0,
        "raw_y_authority_limit_mm": RAW_Y_AUTHORITY_LIMIT_M * 1000.0,
        "terminal_pregrasp_is_diagnostic_only": True,
        "gates": gates,
        "accepted": candidate_accepted,
    }
    return result, overlays
