#!/usr/bin/env python3
"""Pure safety gate for a bounded contact-free visual pre-entry aggregate."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


MINIMUM_TRACKING_FRAMES = 10
MAXIMUM_CORRECTION_NORM_M = 0.003
AXIAL_ZERO_TOLERANCE_M = 1e-12


def aggregate_visual_preentry_correction(
    suggestions_world_m: Sequence[Sequence[float]] | np.ndarray,
    *,
    minimum_tracking_frames: int = MINIMUM_TRACKING_FRAMES,
    maximum_correction_norm_m: float = MAXIMUM_CORRECTION_NORM_M,
    axial_zero_tolerance_m: float = AXIAL_ZERO_TOLERANCE_M,
) -> dict[str, object]:
    """Return an auditable, fail-closed median aggregation decision.

    Rejected inputs always return an all-zero control correction. The candidate
    is retained separately for diagnosis and is never the applied output.
    """

    if minimum_tracking_frames <= 0:
        raise ValueError("minimum_tracking_frames must be positive")
    if maximum_correction_norm_m <= 0.0:
        raise ValueError("maximum_correction_norm_m must be positive")
    if axial_zero_tolerance_m < 0.0:
        raise ValueError("axial_zero_tolerance_m cannot be negative")

    try:
        suggestions = np.asarray(suggestions_world_m, dtype=float)
    except (TypeError, ValueError):
        suggestions = np.empty((0, 0), dtype=float)
    if suggestions.size == 0 and suggestions.ndim == 1:
        suggestions = np.empty((0, 3), dtype=float)

    accepted = False
    reason = "malformed_suggestion_shape"
    candidate = np.zeros(3, dtype=float)
    count = int(suggestions.shape[0]) if suggestions.ndim >= 1 else 0

    if suggestions.ndim == 2 and suggestions.shape[1] == 3:
        if count < minimum_tracking_frames:
            reason = "insufficient_tracking_frames"
        else:
            candidate = np.median(suggestions, axis=0)
            lateral_norm_m = float(np.linalg.norm(candidate[1:]))
            if not np.all(np.isfinite(candidate)):
                reason = "nonfinite_aggregate"
            elif abs(float(candidate[0])) > axial_zero_tolerance_m:
                reason = "axial_correction_forbidden"
            elif lateral_norm_m > maximum_correction_norm_m:
                reason = "aggregate_exceeds_3mm_contact_free_limit"
            else:
                accepted = True
                reason = "tracking_median_within_contact_free_limit"

    candidate_is_finite = bool(np.all(np.isfinite(candidate)))
    diagnostic_candidate = (
        candidate if candidate_is_finite else np.zeros(3, dtype=float)
    )
    applied = candidate if accepted else np.zeros(3, dtype=float)
    candidate_norm_mm = (
        float(np.linalg.norm(candidate[1:])) * 1000.0
        if candidate_is_finite
        else None
    )
    return {
        "accepted": accepted,
        "reason": reason,
        "eligible_tracking_frame_count": count,
        "minimum_tracking_frame_count": minimum_tracking_frames,
        "maximum_correction_norm_mm": maximum_correction_norm_m * 1000.0,
        "candidate_is_finite": candidate_is_finite,
        "candidate_correction_world_m": diagnostic_candidate.tolist(),
        "candidate_correction_norm_mm": candidate_norm_mm,
        "applied_control_correction_world_m": applied.tolist(),
        "applied_control_correction_norm_mm": (
            float(np.linalg.norm(applied[1:])) * 1000.0
        ),
    }
