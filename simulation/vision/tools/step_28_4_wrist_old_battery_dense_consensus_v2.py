#!/usr/bin/env python3
"""Step-28.4 v2 dense consensus including the already captured route step 0250."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from tools import step_28_4_wrist_old_battery_dense_consensus as _v1


DENSE_APPROACH_VIEW_LABELS = tuple(
    f"old_battery_approach_stream_{step:04d}" for step in range(190, 251, 10)
)


def localize_multiview_shadow(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    """Run v1 gates unchanged while including existing frame 0250."""

    original_labels = _v1.DENSE_APPROACH_VIEW_LABELS
    _v1.DENSE_APPROACH_VIEW_LABELS = DENSE_APPROACH_VIEW_LABELS
    try:
        result, overlays = _v1.localize_multiview_shadow(
            nominal_directory,
            query_directory,
            enable_step_24_3_bay_datum_estimate=enable_step_24_3_bay_datum_estimate,
        )
    finally:
        _v1.DENSE_APPROACH_VIEW_LABELS = original_labels
    result["algorithm"] = (
        "step28_4_v2_dense_existing_route_0190_to_0250_RGBD_spatial_consensus_"
        "with_frozen_authority"
    )
    result["trajectory"]["v2_additional_read_only_existing_frame"] = (
        "old_battery_approach_stream_0250"
    )
    return result, overlays
