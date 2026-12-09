#!/usr/bin/env python3
"""Step30.9-R2 parent-preserving late-route fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

from tools import step_28_4_wrist_old_battery_terminal_anchor_consensus as parent
from tools import step_30_9r1_late_route_consensus as r1


SOLE_FALLBACK_REJECTION = "terminal_or_final_route_quality_anchor_available"


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def localize_multiview_shadow(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    """Preserve accepted parent control; fallback only for sole anchor absence."""

    parent_result, parent_overlays = parent.localize_multiview_shadow(
        nominal_directory,
        query_directory,
        enable_step_24_3_bay_datum_estimate=enable_step_24_3_bay_datum_estimate,
    )
    parent_datum = parent_result["step_24_3_bay_datum_estimate"]
    parent_reasons = list(parent_datum.get("rejection_reasons") or [])
    parent_datum_sha = _canonical_sha256(parent_datum)
    if parent_datum.get("accepted") is True:
        parent_result["step_30_9r2_parent_preserving_fallback"] = {
            "branch": "accepted_parent_preserved",
            "parent_accepted": True,
            "parent_rejection_reasons": [],
            "fallback_invoked": False,
            "fallback_accepted": None,
            "control_relevant_parent_datum_preserved": True,
            "parent_datum_sha256_before_metadata": parent_datum_sha,
            "selected_datum_sha256": _canonical_sha256(
                parent_result["step_24_3_bay_datum_estimate"]
            ),
            "metadata_used_by_control": False,
        }
        return parent_result, parent_overlays

    sole_anchor_rejection = parent_reasons == [SOLE_FALLBACK_REJECTION]
    if not sole_anchor_rejection:
        parent_result["step_30_9r2_parent_preserving_fallback"] = {
            "branch": "non_anchor_parent_rejection_preserved",
            "parent_accepted": False,
            "parent_rejection_reasons": parent_reasons,
            "fallback_invoked": False,
            "fallback_accepted": None,
            "control_relevant_parent_datum_preserved": True,
            "parent_datum_sha256_before_metadata": parent_datum_sha,
            "selected_datum_sha256": _canonical_sha256(parent_datum),
            "metadata_used_by_control": False,
        }
        return parent_result, parent_overlays

    fallback_result, fallback_overlays = r1.localize_multiview_shadow(
        nominal_directory,
        query_directory,
        enable_step_24_3_bay_datum_estimate=enable_step_24_3_bay_datum_estimate,
    )
    fallback_datum = fallback_result["step_24_3_bay_datum_estimate"]
    fallback_evidence = fallback_result["step_30_9r1_late_route_consensus"]
    if fallback_datum.get("accepted") is True:
        fallback_result["step_30_9r2_parent_preserving_fallback"] = {
            "branch": "sole_anchor_rejection_recovered_by_r1",
            "parent_accepted": False,
            "parent_rejection_reasons": parent_reasons,
            "fallback_invoked": True,
            "fallback_accepted": True,
            "control_relevant_parent_datum_preserved": False,
            "parent_datum_sha256": parent_datum_sha,
            "selected_datum_sha256": _canonical_sha256(fallback_datum),
            "fallback_accepted_labels": fallback_evidence["accepted_labels"],
            "fallback_gates": fallback_evidence["gates"],
            "metadata_used_by_control": False,
        }
        return fallback_result, fallback_overlays

    parent_result["step_30_9r2_parent_preserving_fallback"] = {
        "branch": "sole_anchor_rejection_fallback_failed_parent_rejection_preserved",
        "parent_accepted": False,
        "parent_rejection_reasons": parent_reasons,
        "fallback_invoked": True,
        "fallback_accepted": False,
        "control_relevant_parent_datum_preserved": True,
        "parent_datum_sha256_before_metadata": parent_datum_sha,
        "selected_datum_sha256": _canonical_sha256(parent_datum),
        "fallback_rejection_reasons": fallback_datum.get("rejection_reasons"),
        "fallback_gates": fallback_evidence["gates"],
        "metadata_used_by_control": False,
    }
    return parent_result, parent_overlays
