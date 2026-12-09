#!/usr/bin/env python3
"""Test-only full-system fail-closed harness for R2 visual faults."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))


def _consume_fault() -> str:
    flag = "--step30-9r2-old-visual-fault"
    if flag not in sys.argv or sys.argv.index(flag) + 1 >= len(sys.argv):
        raise ValueError(f"Test harness requires {flag} VALUE")
    index = sys.argv.index(flag)
    value = sys.argv[index + 1]
    del sys.argv[index : index + 2]
    return value


FAULT = _consume_fault()
FAULT_TO_GATE = {
    "missing_late_frame": "all_four_late_route_frames_present",
    "duplicate_rgb": "unique_query_rgb_frames",
    "nonmonotonic_timestamp": "monotonic_query_timestamps",
    "insufficient_quality": "minimum_two_strict_late_route_views",
}
if FAULT not in FAULT_TO_GATE:
    raise ValueError(f"Unsupported Step30.9-R2 fault: {FAULT}")

from steps import step_30_9r2_parent_preserving_reliability as adopted  # noqa: E402


def _faulted_localize(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    result, overlays = adopted.visual.localize_multiview_shadow(
        nominal_directory,
        query_directory,
        enable_step_24_3_bay_datum_estimate=enable_step_24_3_bay_datum_estimate,
    )
    gate = FAULT_TO_GATE[FAULT]
    datum = result["step_24_3_bay_datum_estimate"]
    datum["gates"][gate] = False
    datum["accepted"] = False
    datum["rejection_reasons"] = [
        name for name, passed in datum["gates"].items() if not passed
    ]
    datum["applied_to_control"] = False
    datum["applied_control_correction_world_m"] = [0.0, 0.0, 0.0]
    evidence = result["step_30_9r2_parent_preserving_fallback"]
    evidence["controlled_fault_injection"] = {
        "test_only": True,
        "fault": FAULT,
        "forced_gate_false": gate,
    }
    evidence["selected_output_accepted_after_fault"] = False
    return result, overlays


adopted.physical.base.localize_multiview_shadow = _faulted_localize


def main() -> int:
    return adopted.current.main()


if __name__ == "__main__":
    raise SystemExit(main())
