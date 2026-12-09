#!/usr/bin/env python3
"""Test-only harness that forces the R2 sole-anchor fallback branch."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))


FLAG = "--step30-9r2-force-sole-anchor-unavailable"
if FLAG not in sys.argv:
    raise ValueError(f"Test harness requires {FLAG}")
sys.argv.remove(FLAG)

from steps import step_30_9r2_parent_preserving_reliability as adopted  # noqa: E402


_original_parent_localize = adopted.visual.parent.localize_multiview_shadow


def _forced_parent_anchor_unavailable(
    nominal_directory: Path,
    query_directory: Path,
    *,
    enable_step_24_3_bay_datum_estimate: bool = False,
) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    result, overlays = _original_parent_localize(
        nominal_directory,
        query_directory,
        enable_step_24_3_bay_datum_estimate=enable_step_24_3_bay_datum_estimate,
    )
    datum = result["step_24_3_bay_datum_estimate"]
    datum["accepted"] = False
    datum["rejection_reasons"] = [adopted.visual.SOLE_FALLBACK_REJECTION]
    datum["gates"][adopted.visual.SOLE_FALLBACK_REJECTION] = False
    datum["applied_to_control"] = False
    datum["applied_control_correction_world_m"] = [0.0, 0.0, 0.0]
    result["step_30_9r2_controlled_parent_fault"] = {
        "test_only": True,
        "forced_parent_rejection": adopted.visual.SOLE_FALLBACK_REJECTION,
        "sensor_packets_modified": False,
    }
    return result, overlays


adopted.visual.parent.localize_multiview_shadow = _forced_parent_anchor_unavailable


def main() -> int:
    return adopted.current.main()


if __name__ == "__main__":
    raise SystemExit(main())
