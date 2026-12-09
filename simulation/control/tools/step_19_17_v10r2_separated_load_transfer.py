#!/usr/bin/env python3
"""R2 shared timing repair for the v10 adaptive-grip diagnostic.

Both paired arms restore the base controller's original 15 mm late
load-transfer overlap.  The only between-arm variable remains whether the
guide-supported extraction segment uses the bounded adaptive supervisor.
"""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10_adaptive_grip_diagnostic as diagnostic  # noqa: E402


V7_EARLY_LOAD_TRANSFER_OVERLAP_M = 0.200
R2_LATE_LOAD_TRANSFER_OVERLAP_M = 0.015

if abs(float(diagnostic.v7.base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP) - V7_EARLY_LOAD_TRANSFER_OVERLAP_M) > 1e-12:
    raise RuntimeError("R2 expected the frozen v7 200 mm early load-transfer configuration")

diagnostic.v7.base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = R2_LATE_LOAD_TRANSFER_OVERLAP_M


def main(arm: str, adaptive_enabled: bool) -> int:
    if arm not in {"current_50n", "adaptive_bounded"}:
        raise RuntimeError(f"invalid R2 arm: {arm}")
    if abs(float(diagnostic.v7.base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP) - R2_LATE_LOAD_TRANSFER_OVERLAP_M) > 1e-12:
        raise RuntimeError("R2 late load-transfer timing was not retained")
    diagnostic.ARM_NAME = arm
    diagnostic.ADAPTIVE_ENABLED = bool(adaptive_enabled)
    print(
        "STEP19_17_V10R2_SEPARATED_LOAD_TRANSFER: "
        f"arm={arm}, adaptive_enabled={adaptive_enabled}, "
        f"shared_late_load_transfer_overlap_mm={R2_LATE_LOAD_TRANSFER_OVERLAP_M * 1000.0:.1f}, "
        "guide_supported_segment_force=current_50n_or_bounded_35_50n, "
        "near_exit_parent_force_n=235.0, both_arms_same_timing=True, "
        "mechanical_bias_change=False, safety_threshold_change=False, "
        "learning_change=False, attachment=False"
    )
    return diagnostic.main()

