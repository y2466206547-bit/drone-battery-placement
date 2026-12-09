#!/usr/bin/env python3
"""Correct the frozen v1 livelock span criterion without hiding its failure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results/step_19_17_v6_probe_livelock_diagnosis.json"
MATRIX = ROOT / "results/step_19_17_v6_probe_matrix.json"
OUTPUT = ROOT / "results/step_19_17_v6_probe_livelock_diagnosis_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 livelock diagnosis v2")
    v1 = json.loads(V1.read_text())
    matrix = json.loads(MATRIX.read_text())
    runs = v1["runs"]
    checks = {
        "v1_retained_as_8_of_9": v1["passed"] is False and v1["passed_count"] == 8 and v1["check_count"] == 9,
        "v1_only_failed_overstrict_2mm_span": [name for name, value in v1["checks"].items() if not value] == ["all_x_motion_nearly_stalled"],
        "complete_negative_3": matrix["complete"] and matrix["status"] == "complete_negative" and len(runs) == 3,
        "all_safe_timeouts": all(run["safe"] and "extract_old' timed out" in run["result"] for run in runs),
        "all_biases_saturated": all(run["saturated_bias_reports"] > 0 for run in runs),
        "all_axial_pause_active": all(run["axial_paused_reports"] > 0 for run in runs),
        "all_large_unreachable_target_errors": all(run["maximum_absolute_target_y_error_mm"] > 1.5 for run in runs),
        "all_progress_below_60mm_of_210mm_stroke": all(run["battery_x_span_mm"] < 60.0 for run in runs),
        "no_unsafe": matrix["aggregate"]["unsafe"] == 0,
        "console_hashes_verified": all(run["console_sha256_verified"] for run in runs),
    }
    passed = all(checks.values())
    payload = {
        "schema": "step_19_17_v6_probe_livelock_diagnosis_v2",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "revision_reason": "v1 incorrectly required less than 2 mm total X span; livelock means failure to complete the frozen 210 mm stroke, and all rows progressed less than 60 mm before the 8000-step timeout",
        "v1_sha256": sha256(V1),
        "classification": "safe_livelock_from_unreachable_visual_anchor_and_excessive_axial_pausing",
        "checks": checks,
        "runs": runs,
        "decision": {
            "v1_failure_hidden_or_overwritten": False,
            "anchor_next_bias_to_extract_entry_measured_battery_y": True,
            "replace_zero_axial_progress_with_bounded_slow_progress": True,
            "change_hard_safety_threshold": False,
            "full_matrix_allowed": False,
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_PROBE_LIVELOCK_DIAGNOSIS_V2: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
