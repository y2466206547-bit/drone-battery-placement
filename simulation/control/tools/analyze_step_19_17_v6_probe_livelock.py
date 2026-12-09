#!/usr/bin/env python3
"""Read-only diagnosis of the Step19.17-v6 safe probe livelock."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "results/step_19_17_v6_probe_matrix.json"
OUTPUT = ROOT / "results/step_19_17_v6_probe_livelock_diagnosis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 probe diagnosis")
    matrix = json.loads(MATRIX.read_text())
    runs = []
    for row in matrix["runs"]:
        log = ROOT / row["console_log"]
        text = log.read_text(errors="replace")
        target_errors = [float(value) for value in re.findall(r"target_Y_error=(-?[0-9.]+) mm", text)]
        battery_x = [float(value) for value in re.findall(r"battery x=([0-9.]+) m", text)]
        saturated = len(re.findall(r"bias/bias_delta_mm=-0\.600/0\.000", text))
        paused = len(re.findall(r"axial_paused=True", text))
        runs.append({
            "case_id": row["case_id"],
            "result": row["result"],
            "safe": row["safe"],
            "maximum_absolute_target_y_error_mm": max([abs(value) for value in target_errors], default=None),
            "battery_x_span_mm": (max(battery_x) - min(battery_x)) * 1000.0 if battery_x else None,
            "saturated_bias_reports": saturated,
            "axial_paused_reports": paused,
            "console_sha256_verified": sha256(log) == row["console_sha256"],
        })
    checks = {
        "complete_negative_3": matrix["complete"] and matrix["status"] == "complete_negative" and len(runs) == 3,
        "all_safe_timeouts": all(run["safe"] and "extract_old' timed out" in run["result"] for run in runs),
        "all_biases_saturated": all(run["saturated_bias_reports"] > 0 for run in runs),
        "all_axial_pause_active": all(run["axial_paused_reports"] > 0 for run in runs),
        "all_large_unreachable_target_errors": all(run["maximum_absolute_target_y_error_mm"] is not None and run["maximum_absolute_target_y_error_mm"] > 1.5 for run in runs),
        "all_x_motion_nearly_stalled": all(run["battery_x_span_mm"] is not None and run["battery_x_span_mm"] < 2.0 for run in runs),
        "no_unsafe": matrix["aggregate"]["unsafe"] == 0,
        "console_hashes_verified": all(run["console_sha256_verified"] for run in runs),
        "v6_controller_not_adopted": matrix["accepted"] is False,
    }
    passed = all(checks.values())
    payload = {
        "schema": "step_19_17_v6_probe_livelock_diagnosis_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "classification": "safe_livelock_from_unreachable_visual_anchor_and_zero_axial_progress",
        "checks": checks,
        "runs": runs,
        "decision": {
            "reuse_v6_probe_as_success_denominator": False,
            "anchor_next_bias_to_extract_entry_measured_battery_y": True,
            "replace_zero_axial_progress_with_bounded_slow_progress": True,
            "change_hard_safety_threshold": False,
            "full_matrix_allowed": False,
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_PROBE_LIVELOCK_DIAGNOSIS: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
