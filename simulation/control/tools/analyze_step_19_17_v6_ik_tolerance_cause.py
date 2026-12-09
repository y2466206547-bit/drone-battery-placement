#!/usr/bin/env python3
"""Freeze the source/trace cause linking v5 Y steps to IK tolerance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v6_ik_tolerance_cause.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 IK cause analysis")
    base = ROOT / "pick_place_ik.py"
    analysis_path = ROOT / "results/step_19_17_v6_diagnostic_analysis.json"
    result_path = ROOT / "results/step_19_17_v6_diagnostic_result.json"
    base_text = base.read_text()
    analysis = json.loads(analysis_path.read_text())
    result = json.loads(result_path.read_text())
    metrics = analysis["metrics"]
    checks = {
        "fresh_trace_sufficient": result["diagnostic_sufficient"] is True and result["trace_row_count"] == 1869,
        "force_vector_sign_consistent": metrics["active_y_plus_negative_fy_fraction"] == 1.0,
        "extraction_ik_tolerance_0_05mm": "position_tolerance=0.00005" in base_text,
        "load_transfer_y_step_0_04mm": "0.00004\n                            if load_transfer_active" in base_text,
        "ordinary_y_step_0_005mm": "else 0.000005" in base_text,
        "both_y_steps_below_ik_tolerance": 0.00004 < 0.00005 and 0.000005 < 0.00005,
        "flange_tracking_not_reliable": metrics["next_flange_negative_y_fraction"] < 0.60,
        "battery_tracking_not_reliable": metrics["next_battery_negative_y_fraction"] < 0.60,
        "axial_progress_competed_with_unload": metrics["simultaneous_unload_and_axial_progress_rows"] > 1000,
        "hard_wall_limit_retained": "OLD_EXTRACTION_WALL_FORCE_MAX_SAFE = 5.0" in base_text,
    }
    passed = all(checks.values())
    payload = {
        "schema": "step_19_17_v6_ik_tolerance_cause_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(checks.values()),
        "check_count": len(checks),
        "classification": "requested_y_step_below_extraction_ik_tolerance_with_concurrent_axial_progress",
        "checks": checks,
        "observed": metrics,
        "decision": {
            "reverse_force_direction": False,
            "retune_hysteresis_only": False,
            "lower_extract_only_ik_tolerance_required": True,
            "pause_axial_progress_during_side_unload_required": True,
            "bounded_accumulated_bias_required": True,
            "full_matrix_allowed_before_controlled_probe": False,
        },
        "hashes": {
            "base": sha256(base),
            "diagnostic_analysis": sha256(analysis_path),
            "diagnostic_result": sha256(result_path),
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_IK_TOLERANCE_CAUSE: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
