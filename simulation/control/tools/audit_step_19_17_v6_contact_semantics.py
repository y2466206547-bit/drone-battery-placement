#!/usr/bin/env python3
"""Static audit of the Step19.17-v6 contact-view and trace semantics."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v6_contact_semantics_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 contact semantics audit")
    base = ROOT / "pick_place_ik.py"
    diagnostic = ROOT / "steps/step_19_17_v6_command_force_diagnostic.py"
    base_text = base.read_text()
    diagnostic_text = diagnostic.read_text()
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("base_syntax", ast.parse(base_text) is not None)
    check("diagnostic_syntax", ast.parse(diagnostic_text) is not None)
    check("old_battery_is_single_sensor_body", 'prim_paths_expr="/World/OldBattery"' in base_text)
    expected_filter_order = """filter_paths_expr=[
            BAY_BASE_PATH,
            LEFT_FINGER_PATH,
            RIGHT_FINGER_PATH,
            *BAY_CONTACT_PATHS,
        ],
        name="old_battery_bay_contact_view"""
    check("old_view_filter_order", expected_filter_order in base_text)
    check("bay_path_order", '"/World/BatteryBay/YMinusGuide",\n    "/World/BatteryBay/YPlusGuide",\n    "/World/BatteryBay/ZMinusGuide",' in base_text)
    check("guide_geometry_signs", 'for label, sign in (("YMinusGuide", -1.0), ("YPlusGuide", 1.0))' in base_text)
    check("trace_reads_rows_3_4", "y_minus = force_matrix[3].copy()" in diagnostic_text and "y_plus = force_matrix[4].copy()" in diagnostic_text)
    check("trace_records_raw_vectors", all(name in diagnostic_text for name in ("y_minus_fx_n", "y_minus_fy_n", "y_plus_fx_n", "y_plus_fy_n")))
    check("trace_records_actual_motion", all(name in diagnostic_text for name in ("battery_delta_y_m", "flange_delta_y_m", "battery_delta_x_m")))
    check("trace_records_intended_parent_step", "predicted_parent_y_step_m" in diagnostic_text)
    check("trace_is_read_only_over_frozen_v5", "return super()._apply_hysteretic_side_force_reference()" in diagnostic_text and "control_change=False" in diagnostic_text)
    check("trace_has_no_true_control_authority", '"true_bay_pose_used_for_control": False' in diagnostic_text and '"true_clearance_used_for_control": False' in diagnostic_text)
    check("hard_safety_unchanged", "OLD_EXTRACTION_WALL_FORCE_MAX_SAFE = 5.0" in base_text and "OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE = 20.0" in base_text)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v6_contact_semantics_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "conclusion_boundary": "static source mapping only; force-vector sign and command response require fresh physical trace",
        "hashes": {"base": sha256(base), "diagnostic": sha256(diagnostic)},
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_CONTACT_SEMANTICS_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
