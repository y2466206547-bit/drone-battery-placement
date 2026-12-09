#!/usr/bin/env python3
"""Unit/source audit for Step19.17-v7 entry anchoring and slow axial progress."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import step_19_17_v7_entry_anchor_control as control  # noqa: E402


OUTPUT = ROOT / "results/step_19_17_v7_entry_anchor_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v7 audit")
    helper = ROOT / "tools/step_19_17_v7_entry_anchor_control.py"
    candidate = ROOT / "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"
    base = ROOT / "pick_place_ik.py"
    helper_text = helper.read_text()
    candidate_text = candidate.read_text()
    base_text = base.read_text()
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("helper_syntax", ast.parse(helper_text) is not None)
    check("candidate_syntax", ast.parse(candidate_text) is not None)
    neutral = control.update_entry_anchor_bias(0.0, 0.0, control.EntryAnchorState())
    check("neutral_holds", neutral.state == control.EntryAnchorState() and not neutral.slow_axial)
    plus = control.update_entry_anchor_bias(0.0, 3.0, control.EntryAnchorState())
    check("y_plus_negative_bias", plus.state.direction == -1 and plus.state.bias_m < 0.0 and plus.slow_axial)
    minus = control.update_entry_anchor_bias(3.0, 0.0, control.EntryAnchorState())
    check("y_minus_positive_bias", minus.state.direction == 1 and minus.state.bias_m > 0.0 and minus.slow_axial)
    check("minimum_step_exceeds_extract_tolerance", control.MIN_BIAS_STEP_M > control.EXTRACT_IK_POSITION_TOLERANCE_M)
    check("bias_budget_reduced_to_0_30mm", control.MAX_ABS_BIAS_M == 0.00030)
    saturated = control.EntryAnchorState(direction=-1, bias_m=-control.MAX_ABS_BIAS_M)
    check("anti_windup", control.update_entry_anchor_bias(0.0, 20.0, saturated).bias_delta_m == 0.0)
    release = plus
    for _ in range(control.EXIT_DWELL_STEPS):
        release = control.update_entry_anchor_bias(0.0, 0.5, release.state)
    check("release_retains_bias", release.state.direction == 0 and math.isclose(release.state.bias_m, plus.state.bias_m, abs_tol=1e-12))
    check("entry_battery_pose_anchor", "self.step19_17_v7_entry_battery_y = float(battery_position[1])" in candidate_text)
    check("not_visual_reference_anchor", "self.old_extraction_reference_position[1])" not in candidate_text)
    check("reference_is_entry_plus_bias", "self.step19_17_v7_entry_battery_y + decision.state.bias_m" in candidate_text)
    check("slow_not_zero_axial", "base.OLD_EXTRACTION_UP_STEP = entry_control.ACTIVE_AXIAL_STEP_M" in candidate_text and "base.OLD_EXTRACTION_UP_STEP = 0.0" not in candidate_text)
    check("slow_axial_below_normal", 0.0 < control.ACTIVE_AXIAL_STEP_M < 0.00035)
    check("axial_restored_finally", "finally:" in candidate_text and "base.OLD_EXTRACTION_UP_STEP = original_axial_step" in candidate_text)
    check("extract_only_tolerance", 'if self.state == "extract_old" and "position_tolerance" in call_kwargs' in candidate_text)
    check("matrix_rows_3_4", "np.linalg.norm(force_matrix[3])" in candidate_text and "np.linalg.norm(force_matrix[4])" in candidate_text)
    check("malformed_fails_closed", "Malformed y-minus/y-plus guide-force observation" in candidate_text and "Invalid entry-anchor force observation" in candidate_text)
    check("no_true_control", "ACTUAL_BATTERY_BAY_POSITION" not in candidate_text and "battery_bay_clearance_yz" not in candidate_text)
    check("hard_safety_unchanged", "OLD_EXTRACTION_WALL_FORCE_MAX_SAFE = 5.0" in base_text and "OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE = 20.0" in base_text and "GUIDE_SOLVER_PENETRATION_MAX_SAFE = 0.00001" in base_text)
    check("no_attachment", "attachment=False" in candidate_text and "FixedJoint" not in candidate_text)
    diagnosis = json.loads((ROOT / "results/step_19_17_v6_probe_livelock_diagnosis_v2.json").read_text())
    check("v6_livelock_diagnosis_passed", diagnosis["passed"] is True)
    for name, minus_force, plus_force, state in (
        ("nan", math.nan, 0.0, control.EntryAnchorState()),
        ("negative", -1.0, 0.0, control.EntryAnchorState()),
        ("bad_direction", 0.0, 0.0, control.EntryAnchorState(direction=2)),
        ("bad_bias", 0.0, 0.0, control.EntryAnchorState(bias_m=0.001)),
    ):
        try:
            control.update_entry_anchor_bias(minus_force, plus_force, state)
            rejected = False
        except ValueError:
            rejected = True
        check(f"invalid_rejected:{name}", rejected)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v7_entry_anchor_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "hashes": {"helper": sha256(helper), "candidate": sha256(candidate), "base": sha256(base)},
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V7_ENTRY_ANCHOR_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
