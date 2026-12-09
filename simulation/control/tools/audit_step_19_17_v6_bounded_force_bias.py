#!/usr/bin/env python3
"""Unit and source audit for the Step19.17-v6 bounded force bias."""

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
import step_19_17_v6_bounded_force_bias_control as control  # noqa: E402


OUTPUT = ROOT / "results/step_19_17_v6_bounded_force_bias_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 force-bias audit")
    helper = ROOT / "tools/step_19_17_v6_bounded_force_bias_control.py"
    candidate = ROOT / "steps/step_19_17_v6_bounded_force_bias_reliability.py"
    base = ROOT / "pick_place_ik.py"
    helper_text = helper.read_text()
    candidate_text = candidate.read_text()
    base_text = base.read_text()
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("helper_syntax", ast.parse(helper_text) is not None)
    check("candidate_syntax", ast.parse(candidate_text) is not None)
    state = control.BoundedBiasState()
    neutral = control.update_bounded_force_bias(0.0, 0.0, state)
    check("neutral_holds_zero", neutral.state == state and not neutral.axial_paused)
    plus = control.update_bounded_force_bias(0.0, 3.0, state)
    check("y_plus_enters_negative", plus.state.direction == -1 and plus.state.bias_m < 0.0)
    check("active_contact_pauses_axial", plus.axial_paused)
    check("bias_step_above_extract_tolerance", abs(plus.bias_delta_m) > control.EXTRACT_IK_POSITION_TOLERANCE_M)
    retained = control.update_bounded_force_bias(0.0, 0.5, plus.state)
    check("low_force_retains_bias", math.isclose(retained.state.bias_m, plus.state.bias_m, abs_tol=1e-12))
    release = retained
    for _ in range(control.EXIT_DWELL_STEPS - 1):
        release = control.update_bounded_force_bias(0.0, 0.5, release.state)
    check("release_after_four_low_steps", release.state.direction == 0 and not release.axial_paused)
    check("released_bias_does_not_recenter", math.isclose(release.state.bias_m, plus.state.bias_m, abs_tol=1e-12))
    minus = control.update_bounded_force_bias(3.0, 0.0, control.BoundedBiasState())
    check("y_minus_enters_positive", minus.state.direction == 1 and minus.state.bias_m > 0.0)
    switch = control.update_bounded_force_bias(3.0, 0.0, plus.state)
    check("strong_opposite_switches_and_reverses_bias_delta", switch.state.direction == 1 and switch.bias_delta_m > 0.0)
    saturated = control.BoundedBiasState(direction=-1, bias_m=-control.MAX_ABS_BIAS_M)
    saturation_decision = control.update_bounded_force_bias(0.0, 20.0, saturated)
    check("negative_budget_anti_windup", saturation_decision.bias_delta_m == 0.0 and saturation_decision.state.bias_m == -control.MAX_ABS_BIAS_M)
    saturated_plus = control.BoundedBiasState(direction=1, bias_m=control.MAX_ABS_BIAS_M)
    saturation_plus_decision = control.update_bounded_force_bias(20.0, 0.0, saturated_plus)
    check("positive_budget_anti_windup", saturation_plus_decision.bias_delta_m == 0.0 and saturation_plus_decision.state.bias_m == control.MAX_ABS_BIAS_M)
    check("maximum_step_bounded", control.update_bounded_force_bias(0.0, 100.0, state).bias_delta_m == -control.MAX_BIAS_STEP_M)
    for name, minus_force, plus_force, invalid_state in (
        ("nan", math.nan, 0.0, state),
        ("inf", 0.0, math.inf, state),
        ("negative", -1.0, 0.0, state),
        ("bad_direction", 0.0, 0.0, control.BoundedBiasState(direction=2)),
        ("bad_counter", 0.0, 0.0, control.BoundedBiasState(below_exit_steps=-1)),
        ("bad_bias", 0.0, 0.0, control.BoundedBiasState(bias_m=0.001)),
    ):
        try:
            control.update_bounded_force_bias(minus_force, plus_force, invalid_state)
            rejected = False
        except ValueError:
            rejected = True
        check(f"invalid_rejected:{name}", rejected)
    check("frozen_reference_not_current_relative", "step19_17_v6_frozen_reference_y + decision.state.bias_m" in candidate_text)
    check("extract_only_tolerance_lowered", 'if self.state == "extract_old" and "position_tolerance" in call_kwargs' in candidate_text)
    check("new_tolerance_below_minimum_bias_step", control.EXTRACT_IK_POSITION_TOLERANCE_M < control.MIN_BIAS_STEP_M)
    check("axial_step_temporarily_zeroed", "base.OLD_EXTRACTION_UP_STEP = 0.0" in candidate_text and "base.OLD_EXTRACTION_UP_STEP = original_axial_step" in candidate_text)
    check("axial_step_restored_finally", "finally:" in candidate_text)
    check("matrix_rows_3_4_used", "np.linalg.norm(force_matrix[3])" in candidate_text and "np.linalg.norm(force_matrix[4])" in candidate_text)
    check("malformed_fails_closed", "Malformed y-minus/y-plus guide-force observation" in candidate_text and "Invalid bounded force-bias observation" in candidate_text)
    check("no_true_control", "ACTUAL_BATTERY_BAY_POSITION" not in candidate_text and "battery_bay_clearance_yz" not in candidate_text)
    check("hard_safety_unchanged", "OLD_EXTRACTION_WALL_FORCE_MAX_SAFE = 5.0" in base_text and "OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE = 20.0" in base_text and "GUIDE_SOLVER_PENETRATION_MAX_SAFE = 0.00001" in base_text)
    check("no_attachment", "attachment=False" in candidate_text and "FixedJoint" not in candidate_text)
    cause = json.loads((ROOT / "results/step_19_17_v6_ik_tolerance_cause.json").read_text())
    check("cause_analysis_passed", cause["passed"] is True)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v6_bounded_force_bias_audit_v1",
        "date": "2026-08-25",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "hashes": {"helper": sha256(helper), "candidate": sha256(candidate), "base": sha256(base)},
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_BOUNDED_FORCE_BIAS_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
