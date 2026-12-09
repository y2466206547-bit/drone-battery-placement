#!/usr/bin/env python3
"""Controlled logic probes and static audit for Step19.17-v5."""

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
import step_19_17_v5_hysteresis_force_control as control  # noqa: E402


OUTPUT = ROOT / "results/step_19_17_v5_hysteresis_control_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_sequence(values: list[tuple[float, float]]) -> list[dict]:
    state = control.HysteresisState()
    rows = []
    for index, (minus, plus) in enumerate(values):
        decision = control.update_hysteretic_unload(minus, plus, state)
        state = decision.state
        rows.append({
            "index": index,
            "y_minus_force_n": minus,
            "y_plus_force_n": plus,
            "direction": state.direction,
            "label": decision.label,
            "below_exit_steps": state.below_exit_steps,
        })
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v5 hysteresis audit")
    helper = ROOT / "tools/step_19_17_v5_hysteresis_force_control.py"
    candidate = ROOT / "steps/step_19_17_v5_hysteretic_side_force_reliability.py"
    base = ROOT / "pick_place_ik.py"
    helper_text = helper.read_text()
    candidate_text = candidate.read_text()
    base_text = base.read_text()
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append({"name": name, "passed": bool(value)})

    check("helper_syntax", ast.parse(helper_text) is not None)
    check("candidate_syntax", ast.parse(candidate_text) is not None)
    neutral = run_sequence([(0.0, 0.0), (1.9, 0.0), (3.0, 2.7)])
    check("neutral_and_below_enter_hold", all(row["direction"] == 0 for row in neutral))

    minus_dip = run_sequence([(3.0, 0.1)] + [(1.8, 0.1)] * 5 + [(3.1, 0.1)])
    check("y_minus_enters_positive", minus_dip[0]["direction"] == 1)
    check("brief_above_exit_dip_stays_latched", all(row["direction"] == 1 for row in minus_dip))
    check("above_exit_resets_counter", minus_dip[-1]["below_exit_steps"] == 0)

    release_minus = run_sequence([(3.0, 0.1)] + [(0.5, 0.1)] * control.EXIT_DWELL_STEPS)
    check("minus_release_delayed_for_seven", all(row["direction"] == 1 for row in release_minus[:-1]))
    check("minus_release_exactly_at_eight", release_minus[-1]["direction"] == 0)

    release_plus = run_sequence([(0.1, 3.0)] + [(0.1, 0.5)] * control.EXIT_DWELL_STEPS)
    check("y_plus_enters_negative", release_plus[0]["direction"] == -1)
    check("plus_release_delayed_for_seven", all(row["direction"] == -1 for row in release_plus[:-1]))
    check("plus_release_exactly_at_eight", release_plus[-1]["direction"] == 0)

    switch = run_sequence([(3.0, 0.1), (0.1, 3.0), (3.0, 0.1)])
    check("strong_opposite_switches_immediately", [row["direction"] for row in switch] == [1, -1, 1])
    boundary = control.update_hysteretic_unload(2.0, 1.5, control.HysteresisState())
    check("enter_and_deadband_boundaries_are_inclusive", boundary.state.direction == 1)
    check("offset_signs_are_symmetric", math.isclose(control.REFERENCE_OFFSET_M, 0.00050))

    invalid_cases = [
        ("nan", math.nan, 0.0, control.HysteresisState()),
        ("inf", 0.0, math.inf, control.HysteresisState()),
        ("negative", -1.0, 0.0, control.HysteresisState()),
        ("bad_direction", 0.0, 0.0, control.HysteresisState(direction=2)),
        ("bad_counter", 0.0, 0.0, control.HysteresisState(below_exit_steps=-1)),
    ]
    for name, minus, plus, state in invalid_cases:
        try:
            control.update_hysteretic_unload(minus, plus, state)
            rejected = False
        except ValueError:
            rejected = True
        check(f"invalid_rejected:{name}", rejected)

    check("guide_order_y_minus_then_y_plus", '"/World/BatteryBay/YMinusGuide",\n    "/World/BatteryBay/YPlusGuide"' in base_text)
    check("matrix_rows_3_4_used", "np.linalg.norm(force_matrix[3])" in candidate_text and "np.linalg.norm(force_matrix[4])" in candidate_text)
    check("away_from_y_minus_is_positive", '"away_from_y_minus", REFERENCE_OFFSET_M' in helper_text)
    check("away_from_y_plus_is_negative", '"away_from_y_plus", -REFERENCE_OFFSET_M' in helper_text)
    check("malformed_fails_closed", "Malformed y-minus/y-plus guide-force observation" in candidate_text and "Invalid hysteretic guide-force observation" in candidate_text)
    check("no_true_bay_pose_new_authority", "ACTUAL_BATTERY_BAY_POSITION" not in candidate_text and "battery_bay_clearance_yz" not in candidate_text)
    check("full_guide_response_bounded", "LOAD_TRANSFER_OVERLAP_M = 0.200" in candidate_text and "LOAD_TRANSFER_SUPPORT_FORCE_N = 18.0" in candidate_text)
    check("baseline_hard_safety_unchanged", "OLD_EXTRACTION_WALL_FORCE_MAX_SAFE = 5.0" in base_text and "OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE = 20.0" in base_text and "GUIDE_SOLVER_PENETRATION_MAX_SAFE = 0.00001" in base_text)
    check("no_attachment", "attachment=False" in candidate_text and "FixedJoint" not in candidate_text)

    passed = all(row["passed"] for row in checks)
    result = {
        "schema": "step_19_17_v5_hysteresis_control_audit_v1",
        "date": "2026-08-25",
        "probe_scope": "controlled pure-logic dual-sign sequences; not full-Isaac physical sign evidence",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "sequences": {
            "neutral": neutral,
            "y_minus_brief_dip": minus_dip,
            "y_minus_delayed_release": release_minus,
            "y_plus_delayed_release": release_plus,
            "immediate_opposite_switch": switch,
        },
        "hashes": {"helper": sha256(helper), "candidate": sha256(candidate), "base": sha256(base)},
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V5_HYSTERESIS_CONTROL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
