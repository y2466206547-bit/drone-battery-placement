#!/usr/bin/env python3
"""Static and unit audit of Step19.17-v4 directional side-force control."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path: sys.path.insert(0, str(ROOT / "tools"))
import step_19_17_v4_directional_force_control as control  # noqa: E402


OUTPUT = ROOT / "results/step_19_17_v4_directional_control_audit.json"


def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite Step19.17-v4 directional audit")
    helper = ROOT / "tools/step_19_17_v4_directional_force_control.py"; candidate = ROOT / "steps/step_19_17_v4_signed_side_force_reliability.py"; base = ROOT / "pick_place_ik.py"
    helper_text = helper.read_text(); candidate_text = candidate.read_text(); base_text = base.read_text(); checks = []
    def check(name: str, value: bool) -> None: checks.append({"name": name, "passed": bool(value)})
    check("helper_syntax", ast.parse(helper_text) is not None); check("candidate_syntax", ast.parse(candidate_text) is not None)
    cases = [
        ("no_contact", 0.0, 0.0, 0, 0.0), ("balanced_contact", 3.0, 2.7, 0, 0.0),
        ("y_minus_dominant", 3.0, 0.2, 1, 0.00050), ("y_plus_dominant", 0.2, 3.0, -1, -0.00050),
        ("activation_boundary", 2.0, 0.0, 1, 0.00050), ("deadband_boundary", 2.5, 2.0, 1, 0.00050),
    ]
    outcomes = []
    for name, minus, plus, direction, offset in cases:
        decision = control.decide_directional_unload(minus, plus); ok = decision.direction == direction and math.isclose(decision.target_offset_m, offset, abs_tol=1e-12); check(f"synthetic:{name}", ok); outcomes.append({"case": name, "decision": decision.__dict__, "passed": ok})
    for name, minus, plus in (("nan", math.nan, 0.0), ("inf", math.inf, 0.0), ("negative", -1.0, 0.0)):
        try: control.decide_directional_unload(minus, plus); rejected = False
        except ValueError: rejected = True
        check(f"invalid_rejected:{name}", rejected)
    check("guide_order_y_minus_then_y_plus", '"/World/BatteryBay/YMinusGuide",\n    "/World/BatteryBay/YPlusGuide"' in base_text)
    check("matrix_rows_3_4_used", "np.linalg.norm(force_matrix[3])" in candidate_text and "np.linalg.norm(force_matrix[4])" in candidate_text)
    check("away_from_y_minus_is_positive", 'DirectionalForceDecision(1, "away_from_y_minus"' in helper_text)
    check("away_from_y_plus_is_negative", 'DirectionalForceDecision(-1, "away_from_y_plus"' in helper_text)
    check("malformed_fails_closed", "Malformed y-minus/y-plus guide-force observation" in candidate_text and "Invalid directional guide-force observation" in candidate_text)
    check("no_true_bay_pose_new_authority", "ACTUAL_BATTERY_BAY_POSITION" not in candidate_text and "battery_bay_clearance_yz" not in candidate_text)
    check("baseline_hard_safety_unchanged", "OLD_EXTRACTION_WALL_FORCE_MAX_SAFE = 5.0" in base_text and "GUIDE_SOLVER_PENETRATION_MAX_SAFE = 0.00001" in base_text and "OLD_EXTRACTION_SUPPORT_FORCE_MAX_SAFE = 20.0" in base_text)
    check("no_attachment", "attachment=False" in candidate_text and "FixedJoint" not in candidate_text)
    passed = all(r["passed"] for r in checks); result = {"schema": "step_19_17_v4_directional_control_audit_v1", "date": "2026-08-25", "passed": passed, "passed_count": sum(r["passed"] for r in checks), "check_count": len(checks), "synthetic_cases": outcomes, "hashes": {"helper": sha256(helper), "candidate": sha256(candidate), "base": sha256(base)}, "checks": checks}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); print(f"STEP_19_17_V4_DIRECTIONAL_CONTROL_AUDIT: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})"); return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
