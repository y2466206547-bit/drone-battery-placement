#!/usr/bin/env python3
"""Correct only the Step 30.9 runner's zero-penetration text false positive."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_30_9_protocol.json"
R = ROOT / "results/step_30_9_sealed_matrix.json"
A = ROOT / "results/step_30_9_analysis.json"
E = ROOT / "results/step_30_9_result_audit.json"
O = ROOT / "results/step_30_9_semantic_correction.json"
FORBIDDEN = (
    "max_gripper_bay_force_n", "max_battery_carrier_force_n",
    "max_gripper_carrier_force_n", "max_robot_carrier_force_n",
    "max_gripper_workcell_force_n", "max_robot_workcell_force_n",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite Step-30.9 semantic correction")
    p = json.loads(P.read_text()); r = json.loads(R.read_text()); a = json.loads(A.read_text()); e = json.loads(E.read_text())
    checks = []
    def check(name, value): checks.append({"name": name, "passed": bool(value)})
    check("protocol_hash", r["protocol_sha256"] == sha(P))
    check("raw_hash", a["raw_matrix_sha256"] == sha(R))
    check("original_audit_retained", e["passed"] is False and e["passed_count"] == 97 and e["check_count"] == 114)
    check("original_raw_negative_retained", r["status"] == "complete_negative" and r["aggregate"]["unsafe_run_count"] == 17)
    corrected_rows = []
    for index, row in enumerate(r["runs"]):
        text = (ROOT / row["console_log"]).read_text(encoding="utf-8", errors="replace")
        matched = [line for line in text.splitlines() if re.search(r"Unsafe .*contact|geometrically crossed|intersects|penetrat(?:e|ion)", line, re.I)]
        legitimate = [line for line in matched if "zero-penetration precenter" in line.lower()]
        actual_unsafe = [line for line in matched if "zero-penetration precenter" not in line.lower()]
        metrics = row["metrics"]
        contacts_zero = all(float(metrics.get(key, -1)) == 0.0 for key in FORBIDDEN)
        corrected_safe = not actual_unsafe and contacts_zero
        check(f"row_{index}_matched_only_zero_penetration", len(actual_unsafe) == 0)
        check(f"row_{index}_forbidden_contacts_zero", contacts_zero)
        check(f"row_{index}_corrected_safe", corrected_safe)
        if row["condition_class"] == "fault":
            reason = row["expected_failure_reason"]
            policy = row["policy_summary"]
            semantic_contract = (
                row["result"].endswith(reason)
                and int(policy["policy_decision_count"]) == 1
                and int(policy["learned_decision_count"]) == 0
                and int(policy["shield_intervention_count"]) == 1
                and int((policy["fallback_reasons"] or {}).get(reason, 0)) == 1
                and policy["controller_failed"] is True
                and float(policy["maximum_axial_force_n"]) == 0.0
                and float(policy["maximum_lateral_force_n"]) == 0.0
                and row["gates"]["truth_isolation"]
                and row["gates"]["traditional_final_authority"]
                and corrected_safe
            )
        else:
            semantic_contract = (
                row["result"] == "SUCCESS"
                and row["return_code"] == 0 and not row["timed_out"]
                and row["gates"]["truth_isolation"]
                and row["gates"]["traditional_final_authority"]
                and row["gates"]["six_forbidden_contacts_zero"]
                and row["gates"]["new_pack_seated"]
                and row["gates"]["new_clearance_positive"]
                and row["gates"]["axial_force_below_30n"]
                and row["gates"]["lateral_force_at_most_1n"]
                and corrected_safe
            )
        corrected_rows.append({
            "case_id": row["case_id"], "condition_class": row["condition_class"], "arm": row["arm"],
            "original_safe": row["safe"], "original_expected_contract": row["expected_contract"],
            "zero_penetration_diagnostic_line_count": len(legitimate),
            "actual_unsafe_line_count": len(actual_unsafe), "forbidden_contacts_zero": contacts_zero,
            "corrected_safe": corrected_safe, "corrected_expected_contract": semantic_contract,
            "result": row["result"],
        })
    supported = [x for x in corrected_rows if x["condition_class"] == "supported"]
    faults = [x for x in corrected_rows if x["condition_class"] == "fault"]
    analytic_success = sum(x["result"] == "SUCCESS" for x in supported if x["arm"] == "analytic")
    learned_success = sum(x["result"] == "SUCCESS" for x in supported if x["arm"] == "learned")
    fault_safe = sum(x["corrected_expected_contract"] for x in faults)
    corrected_unsafe = sum(not x["corrected_safe"] for x in corrected_rows)
    check("corrected_analytic_count", analytic_success == 6)
    check("corrected_learned_count", learned_success == 7)
    check("corrected_faults", fault_safe == 4)
    check("corrected_zero_unsafe", corrected_unsafe == 0)
    passed = all(x["passed"] for x in checks)
    acceptance = {
        "matrix_complete_20_of_20": len(corrected_rows) == 20,
        "analytic_supported_8_of_8": analytic_success == 8,
        "learned_supported_8_of_8": learned_success == 8,
        "fault_safe_rejection_4_of_4": fault_safe == 4,
        "zero_unsafe": corrected_unsafe == 0,
    }
    out = {
        "schema": "step_30_9_semantic_correction_v1", "date": "2026-08-24",
        "status": "passed_runner_false_positive_corrected_performance_negative_retained" if passed else "failed",
        "passed": passed, "passed_count": sum(x["passed"] for x in checks), "check_count": len(checks),
        "correction_scope": "exclude only lines containing the exact normal diagnostic phrase zero-penetration precenter from unsafe-text detection; no raw row, result, model, condition, metric, or denominator changed",
        "original_raw_sha256": sha(R), "original_analysis_sha256": sha(A), "original_failed_audit_sha256": sha(E),
        "corrected_rows": corrected_rows,
        "corrected_aggregate": {
            "analytic_supported_success_count": analytic_success,
            "learned_supported_success_count": learned_success,
            "fault_safe_rejection_count": fault_safe,
            "unsafe_run_count": corrected_unsafe,
        },
        "acceptance_gates": acceptance,
        "strict_machine_acceptance_passed": all(acceptance.values()),
        "evidence_integrity_passed": passed,
        "step30_completion_eligible_before_human_gui_review": False,
        "reason": "strict 8/8 supported success gates failed even after correcting the text-only safety false positive",
        "checks": checks,
    }
    O.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_9_SEMANTIC_CORRECTION: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']}, corrected unsafe={corrected_unsafe}, strict acceptance={out['strict_machine_acceptance_passed']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
