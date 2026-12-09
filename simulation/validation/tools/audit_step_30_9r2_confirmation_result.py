#!/usr/bin/env python3
"""Independent integrity and semantic audit of the sealed R2 confirmation result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9r2_confirmation_protocol_v2.json"
AUDIT = ROOT / "results/step_30_9r2_confirmation_protocol_audit_v2.json"
MATRIX = ROOT / "results/step_30_9r2_confirmation_matrix.json"
ANALYSIS = ROOT / "results/step_30_9r2_confirmation_analysis.json"
OUTPUT = ROOT / "results/step_30_9r2_confirmation_result_audit_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite R2 confirmation result audit")
    protocol = json.loads(PROTOCOL.read_text())
    protocol_audit = json.loads(AUDIT.read_text())
    matrix = json.loads(MATRIX.read_text())
    analysis = json.loads(ANALYSIS.read_text())
    rows = matrix["runs"]
    candidate = [r for r in rows if r["condition_class"] == "supported" and r["visual_method"] == "parent_preserving_r2"]
    analytic = [r for r in candidate if r["arm"] == "analytic"]
    learned = [r for r in candidate if r["arm"] == "learned"]
    faults = [r for r in rows if r["condition_class"] == "fault"]
    probes = [r for r in rows if r["condition_class"] == "fallback_probe"]
    failed_or_invalid = [r for r in rows if r["result"] != "SUCCESS" or not r["valid_run"] or not r["safe"]]
    checks = {
        "protocol_audit_passed_before_execution": protocol_audit["passed"] is True,
        "protocol_hash_chain": protocol_audit["protocol_sha256"] == sha256(PROTOCOL) == matrix["protocol_sha256"] == analysis["protocol_sha256"],
        "matrix_complete_once": matrix["complete"] is True and len(rows) == protocol["planned_run_count"] == 30,
        "matrix_is_negative": matrix["accepted"] is False and matrix["status"] == "complete_negative",
        "analysis_is_negative": analysis["passed"] is False and analysis["classification"] == "independent_confirmation_negative",
        "case_ids_unique": len({r["case_id"] for r in rows}) == 30,
        "console_hashes": all(sha256(ROOT / r["console_log"]) == r["console_sha256"] for r in rows),
        "inference_hashes": all(sha256(ROOT / r["old_inference_path"]) == r["old_inference_sha256"] for r in rows),
        "candidate_analytic_6_of_8": len(analytic) == 8 and sum(r["result"] == "SUCCESS" for r in analytic) == 6,
        "candidate_learned_success_8_of_8": len(learned) == 8 and sum(r["result"] == "SUCCESS" for r in learned) == 8,
        "candidate_learned_contract_valid_7_of_8": sum(r["valid_run"] for r in learned) == 7,
        "natural_fallback_pair_success": sum(r["visual_summary"]["r2_branch"] == "sole_anchor_rejection_recovered_by_r1" and r["valid_run"] for r in candidate) == 2,
        "controlled_fallback_2_of_2": len(probes) == 2 and all(r["valid_run"] and r["safe"] for r in probes),
        "faults_4_of_4": len(faults) == 4 and all(r["valid_run"] and r["safe"] for r in faults),
        "unsafe_count_2": sum(not r["safe"] for r in rows) == matrix["aggregate"]["unsafe_run_count"] == 2,
        "failure_or_expected_rejection_rows_retained": len(failed_or_invalid) == 10,
        "prior_frozen_inputs_unchanged": all(sha256(ROOT / r["path"]) == r["sha256"] for r in protocol["frozen_inputs"]),
    }
    integrity_passed = all(checks.values())
    payload = {
        "schema": "step_30_9r2_confirmation_result_audit_v2", "date": "2026-08-25",
        "supersedes_audit": {
            "path": "results/step_30_9r2_confirmation_result_audit.json",
            "reason": "v1 expected nine non-success/invalid/unsafe rows but omitted that all four expected fail-closed fault rows are also non-success results",
        },
        "integrity_passed": integrity_passed,
        "scientific_acceptance_passed": False,
        "classification": "complete_immutable_negative_confirmation",
        "checks": checks, "passed_count": sum(checks.values()), "check_count": len(checks),
        "hashes": {"protocol": sha256(PROTOCOL), "matrix": sha256(MATRIX), "analysis": sha256(ANALYSIS)},
        "failure_boundary": {
            "r2_visual_fallback_mechanism_supported": True,
            "full_system_nonregression_supported": False,
            "old_battery_physical_boundary_requires_separate_step19_work": True,
            "same_confirmation_data_reuse_for_acceptance_forbidden": True,
        },
        "failed_or_invalid_case_ids": [r["case_id"] for r in failed_or_invalid],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_30_9R2_CONFIRMATION_RESULT_AUDIT: {'PASS' if integrity_passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']}); SCIENTIFIC_RESULT=NEGATIVE")
    return 0 if integrity_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
