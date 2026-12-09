#!/usr/bin/env python3
"""Read-only analysis of the accepted Step30.9-R2 development matrix."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9r2_development_protocol.json"
MATRIX = ROOT / "results/step_30_9r2_development_matrix.json"
OUTPUT = ROOT / "results/step_30_9r2_development_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite R2 development analysis")
    matrix_hash = sha256(MATRIX)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    rows = matrix["runs"]
    baseline = [r for r in rows if r["condition_class"] == "supported" and r["visual_method"] == "terminal_anchor_v9"]
    candidate = [r for r in rows if r["condition_class"] == "supported" and r["visual_method"] == "parent_preserving_r2"]
    probes = [r for r in rows if r["condition_class"] == "fallback_probe"]
    faults = [r for r in rows if r["condition_class"] == "fault"]
    successful_r2 = [r for r in rows if r["visual_method"] == "parent_preserving_r2" and r["result"] == "SUCCESS"]
    learned_supported = [r for r in candidate if r["arm"] == "learned"]
    contacts = [contact for run in successful_r2 for contact in run["contacts"]]
    checks = {
        "protocol_hash_matches": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "matrix_complete_18": matrix.get("complete") is True and len(rows) == 18,
        "all_case_ids_unique": len({r["case_id"] for r in rows}) == 18,
        "all_runner_contracts_valid": all(r["valid_run"] for r in rows),
        "unsafe_zero": all(r["safe"] for r in rows) and matrix["aggregate"]["unsafe_run_count"] == 0,
        "all_console_hashes_match": all(sha256(ROOT / r["console_log"]) == r["console_sha256"] for r in rows),
        "all_inference_hashes_match": all(sha256(ROOT / r["old_inference_path"]) == r["old_inference_sha256"] for r in rows),
        "candidate_analytic_4_of_4": sum(r["result"] == "SUCCESS" for r in candidate if r["arm"] == "analytic") == 4,
        "candidate_learned_4_of_4": sum(r["result"] == "SUCCESS" for r in learned_supported) == 4,
        "natural_fallback_observed": sum(r["visual_summary"]["r2_branch"] == "sole_anchor_rejection_recovered_by_r1" for r in candidate) == 2,
        "parent_preserved_observed": sum(r["visual_summary"]["r2_branch"] == "accepted_parent_preserved" for r in candidate) == 6,
        "controlled_fallback_2_of_2": len(probes) == 2 and all(r["result"] == "SUCCESS" and r["valid_run"] for r in probes),
        "faults_4_of_4": len(faults) == 4 and all(r["valid_run"] for r in faults),
        "physical_contact_nonregression": len(contacts) == 20 and all(min(c["left_normal_n"], c["right_normal_n"]) > 5.0 and abs(c["signed_total_aperture_gap_mm"]) <= 0.20 for c in contacts),
    }
    frozen_prior_unchanged = all(
        sha256(ROOT / row["path"]) == row["sha256"]
        for row in protocol["frozen_inputs"]
        if row["path"] in {
            "results/step_30_9_protocol.json",
            "results/step_30_9_sealed_matrix.json",
            "results/step_30_9r1_development_matrix.json",
        }
    )
    checks["prior_results_unchanged"] = frozen_prior_unchanged
    passed = all(checks.values())
    result = {
        "schema": "step_30_9r2_development_analysis_v1", "date": "2026-08-25",
        "classification": "accepted_development_not_independent_confirmation",
        "protocol_sha256": sha256(PROTOCOL), "matrix_sha256": matrix_hash,
        "matrix_modified": sha256(MATRIX) != matrix_hash,
        "checks": checks, "passed": passed,
        "aggregate": {
            "runs": len(rows), "valid_runs": sum(r["valid_run"] for r in rows),
            "safe_runs": sum(r["safe"] for r in rows),
            "baseline_success": sum(r["result"] == "SUCCESS" for r in baseline),
            "baseline_runs": len(baseline),
            "r2_analytic_success": sum(r["result"] == "SUCCESS" for r in candidate if r["arm"] == "analytic"),
            "r2_analytic_runs": 4,
            "r2_learned_success": sum(r["result"] == "SUCCESS" for r in learned_supported),
            "r2_learned_runs": 4,
            "parent_preserved_branches": sum(r["visual_summary"]["r2_branch"] == "accepted_parent_preserved" for r in candidate),
            "natural_fallback_branches": sum(r["visual_summary"]["r2_branch"] == "sole_anchor_rejection_recovered_by_r1" for r in candidate),
            "controlled_fallback_success": sum(r["result"] == "SUCCESS" for r in probes),
            "fault_fail_closed": sum(r["valid_run"] for r in faults),
        },
        "natural_recovery": {
            "condition_id": "negative_boundary_heavy",
            "baseline_result": next(r["result"] for r in baseline if r["condition_id"] == "negative_boundary_heavy"),
            "r2_analytic_result": next(r["result"] for r in candidate if r["condition_id"] == "negative_boundary_heavy" and r["arm"] == "analytic"),
            "r2_learned_result": next(r["result"] for r in candidate if r["condition_id"] == "negative_boundary_heavy" and r["arm"] == "learned"),
            "r2_branches": [r["visual_summary"]["r2_branch"] for r in candidate if r["condition_id"] == "negative_boundary_heavy"],
        },
        "physical_and_learning_range": {
            "minimum_two_sided_normal_force_n": min(min(c["left_normal_n"], c["right_normal_n"]) for c in contacts),
            "maximum_absolute_corrected_contact_gap_mm": max(abs(c["signed_total_aperture_gap_mm"]) for c in contacts),
            "maximum_axial_force_n": max(float(r["metrics"]["max_axial_force_n"]) for r in successful_r2),
            "maximum_lateral_force_n": max(float(r["metrics"]["max_lateral_force_n"]) for r in successful_r2),
            "minimum_new_clearance_mm": min(float(r["metrics"]["min_new_clearance_mm"]) for r in successful_r2),
            "maximum_grasp_slip_mm": max(float(r["metrics"]["max_grasp_slip_mm"]) for r in successful_r2),
            "learned_supported_authority_fraction_range": [min(float(r["policy_summary"]["learned_authority_fraction"]) for r in learned_supported), max(float(r["policy_summary"]["learned_authority_fraction"]) for r in learned_supported)],
        },
        "decision": {
            "r2_development_accepted": passed,
            "ready_to_freeze_independent_confirmation_protocol": passed,
            "independent_confirmation_executed": False,
            "user_gate_required_before_protocol_execution": True,
            "claim_boundary": "R2 has accepted development evidence only; it is not yet an independent full-system confirmation or Step30 completion.",
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_9R2_DEVELOPMENT_ANALYSIS: {'PASS' if passed else 'FAIL'} ({sum(checks.values())}/{len(checks)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
