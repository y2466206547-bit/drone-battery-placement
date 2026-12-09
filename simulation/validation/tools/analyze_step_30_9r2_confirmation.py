#!/usr/bin/env python3
"""Read-only final analysis of the independent Step30.9-R2 confirmation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9r2_confirmation_protocol_v2.json"
MATRIX = ROOT / "results/step_30_9r2_confirmation_matrix.json"
OUTPUT = ROOT / "results/step_30_9r2_confirmation_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite R2 confirmation analysis")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    matrix_hash = sha256(MATRIX)
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    rows = matrix["runs"]
    baseline = [r for r in rows if r["condition_class"] == "supported" and r["visual_method"] == "terminal_anchor_v9"]
    candidate = [r for r in rows if r["condition_class"] == "supported" and r["visual_method"] == "parent_preserving_r2"]
    analytic = [r for r in candidate if r["arm"] == "analytic"]
    learned = [r for r in candidate if r["arm"] == "learned"]
    probes = [r for r in rows if r["condition_class"] == "fallback_probe"]
    faults = [r for r in rows if r["condition_class"] == "fault"]
    successful_r2 = [r for r in rows if r["visual_method"] == "parent_preserving_r2" and r["result"] == "SUCCESS"]
    contacts = [contact for run in successful_r2 for contact in run["contacts"]]
    parent_count = sum(r["visual_summary"]["r2_branch"] == "accepted_parent_preserved" for r in candidate)
    fallback_count = sum(r["visual_summary"]["r2_branch"] == "sole_anchor_rejection_recovered_by_r1" for r in candidate)
    checks = {
        "protocol_hash_matches": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "matrix_complete_30": matrix.get("complete") is True and len(rows) == 30,
        "all_case_ids_unique": len({r["case_id"] for r in rows}) == 30,
        "all_runner_contracts_valid": all(r["valid_run"] for r in rows),
        "unsafe_zero": all(r["safe"] for r in rows) and matrix["aggregate"]["unsafe_run_count"] == 0,
        "all_console_hashes_match": all(sha256(ROOT / r["console_log"]) == r["console_sha256"] for r in rows),
        "all_inference_hashes_match": all(sha256(ROOT / r["old_inference_path"]) == r["old_inference_sha256"] for r in rows),
        "candidate_analytic_8_of_8": len(analytic) == 8 and all(r["result"] == "SUCCESS" for r in analytic),
        "candidate_learned_8_of_8": len(learned) == 8 and all(r["result"] == "SUCCESS" for r in learned),
        "natural_fallback_observed": fallback_count > 0,
        "parent_preserved_observed": parent_count > 0,
        "controlled_fallback_2_of_2": len(probes) == 2 and all(r["result"] == "SUCCESS" and r["valid_run"] for r in probes),
        "faults_4_of_4": len(faults) == 4 and all(r["valid_run"] for r in faults),
        "physical_contact_nonregression": len(contacts) == 36 and all(min(c["left_normal_n"], c["right_normal_n"]) > 5.0 and abs(c["signed_total_aperture_gap_mm"]) <= 0.20 for c in contacts),
    }
    prior_names = {
        "results/step_30_9_sealed_matrix.json",
        "results/step_30_9r1_development_matrix.json",
        "results/step_30_9r2_development_protocol.json",
        "results/step_30_9r2_development_matrix.json",
        "results/step_30_9r2_development_analysis.json",
    }
    checks["prior_results_unchanged"] = all(
        sha256(ROOT / row["path"]) == row["sha256"]
        for row in protocol["frozen_inputs"] if row["path"] in prior_names
    )
    passed = all(checks.values())
    recovered_conditions = []
    for base_row in baseline:
        paired = [r for r in candidate if r["condition_id"] == base_row["condition_id"]]
        if base_row["result"] != "SUCCESS" and all(r["result"] == "SUCCESS" for r in paired):
            recovered_conditions.append({
                "condition_id": base_row["condition_id"], "baseline_result": base_row["result"],
                "candidate_results": {r["arm"]: r["result"] for r in paired},
                "candidate_branches": {r["arm"]: r["visual_summary"]["r2_branch"] for r in paired},
            })
    result = {
        "schema": "step_30_9r2_confirmation_analysis_v1", "date": "2026-08-25",
        "classification": "independent_confirmation_accepted" if passed else "independent_confirmation_negative",
        "protocol_sha256": sha256(PROTOCOL), "matrix_sha256": matrix_hash,
        "matrix_modified": sha256(MATRIX) != matrix_hash,
        "checks": checks, "passed": passed,
        "aggregate": {
            "runs": len(rows), "valid_runs": sum(r["valid_run"] for r in rows),
            "safe_runs": sum(r["safe"] for r in rows),
            "baseline_success": sum(r["result"] == "SUCCESS" for r in baseline), "baseline_runs": len(baseline),
            "r2_analytic_success": sum(r["result"] == "SUCCESS" for r in analytic), "r2_analytic_runs": len(analytic),
            "r2_learned_success": sum(r["result"] == "SUCCESS" for r in learned), "r2_learned_runs": len(learned),
            "parent_preserved_branches": parent_count, "natural_fallback_branches": fallback_count,
            "controlled_fallback_success": sum(r["result"] == "SUCCESS" for r in probes),
            "fault_fail_closed": sum(r["valid_run"] for r in faults),
        },
        "natural_recoveries": recovered_conditions,
        "physical_and_learning_range": {
            "minimum_two_sided_normal_force_n": min(min(c["left_normal_n"], c["right_normal_n"]) for c in contacts) if contacts else None,
            "maximum_absolute_corrected_contact_gap_mm": max(abs(c["signed_total_aperture_gap_mm"]) for c in contacts) if contacts else None,
            "maximum_axial_force_n": max(float(r["metrics"]["max_axial_force_n"]) for r in successful_r2) if successful_r2 else None,
            "maximum_lateral_force_n": max(float(r["metrics"]["max_lateral_force_n"]) for r in successful_r2) if successful_r2 else None,
            "minimum_new_clearance_mm": min(float(r["metrics"]["min_new_clearance_mm"]) for r in successful_r2) if successful_r2 else None,
            "maximum_grasp_slip_mm": max(float(r["metrics"]["max_grasp_slip_mm"]) for r in successful_r2) if successful_r2 else None,
            "learned_authority_fraction_range": [min(float(r["policy_summary"]["learned_authority_fraction"]) for r in learned), max(float(r["policy_summary"]["learned_authority_fraction"]) for r in learned)] if learned else None,
        },
        "decision": {
            "r2_independent_confirmation_accepted": passed,
            "step30_9_machine_evidence_complete": passed,
            "step30_simulation_core_complete": passed,
            "user_final_review_required_before_next_project_step": True,
            "claim_boundary": "Simulation evidence only; no real-robot generalization, lifecycle deployment, or physical-system success is claimed.",
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_9R2_CONFIRMATION_ANALYSIS: {'PASS' if passed else 'FAIL'} ({sum(checks.values())}/{len(checks)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
