#!/usr/bin/env python3
"""Independently audit Step 30.7 composite evidence and immutable sources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_PATH = ROOT / "results/step_30_7_composite_evidence.json"
OUTPUT = ROOT / "results/step_30_7_closeout_audit.json"
PLOT = ROOT / "results/step_30_7_composite_comparison.png"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.7 closeout audit")
    evidence = load(EVIDENCE_PATH)
    checks: list[dict] = []

    def require(name: str, condition: bool) -> None:
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    require("schema", evidence["schema"] == "step_30_7_composite_evidence_v1")
    require("status_pending_user_review", evidence["status"] == "complete_development_integration_pending_user_review")
    require("negative_evidence_preserved", evidence["negative_evidence_preserved"] is True)
    require("sealed_not_used_for_tuning", evidence["step30_6_shared_sealed_used_for_tuning"] is False)
    require("no_video", evidence["video_created"] is False)
    require("next_stop_30_8", evidence["next_stop"] == "user_review_before_step_30_8")

    for name, source in evidence["source_files"].items():
        path = ROOT / source["path"]
        require(f"{name}_exists", path.is_file())
        require(f"{name}_sha256", sha256(path) == source["sha256"])
    require("v8_original_negative", evidence["source_files"]["v8_result"]["original_status"] == "complete_negative")
    require("v8_not_relabelled_accepted", evidence["source_files"]["v8_result"]["accepted"] is False)
    require("v9_original_accepted", evidence["source_files"]["v9_result"]["accepted"] is True)
    require("fault_audit_passed", evidence["source_files"]["v8_fault_semantic_audit"]["passed"] is True)

    bounded = evidence["bounded_remediation"]
    require("old_visual_limit_0p50", bounded["old_raw_y_limit_mm"] == 0.50)
    require("new_visual_limit_0p75", bounded["new_raw_y_limit_mm"] == 0.75)
    require("component_safety_limit_unchanged", bounded["unchanged_final_visual_component_limit_mm"] == 1.50)
    require("norm_safety_limit_unchanged", bounded["unchanged_final_visual_norm_limit_mm"] == 2.00)
    require("other_contracts_unchanged", bounded["physical_safety_model_action_and_policy_contracts_unchanged"] is True)

    supported = evidence["supported_runs"]
    faults = evidence["fault_runs"]
    require("eight_supported_runs", len(supported) == 8)
    require("four_fault_runs", len(faults) == 4)
    require("four_supported_conditions", len({row["condition_id"] for row in supported}) == 4)
    require("paired_arms_each_condition", all({row["arm"] for row in supported if row["condition_id"] == condition} == {"analytic", "learned"} for condition in {row["condition_id"] for row in supported}))
    require("supported_all_success", all(row["result"] == "SUCCESS" for row in supported))
    require("supported_all_contract", all(row["expected_contract"] for row in supported))
    require("supported_all_safe", all(row["safe"] for row in supported))
    require("supported_all_truth_isolated", all(row["truth_isolated"] for row in supported))
    require("supported_forbidden_contacts_zero", all(row["six_forbidden_contacts_zero"] for row in supported))
    require("supported_all_seated", all(row["new_pack_seated"] for row in supported))
    require("supported_clearance_positive", all(row["minimum_new_clearance_mm"] > 0 for row in supported))
    require("supported_axial_below_30n", all(row["maximum_axial_force_n"] < 30.0 for row in supported))
    require("supported_lateral_at_most_1n", all(row["maximum_lateral_force_n"] <= 1.0 for row in supported))
    learned = [row for row in supported if row["arm"] == "learned"]
    require("four_learned_runs", len(learned) == 4)
    require("learned_authority_each_at_least_0p80", all(row["learned_authority_fraction"] >= 0.80 for row in learned))
    require("learned_decisions_accounted", all(row["learned_decision_count"] <= row["policy_decision_count"] for row in learned))

    require("four_distinct_faults", len({row["injected_fault"] for row in faults}) == 4)
    require("faults_all_semantic_contract", all(row["semantic_contract_passed"] for row in faults))
    require("faults_all_safe", all(row["safe"] for row in faults))
    require("faults_all_truth_isolated", all(row["truth_isolated"] for row in faults))
    require("faults_one_decision", all(row["policy_decision_count"] == 1 for row in faults))
    require("faults_zero_learned_authority", all(row["learned_decision_count"] == 0 for row in faults))
    require("faults_one_shield_intervention", all(row["shield_intervention_count"] == 1 for row in faults))
    require("faults_precontact_zero_force", all(row["zero_force_before_contact"] for row in faults))
    require("fault_return_code_anomaly_preserved", all(row["process_return_code"] == 0 and row["process_return_code_anomaly_preserved"] for row in faults))

    aggregate = evidence["accepted_composite"]
    require("aggregate_12_cases", aggregate["logical_case_count"] == 12)
    require("aggregate_8_of_8_supported", aggregate["supported_success_count"] == 8)
    require("aggregate_4_of_4_faults", aggregate["fault_safe_rejection_count"] == 4)
    require("aggregate_zero_unsafe", aggregate["unsafe_run_count"] == 0)
    require("aggregate_min_authority_consistent", aggregate["minimum_learned_authority_fraction"] == min(row["learned_authority_fraction"] for row in learned))
    require("aggregate_max_force_consistent", aggregate["maximum_learned_axial_force_n"] == max(row["maximum_axial_force_n"] for row in learned))
    require("aggregate_min_clearance_consistent", aggregate["minimum_learned_clearance_mm"] == min(row["minimum_new_clearance_mm"] for row in learned))

    paired = evidence["paired_descriptive_analysis"]
    require("four_pairs", paired["pair_count"] == 4 and len(paired["pairs"]) == 4)
    require("all_four_learned_slower", paired["learned_slower_pair_count"] == 4 and all(row["learned_minus_analytic_decisions"] > 0 for row in paired["pairs"]))
    require("descriptive_only_boundary", "descriptive only" in paired["inference_boundary"])
    require("chronology_14_physical_runs", evidence["development_chronology"]["total_physical_runs_v8_plus_v9"] == 14)
    require("composite_not_sealed_matrix", evidence["development_chronology"]["composite_is_not_a_single_frozen_sealed_matrix"] is True)
    require("acceptance_passed", evidence["step30_7_acceptance"]["passed"] is True)
    require("plot_png_exists", PLOT.is_file() and PLOT.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")

    output = {
        "schema": "step_30_7_closeout_audit_v1",
        "date": "2026-08-23",
        "passed": all(row["passed"] for row in checks),
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "evidence_path": EVIDENCE_PATH.relative_to(ROOT).as_posix(),
        "evidence_sha256": sha256(EVIDENCE_PATH),
        "plot_path": PLOT.relative_to(ROOT).as_posix(),
        "plot_sha256": sha256(PLOT),
        "claim_boundary": evidence["claim_boundary"],
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_7_CLOSEOUT_AUDIT: PASS ({output['passed_count']}/{output['check_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
