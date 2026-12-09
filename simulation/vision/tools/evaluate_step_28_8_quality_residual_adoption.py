#!/usr/bin/env python3
"""Freeze the Step-28.8 adoption decision from wider paired evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_8_quality_residual_adoption_evidence.json"


def load(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite adoption evidence: {OUTPUT}")
    protocol = load("results/step_28_8_quality_residual_wider_adoption_protocol.json")
    audit = load("results/step_28_8_quality_residual_wider_adoption_protocol_audit.json")
    validation = load("results/step_28_8_quality_residual_wider_adoption_validation.json")
    statistics = validation["statistics"]
    candidate = [row for row in validation["runs"] if row["condition_class"] == "supported_joint" and row["arm_id"] == "quality_residual_candidate"]
    control = [row for row in validation["runs"] if row["condition_class"] == "supported_joint" and row["arm_id"] == "step_28_6_fixed_fusion_control"]
    faults = [row for row in validation["runs"] if row["condition_class"] == "calibration_fault"]
    gates = {
        "protocol_and_preexecution_audit_frozen": protocol.get("schema") == "step_28_8_quality_residual_wider_adoption_protocol_v1" and protocol.get("sampling_contract", {}).get("sampling_seed") == 289001 and protocol.get("sampling_contract", {}).get("planned_run_count") == 32 and audit.get("accepted") is True and audit.get("check_count") == 26 and audit.get("protocol_sha256") == sha("results/step_28_8_quality_residual_wider_adoption_protocol.json"),
        "wider_validation_complete_and_eligible": validation.get("schema") == "step_28_8_quality_residual_wider_adoption_validation_v1" and validation.get("complete") is True and validation.get("accepted_for_candidate_adoption") is True and validation.get("planned_run_count") == statistics.get("completed_run_count") == 32 and all(validation.get("acceptance_gates", {}).values()),
        "paired_supported_runs_complete": len(candidate) == len(control) == 12 and statistics.get("paired_condition_count") == 12 and all(row.get("result") == "SUCCESS" and row.get("accepted") is True for row in [*candidate, *control]),
        "eight_faults_rejected_precontact": len(faults) == 8 and statistics.get("fault_precontact_rejection_count") == 8 and all(row.get("state_sequence") == ["approach_old", "descend_old"] and row.get("accepted") is True for row in faults),
        "registered_precision_and_paired_gates_passed": statistics.get("candidate_median_preentry_error_mm") == 0.08825 and statistics.get("candidate_p95_preentry_error_mm") == 0.145775 and statistics.get("candidate_maximum_preentry_error_mm") == 0.1488 and statistics.get("control_p95_preentry_error_mm") == 0.191625 and statistics.get("median_paired_improvement_mm") == 0.03095 and statistics.get("positive_paired_improvement_count") == 11 and statistics.get("negative_paired_improvement_count") == 1,
        "positive_clearance_and_zero_unsafe_retained": statistics.get("minimum_old_clearance_mm", 0.0) > 0.0 and statistics.get("minimum_old_wall_clearance_mm", 0.0) >= 0.20 and statistics.get("minimum_new_clearance_mm", 0.0) > 0.0 and validation.get("acceptance_gates", {}).get("zero_unsafe") is True,
        "candidate_root_and_adopted_lock_identical": sha("pick_place_ik.py") == sha("steps/experiments/step_28_8_quality_residual_preentry_candidate.py") == sha("steps/experiments/step_28_8_quality_residual_preentry_adopted.py") == validation.get("candidate_sha256"),
        "model_hash_retained": sha("results/step_28_8_quality_residual_model.json") == validation.get("model_sha256") == protocol.get("candidate_contract", {}).get("model_sha256"),
        "control_authority_remains_bounded": all((row.get("evidence", {}).get("late_view_fusion", {}).get("step_28_8_quality_residual") or {}).get("old_pack_grasp_and_extraction_datum_unchanged") is True and (row.get("evidence", {}).get("late_view_fusion", {}).get("step_28_8_quality_residual") or {}).get("new_pack_contact_free_preentry_y_only") is True and (row.get("evidence", {}).get("late_view_fusion", {}).get("step_28_8_quality_residual") or {}).get("visual_z_control_authority") is False and (row.get("evidence", {}).get("late_view_fusion", {}).get("step_28_8_quality_residual") or {}).get("added_waypoint_hold_or_return") is False for row in candidate),
    }
    accepted = all(gates.values())
    output = {
        "schema": "step_28_8_quality_residual_adoption_evidence_v1",
        "date": "2026-08-13",
        "status": "complete_adopted" if accepted else "complete_not_adopted",
        "evidence_model": "bounded read-only screening plus fresh targeted paired development plus independent wider paired adoption matrix",
        "targeted_run_count": 12,
        "wider_run_count": 32,
        "wider_candidate_supported_success_count": len(candidate),
        "wider_control_supported_success_count": len(control),
        "wider_fault_precontact_rejection_count": len(faults),
        "candidate_median_preentry_error_mm": statistics["candidate_median_preentry_error_mm"],
        "candidate_p95_preentry_error_mm": statistics["candidate_p95_preentry_error_mm"],
        "candidate_maximum_preentry_error_mm": statistics["candidate_maximum_preentry_error_mm"],
        "control_p95_preentry_error_mm": statistics["control_p95_preentry_error_mm"],
        "median_paired_improvement_mm": statistics["median_paired_improvement_mm"],
        "positive_paired_improvement_count": statistics["positive_paired_improvement_count"],
        "negative_paired_improvement_count": statistics["negative_paired_improvement_count"],
        "minimum_old_clearance_mm": statistics["minimum_old_clearance_mm"],
        "minimum_old_wall_clearance_mm": statistics["minimum_old_wall_clearance_mm"],
        "minimum_new_clearance_mm": statistics["minimum_new_clearance_mm"],
        "gates": gates,
        "accepted_for_candidate_adoption": accepted,
        "candidate_adopted": accepted,
        "step_28_8_complete": accepted,
        "step_28_complete": False,
        "next_boundary": "freeze_fresh_post_adoption_confirmation_before_execution",
        "runner_display_note": "The inherited terminal text 32/12 is a display-only denominator defect; protocol, validation planned_run_count, completed_run_count, run list and adoption denominator are all 32. Frozen source and logs remain unchanged.",
        "source_hashes": {
            "candidate": sha("steps/experiments/step_28_8_quality_residual_preentry_candidate.py"),
            "adopted": sha("steps/experiments/step_28_8_quality_residual_preentry_adopted.py"),
            "model": sha("results/step_28_8_quality_residual_model.json"),
            "wider_protocol": sha("results/step_28_8_quality_residual_wider_adoption_protocol.json"),
            "wider_protocol_audit": sha("results/step_28_8_quality_residual_wider_adoption_protocol_audit.json"),
            "wider_validation": sha("results/step_28_8_quality_residual_wider_adoption_validation.json"),
        },
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_8_QUALITY_RESIDUAL_ADOPTION:", "PASS" if accepted else "FAIL", f"supported={len(candidate)}+{len(control)}", f"faults={len(faults)}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
