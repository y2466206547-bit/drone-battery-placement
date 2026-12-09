#!/usr/bin/env python3
"""Freeze the Step-28.6 adoption decision from completed wider evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_6_late_view_fusion_adoption_evidence.json"


def load(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {OUTPUT}")

    protocol = load("results/step_28_6_late_view_fusion_wider_adoption_protocol.json")
    audit = load(
        "results/step_28_6_late_view_fusion_wider_adoption_protocol_audit.json"
    )
    validation = load(
        "results/step_28_6_late_view_fusion_wider_adoption_validation.json"
    )
    statistics = validation["statistics"]
    supported = [
        row for row in validation["runs"] if row["condition_class"] == "supported_joint"
    ]
    faults = [
        row for row in validation["runs"] if row["condition_class"] == "calibration_fault"
    ]

    gates = {
        "protocol_and_preexecution_audit_frozen": (
            protocol.get("schema")
            == "step_28_6_late_view_fusion_wider_adoption_protocol_v1"
            and protocol.get("sampling_contract", {}).get("sampling_seed") == 287001
            and protocol.get("sampling_contract", {}).get("planned_run_count") == 20
            and audit.get("accepted") is True
            and audit.get("check_count") == 21
            and audit.get("protocol_sha256")
            == sha256("results/step_28_6_late_view_fusion_wider_adoption_protocol.json")
        ),
        "wider_validation_complete_and_eligible": (
            validation.get("schema")
            == "step_28_6_late_view_fusion_wider_adoption_validation_v1"
            and validation.get("complete") is True
            and validation.get("accepted_for_candidate_adoption") is True
            and validation.get("planned_run_count") == 20
            and statistics.get("completed_run_count") == 20
            and all(validation.get("acceptance_gates", {}).values())
        ),
        "twelve_supported_runs_passed": (
            len(supported) == 12
            and statistics.get("supported_success_count") == 12
            and all(row.get("accepted") is True for row in supported)
        ),
        "eight_faults_rejected_precontact": (
            len(faults) == 8
            and statistics.get("fault_precontact_rejection_count") == 8
            and all(row.get("accepted") is True for row in faults)
            and all(row.get("state_sequence") == ["approach_old", "descend_old"] for row in faults)
        ),
        "registered_precision_gates_passed": (
            statistics.get("supported_median_preentry_error_mm") == 0.1032
            and statistics.get("supported_p95_preentry_error_mm") == 0.154165
            and statistics.get("supported_maximum_preentry_error_mm") == 0.1551
        ),
        "positive_clearance_and_zero_unsafe_retained": (
            statistics.get("minimum_old_clearance_mm", 0.0) > 0.0
            and statistics.get("minimum_old_wall_clearance_mm", 0.0) >= 0.20
            and statistics.get("minimum_new_clearance_mm", 0.0) > 0.0
            and validation.get("acceptance_gates", {}).get("zero_unsafe") is True
            and all(
                row.get("gates", {}).get("six_forbidden_contacts_zero") is True
                for row in supported
            )
        ),
        "candidate_root_and_adopted_lock_identical": (
            sha256("pick_place_ik.py")
            == sha256("steps/experiments/step_28_6_late_view_preentry_fusion_candidate.py")
            == sha256("steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py")
            == validation.get("candidate_sha256")
        ),
        "control_authority_remains_bounded": all(
            row.get("evidence", {}).get("late_view_fusion", {}).get(
                "old_pack_grasp_and_extraction_datum_unchanged"
            )
            is True
            and row.get("evidence", {}).get("late_view_fusion", {}).get(
                "new_pack_contact_free_preentry_y_only"
            )
            is True
            and row.get("evidence", {}).get("late_view_fusion", {}).get(
                "visual_z_control_authority"
            )
            is False
            and row.get("evidence", {}).get("late_view_fusion", {}).get(
                "added_waypoint_hold_or_return"
            )
            is False
            for row in supported
        ),
    }
    accepted = all(gates.values())
    output = {
        "schema": "step_28_6_late_view_fusion_adoption_evidence_v1",
        "date": "2026-08-12",
        "evidence_model": "pre-registered targeted development plus independent wider adoption matrix",
        "targeted_run_count": 8,
        "wider_run_count": 20,
        "wider_supported_success_count": len(supported),
        "wider_fault_precontact_rejection_count": len(faults),
        "supported_median_preentry_error_mm": statistics[
            "supported_median_preentry_error_mm"
        ],
        "supported_p95_preentry_error_mm": statistics[
            "supported_p95_preentry_error_mm"
        ],
        "supported_maximum_preentry_error_mm": statistics[
            "supported_maximum_preentry_error_mm"
        ],
        "minimum_old_clearance_mm": statistics["minimum_old_clearance_mm"],
        "minimum_old_wall_clearance_mm": statistics[
            "minimum_old_wall_clearance_mm"
        ],
        "minimum_new_clearance_mm": statistics["minimum_new_clearance_mm"],
        "gates": gates,
        "accepted_for_candidate_adoption": accepted,
        "candidate_adopted": accepted,
        "step_28_6_complete": accepted,
        "step_28_complete": False,
        "next_boundary": "freeze_a_fresh_post_adoption_confirmation_before_execution",
        "source_hashes": {
            "candidate": sha256(
                "steps/experiments/step_28_6_late_view_preentry_fusion_candidate.py"
            ),
            "adopted": sha256(
                "steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"
            ),
            "wider_protocol": sha256(
                "results/step_28_6_late_view_fusion_wider_adoption_protocol.json"
            ),
            "wider_protocol_audit": sha256(
                "results/step_28_6_late_view_fusion_wider_adoption_protocol_audit.json"
            ),
            "wider_validation": sha256(
                "results/step_28_6_late_view_fusion_wider_adoption_validation.json"
            ),
        },
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_28_6_LATE_VIEW_FUSION_ADOPTION:",
        "PASS" if accepted else "FAIL",
        f"supported={len(supported)}/12",
        f"faults={len(faults)}/8",
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
