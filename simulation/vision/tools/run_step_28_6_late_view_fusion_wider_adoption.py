#!/usr/bin/env python3
"""Run the frozen 20-run Step-28.6 independent wider-adoption matrix."""

from __future__ import annotations

import statistics
import sys

import run_step_28_6_late_view_fusion_development as base


base.PROTOCOL = base.ROOT / "results/step_28_6_late_view_fusion_wider_adoption_protocol.json"
base.AUDIT = base.ROOT / "results/step_28_6_late_view_fusion_wider_adoption_protocol_audit.json"
base.RAW = base.ROOT / "results/development_archive/step_28_6_late_view_fusion_wider_adoption_raw"
base.SUMMARY = base.ROOT / "results/step_28_6_late_view_fusion_wider_adoption_validation.json"
_base_write = base.write


def write_wider(path, value):
    if path == base.SUMMARY:
        value["schema"] = "step_28_6_late_view_fusion_wider_adoption_validation_v1"
        value["planned_run_count"] = 20
    _base_write(path, value)


base.write = write_wider


def summarize(summary: dict, protocol: dict) -> None:
    runs = summary["runs"]
    supported = [row for row in runs if row["condition_class"] == "supported_joint"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    errors = [
        base.number(row["metrics"], "visual_preentry_true_yz_error_mm")
        for row in supported
    ]
    complete = len(runs) == 20
    gates = {
        "all_twenty_complete": complete,
        "all_expected_contracts": complete and all(row["accepted"] for row in runs),
        "all_twelve_supported_successful": complete
        and len(supported) == 12
        and all(row["result"] == "SUCCESS" for row in supported),
        "all_eight_faults_rejected_precontact": complete
        and len(faults) == 8
        and all(row["accepted"] for row in faults),
        "supported_median_error_at_most_0p15_mm": len(errors) == 12
        and statistics.median(errors) <= 0.15,
        "supported_p95_error_at_most_0p20_mm": len(errors) == 12
        and base.percentile95(errors) <= 0.20,
        "supported_maximum_error_at_most_0p30_mm": len(errors) == 12
        and max(errors) <= 0.30,
        "zero_unsafe": all(
            row["gates"].get("no_unsafe_text") is True for row in runs
        ),
    }
    summary["statistics"] = {
        "completed_run_count": len(runs),
        "supported_success_count": sum(
            row["result"] == "SUCCESS" for row in supported
        ),
        "fault_precontact_rejection_count": sum(row["accepted"] for row in faults),
        "supported_median_preentry_error_mm": round(
            statistics.median(errors), 6
        )
        if errors
        else None,
        "supported_p95_preentry_error_mm": round(base.percentile95(errors), 6)
        if errors
        else None,
        "supported_maximum_preentry_error_mm": round(max(errors), 6)
        if errors
        else None,
        "minimum_old_clearance_mm": min(
            (
                base.number(row["metrics"], "min_old_clearance_mm")
                for row in supported
            ),
            default=None,
        ),
        "minimum_old_wall_clearance_mm": min(
            (
                base.number(row["metrics"], "min_old_wall_clearance_mm")
                for row in supported
            ),
            default=None,
        ),
        "minimum_new_clearance_mm": min(
            (
                base.number(row["metrics"], "min_new_clearance_mm")
                for row in supported
            ),
            default=None,
        ),
    }
    summary["acceptance_gates"] = gates
    summary["complete"] = complete
    summary["accepted_for_wider_development"] = complete and all(gates.values())
    summary["accepted_for_candidate_adoption"] = summary[
        "accepted_for_wider_development"
    ]
    summary["candidate_adopted"] = False
    summary["status"] = (
        "complete_wider_adoption_pass"
        if summary["accepted_for_candidate_adoption"]
        else "complete_wider_adoption_failed"
        if complete
        else "partial"
    )


base.summarize = summarize


if __name__ == "__main__":
    if "--prepare-only" in sys.argv:
        protocol = base.load(base.PROTOCOL)
        for condition in protocol["conditions"]:
            base.command(
                condition,
                base.RAW / condition["condition_id"] / "run_001",
                40000,
            )
        print("STEP_28_6_WIDER_PREPARE: PASS (20 commands)")
        raise SystemExit(0)
    raise SystemExit(base.main())
