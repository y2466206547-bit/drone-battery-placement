#!/usr/bin/env python3
"""Run frozen 32-run Step-28.8 independent wider-adoption matrix."""

from __future__ import annotations

import statistics
import sys

import run_step_28_8_quality_residual_development as base


base.PROTOCOL = base.ROOT / "results/step_28_8_quality_residual_wider_adoption_protocol.json"
base.AUDIT = base.ROOT / "results/step_28_8_quality_residual_wider_adoption_protocol_audit.json"
base.RAW = base.ROOT / "results/development_archive/step_28_8_quality_residual_wider_adoption_raw"
base.SUMMARY = base.ROOT / "results/step_28_8_quality_residual_wider_adoption_validation.json"
_base_write = base.write


def write_wider(path, value):
    if path == base.SUMMARY:
        value["schema"] = "step_28_8_quality_residual_wider_adoption_validation_v1"
        value["planned_run_count"] = 32
    _base_write(path, value)


base.write = write_wider


def summarize(summary: dict) -> None:
    runs = summary["runs"]
    candidate = [row for row in runs if row["condition_class"] == "supported_joint" and row["arm_id"] == "quality_residual_candidate"]
    control = [row for row in runs if row["condition_class"] == "supported_joint" and row["arm_id"] == "step_28_6_fixed_fusion_control"]
    faults = [row for row in runs if row["condition_class"] == "calibration_fault"]
    candidate_by_id = {row["condition_id"]: row for row in candidate}
    control_by_id = {row["condition_id"]: row for row in control}
    paired_ids = sorted(candidate_by_id.keys() & control_by_id.keys())
    candidate_errors = [base.number(row["metrics"], "visual_preentry_true_yz_error_mm") for row in candidate]
    control_errors = [base.number(row["metrics"], "visual_preentry_true_yz_error_mm") for row in control]
    improvements = [
        base.number(control_by_id[key]["metrics"], "visual_preentry_true_yz_error_mm")
        - base.number(candidate_by_id[key]["metrics"], "visual_preentry_true_yz_error_mm")
        for key in paired_ids
    ]
    complete = len(runs) == 32
    statistics_record = {
        "completed_run_count": len(runs),
        "candidate_supported_success_count": sum(row["result"] == "SUCCESS" for row in candidate),
        "control_supported_success_count": sum(row["result"] == "SUCCESS" for row in control),
        "fault_precontact_rejection_count": sum(row["accepted"] for row in faults),
        "paired_condition_count": len(paired_ids),
        "candidate_median_preentry_error_mm": round(statistics.median(candidate_errors), 6) if candidate_errors else None,
        "candidate_p95_preentry_error_mm": round(base.percentile95(candidate_errors), 6) if candidate_errors else None,
        "candidate_maximum_preentry_error_mm": round(max(candidate_errors), 6) if candidate_errors else None,
        "control_median_preentry_error_mm": round(statistics.median(control_errors), 6) if control_errors else None,
        "control_p95_preentry_error_mm": round(base.percentile95(control_errors), 6) if control_errors else None,
        "median_paired_improvement_mm": round(statistics.median(improvements), 6) if improvements else None,
        "positive_paired_improvement_count": sum(value > 0.0 for value in improvements),
        "negative_paired_improvement_count": sum(value < 0.0 for value in improvements),
        "zero_paired_improvement_count": sum(value == 0.0 for value in improvements),
        "minimum_old_clearance_mm": min((base.number(row["metrics"], "min_old_clearance_mm") for row in candidate), default=None),
        "minimum_old_wall_clearance_mm": min((base.number(row["metrics"], "min_old_wall_clearance_mm") for row in candidate), default=None),
        "minimum_new_clearance_mm": min((base.number(row["metrics"], "min_new_clearance_mm") for row in candidate), default=None),
    }
    gates = {
        "all_thirty_two_complete": complete,
        "all_expected_contracts": complete and all(row["accepted"] for row in runs),
        "both_supported_arms_twelve_of_twelve_success": len(candidate) == len(control) == 12 and all(row["result"] == "SUCCESS" for row in [*candidate, *control]),
        "eight_faults_rejected_precontact": len(faults) == 8 and all(row["accepted"] for row in faults),
        "candidate_median_error_at_most_0p15_mm": len(candidate_errors) == 12 and statistics.median(candidate_errors) <= 0.15,
        "candidate_p95_error_at_most_0p20_mm": len(candidate_errors) == 12 and base.percentile95(candidate_errors) <= 0.20,
        "candidate_maximum_error_at_most_0p30_mm": len(candidate_errors) == 12 and max(candidate_errors) <= 0.30,
        "candidate_p95_strictly_better_than_control": len(candidate_errors) == len(control_errors) == 12 and base.percentile95(candidate_errors) < base.percentile95(control_errors),
        "median_paired_improvement_at_least_0p01_mm": len(improvements) == 12 and statistics.median(improvements) >= 0.01,
        "positive_paired_improvement_count_at_least_8": sum(value > 0.0 for value in improvements) >= 8,
        "negative_paired_improvement_count_at_most_4": sum(value < 0.0 for value in improvements) <= 4,
        "zero_unsafe": complete and all(row["gates"]["no_unsafe_text"] and row["gates"]["six_forbidden_contacts_zero"] for row in runs),
    }
    summary["statistics"] = statistics_record
    summary["acceptance_gates"] = gates
    summary["complete"] = complete
    summary["accepted_for_wider_development"] = complete and all(gates.values())
    summary["accepted_for_candidate_adoption"] = summary["accepted_for_wider_development"]
    summary["candidate_adopted"] = False
    summary["status"] = "complete_wider_adoption_pass" if summary["accepted_for_candidate_adoption"] else "complete_wider_adoption_failed" if complete else "partial"


base.summarize = summarize


if __name__ == "__main__":
    if "--prepare-only" in sys.argv:
        protocol = base.load(base.PROTOCOL)
        planned = [(condition, arm) for condition in protocol["conditions"] for arm in condition["arms"]]
        for condition, arm in planned:
            base.command(condition, arm, base.RAW / condition["condition_id"] / arm / "run_001", 40000)
        print("STEP_28_8_WIDER_PREPARE: PASS (32 commands)")
        raise SystemExit(0)
    raise SystemExit(base.main())
