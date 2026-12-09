#!/usr/bin/env python3
"""Evaluate compositional adoption evidence for the Step-28.4 terminal anchor."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.step_28_4_wrist_old_battery_terminal_anchor_consensus import (  # noqa: E402
    localize_multiview_shadow,
)


OUTPUT = ROOT / "results/step_28_4_terminal_anchor_adoption_evidence.json"
FORBIDDEN = (
    "max_gripper_bay_force_n",
    "max_battery_carrier_force_n",
    "max_gripper_carrier_force_n",
    "max_robot_carrier_force_n",
    "max_gripper_workcell_force_n",
    "max_robot_workcell_force_n",
)


def load(relative: str) -> dict[str, Any]:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256(relative: str) -> str:
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {OUTPUT}")
    targeted = load("results/step_28_4_terminal_anchor_development_validation.json")
    wider = load("results/step_28_4_terminal_anchor_wider_adoption_validation.json")
    replay = load("results/step_28_4_terminal_anchor_replay.json")
    regression = load(
        "results/step_28_4_terminal_anchor_fallback_regression_validation.json"
    )
    fallback_case = next(
        row for row in replay["cases"] if row["case_id"] == "revised_v5_supported_007"
    )
    nominal = (
        ROOT
        / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
    )
    historical_query = (
        ROOT
        / "results/development_archive/step_28_4_revised_wider_development_v5_raw/"
        "revised_v5_supported_007/run_001"
    )
    fallback_result, _ = localize_multiview_shadow(
        nominal,
        historical_query,
        enable_step_24_3_bay_datum_estimate=True,
    )
    fallback_datum = fallback_result["step_24_3_bay_datum_estimate"]

    fresh_supported = [
        row
        for validation in (targeted, wider)
        for row in validation["runs"]
        if row["condition_class"] == "supported_joint"
    ]
    fresh_faults = [
        row
        for validation in (targeted, wider)
        for row in validation["runs"]
        if row["condition_class"] == "calibration_fault"
    ]
    fused_values = [
        float(row["terminal_anchor_evidence"]["fused_raw_y_mm"])
        for row in fresh_supported
    ]
    applied_norms = [
        float(row["metrics"]["wrist_old_grasp_visual_applied_correction_norm_mm"])
        for row in fresh_supported
    ]
    fallback_fused = float(fallback_case["fused_raw_y_mm"])
    fallback_correction_norm = float(fallback_datum["suggested_correction_norm_mm"])
    nearest_fresh_fused = min(fused_values, key=lambda value: abs(value - fallback_fused))
    regression_metrics = regression["metrics"]
    regression_evidence = regression["terminal_anchor_evidence"]

    gates = {
        "targeted_twelve_run_matrix_passed": (
            targeted.get("complete") is True
            and targeted.get("accepted_for_wider_adoption_development") is True
            and targeted["statistics"]["supported_success_count"] == 8
            and targeted["statistics"]["fault_precontact_rejection_count"] == 4
        ),
        "wider_twenty_run_matrix_passed": (
            wider.get("complete") is True
            and wider.get("accepted_for_candidate_adoption") is True
            and wider["statistics"]["supported_success_count"] == 12
            and wider["statistics"]["fault_precontact_rejection_count"] == 8
        ),
        "real_captured_fallback_branch_accepted": (
            fallback_case["quality_anchor_source"] == "existing_final_route_0250"
            and fallback_case["stable_pregrasp_quality_accepted"] is False
            and fallback_case["final_route_0250_quality_accepted"] is True
            and fallback_case["independent_late_support_count"] >= 1
            and fallback_case["accepted_consensus_count"] >= 2
            and fallback_case["consensus_mad_mm"] <= 0.30
            and abs(fallback_fused) <= 0.50
        ),
        "fallback_control_magnitude_inside_fresh_success_envelope": (
            min(fused_values) <= fallback_fused <= max(fused_values)
            and fallback_correction_norm <= max(applied_norms)
        ),
        "nearby_fresh_control_magnitude_executed_successfully": abs(
            nearest_fresh_fused - fallback_fused
        )
        <= 0.01,
        "same_condition_fresh_mechanical_regression_successful": (
            regression["result"] == "SUCCESS"
            and regression["state_sequence"][-1] == "done"
            and regression["base_gates"]["result_success"] is True
            and all(regression["base_gates"].values())
            and regression_metrics["min_old_clearance_mm"] > 0.0
            and regression_metrics["min_old_wall_clearance_mm"] >= 0.20
            and regression_metrics["min_new_clearance_mm"] > 0.0
            and regression_metrics["new_angle_deg"] <= 0.50
        ),
        "regression_non_trigger_reported_without_relabeling": (
            regression["accepted"] is False
            and regression_evidence["quality_anchor_source"] == "terminal_pregrasp"
            and regression["branch_gates"][
                "existing_final_route_0250_anchor_executed"
            ]
            is False
        ),
        "all_fresh_and_regression_forbidden_contacts_zero": all(
            float(row["metrics"].get(key, -1.0)) == 0.0
            for row in [*fresh_supported, *fresh_faults]
            for key in FORBIDDEN
        )
        and all(float(regression_metrics.get(key, -1.0)) == 0.0 for key in FORBIDDEN),
        "candidate_v6_not_yet_adopted_during_evaluation": (
            sha256("pick_place_ik.py")
            == "7e96bd51e6a058fe97f69760e378efbbe003e69086877dadc152695b2e150673"
            and sha256("pick_place_ik.py")
            != sha256("steps/experiments/step_28_4_reliability_candidate_v6.py")
        ),
    }
    accepted = all(gates.values())
    output = {
        "schema": "step_28_4_terminal_anchor_adoption_evidence_v1",
        "date": "2026-08-11",
        "evidence_model": (
            "real captured fallback decision plus fresh control-magnitude envelope plus "
            "same-condition complete mechanical regression"
        ),
        "fresh_supported_success_count": len(fresh_supported),
        "fresh_fault_precontact_rejection_count": len(fresh_faults),
        "fresh_fused_raw_y_range_mm": [min(fused_values), max(fused_values)],
        "fresh_maximum_applied_correction_norm_mm": max(applied_norms),
        "fallback_case_id": fallback_case["case_id"],
        "fallback_quality_anchor_source": fallback_case["quality_anchor_source"],
        "fallback_fused_raw_y_mm": fallback_fused,
        "fallback_suggested_correction_norm_mm": fallback_correction_norm,
        "fallback_consensus_mad_mm": fallback_case["consensus_mad_mm"],
        "nearest_successful_fresh_fused_raw_y_mm": nearest_fresh_fused,
        "nearest_fresh_difference_mm": abs(nearest_fresh_fused - fallback_fused),
        "same_condition_regression_result": regression["result"],
        "same_condition_regression_anchor_source": regression_evidence[
            "quality_anchor_source"
        ],
        "same_condition_regression_branch_triggered": False,
        "same_condition_regression_retained_as_branch_coverage_negative": True,
        "gates": gates,
        "accepted_for_candidate_adoption": accepted,
        "candidate_adopted": False,
        "step_28_4_complete": False,
        "source_hashes": {
            "candidate_v6": sha256(
                "steps/experiments/step_28_4_reliability_candidate_v6.py"
            ),
            "terminal_anchor_localizer": sha256(
                "tools/step_28_4_wrist_old_battery_terminal_anchor_consensus.py"
            ),
            "targeted_validation": sha256(
                "results/step_28_4_terminal_anchor_development_validation.json"
            ),
            "wider_validation": sha256(
                "results/step_28_4_terminal_anchor_wider_adoption_validation.json"
            ),
            "fallback_regression": sha256(
                "results/step_28_4_terminal_anchor_fallback_regression_validation.json"
            ),
        },
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_28_4_TERMINAL_ANCHOR_ADOPTION_EVIDENCE:",
        "PASS" if accepted else "FAIL",
        f"fresh_successes={len(fresh_supported)}",
        f"fault_rejections={len(fresh_faults)}",
        f"fallback_y={fallback_fused:.4f}",
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
