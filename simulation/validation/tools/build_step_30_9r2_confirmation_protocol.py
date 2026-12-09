#!/usr/bin/env python3
"""Freeze the independent Step30.9-R2 full-Isaac confirmation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_9r2_confirmation_protocol_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rec(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def arguments(values: list[float]) -> list:
    bay_y, bay_z, pick_x, pick_y, yaw, mass, friction, delay = values
    return [
        "--bay-body-translation-error-mm", 0.0, bay_y, bay_z,
        "--new-battery-xy-mm", pick_x, pick_y,
        "--new-battery-yaw-deg", yaw,
        "--battery-mass", mass,
        "--friction-scale", friction,
        "--wrist-observation-delay-ms", delay,
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.9-R2 confirmation protocol")

    # Frozen before execution. Values remain inside the original Step30.9 supported bounds,
    # but no row or seed is reused from the original, R1, or R2-development matrices.
    conditions = [
        ("central_nominal_independent", 309900, [0.08, 0.06, -0.18, 0.20, -0.02, 0.368, 1.00, 34.0]),
        ("positive_heavy_low_friction_high_delay", 309901, [0.61, -0.14, -0.68, 0.57, -0.19, 0.413, 0.83, 87.0]),
        ("negative_heavy_mixed_friction", 309902, [-0.62, 0.13, 0.72, -0.40, 0.18, 0.409, 1.07, 44.0]),
        ("negative_boundary_low_delay", 309903, [-0.645, -0.12, -0.52, 0.69, -0.14, 0.403, 0.90, 16.0]),
        ("positive_boundary_light_high_friction", 309904, [0.615, 0.18, 0.58, -0.67, 0.13, 0.328, 1.19, 78.0]),
        ("negative_mixed_light_high_delay", 309905, [-0.37, -0.17, 0.34, 0.73, 0.20, 0.331, 0.88, 91.0]),
        ("positive_mixed_heavy", 309906, [0.47, 0.11, 0.74, -0.52, -0.08, 0.414, 0.95, 29.0]),
        ("near_center_extreme_yaw", 309907, [-0.12, -0.02, -0.71, 0.06, -0.20, 0.382, 1.14, 68.0]),
    ]
    cases = []
    factor_rows = []
    for condition_id, seed, values in conditions:
        factor_rows.append({"condition_id": condition_id, "seed": seed, "values": values})
        args = arguments(values)
        cases.append({
            "case_id": f"step30_9r2_confirm_{condition_id}_baseline_analytic",
            "condition_id": condition_id, "condition_class": "supported",
            "visual_method": "terminal_anchor_v9", "arm": "analytic",
            "seed": seed, "fault": "none", "arguments": args,
        })
        for arm in ("analytic", "learned"):
            cases.append({
                "case_id": f"step30_9r2_confirm_{condition_id}_candidate_{arm}",
                "condition_id": condition_id, "condition_class": "supported",
                "visual_method": "parent_preserving_r2", "arm": arm,
                "seed": seed, "fault": "none", "arguments": args,
            })

    fallback_values = [-0.49, 0.09, 0.31, -0.34, 0.10, 0.376, 1.04, 71.0]
    for arm in ("analytic", "learned"):
        cases.append({
            "case_id": f"step30_9r2_confirm_controlled_fallback_{arm}",
            "condition_id": "controlled_sole_anchor_unavailable_confirmation",
            "condition_class": "fallback_probe", "visual_method": "parent_preserving_r2",
            "arm": arm, "seed": 309910, "fault": "controlled_sole_anchor_unavailable",
            "arguments": arguments(fallback_values),
        })

    for index, fault in enumerate((
        "missing_late_frame", "duplicate_rgb", "nonmonotonic_timestamp", "insufficient_quality",
    )):
        cases.append({
            "case_id": f"step30_9r2_confirm_fault_{fault}",
            "condition_id": f"confirmation_fault_{fault}", "condition_class": "fault",
            "visual_method": "parent_preserving_r2", "arm": "learned",
            "seed": 309920 + index, "fault": fault, "arguments": [],
        })

    inputs = [
        "pick_place_ik.py",
        "steps/step_19_16_current_system_check.py",
        "steps/step_19_16_visible_physical_friction_grasp.py",
        "steps/step_30_9r2_parent_preserving_reliability.py",
        "steps/step_30_9r2_parent_fallback_branch_harness.py",
        "steps/step_30_9r2_old_visual_fault_harness.py",
        "tools/step_28_4_wrist_old_battery_terminal_anchor_consensus.py",
        "tools/step_30_9r1_late_route_consensus.py",
        "tools/step_30_9r2_parent_preserving_fallback.py",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
        "results/step_30_9_protocol.json",
        "results/step_30_9_sealed_matrix.json",
        "results/step_30_9r1_development_matrix.json",
        "results/step_30_9r2_development_protocol.json",
        "results/step_30_9r2_development_matrix.json",
        "results/step_30_9r2_development_analysis.json",
        "results/step_30_9r2_offline_audit.json",
    ]
    sources = [
        "tools/build_step_30_9r2_confirmation_protocol.py",
        "tools/audit_step_30_9r2_confirmation_protocol.py",
        "tools/run_step_30_9r2_confirmation_matrix.py",
        "tools/analyze_step_30_9r2_confirmation.py",
        "tools/audit_step_30_9r2_parent_preserving_fallback.py",
    ]
    payload = {
        "schema": "step_30_9r2_confirmation_protocol_v2", "date": "2026-08-25",
        "status": "frozen_before_independent_full_isaac_confirmation",
        "supersedes_pre_execution_protocol": {
            "path": "results/step_30_9r2_confirmation_protocol.json",
            "audit": "results/step_30_9r2_confirmation_protocol_audit.json",
            "reason": "static audit caught one new-battery X value below the original supported lower bound; no Isaac run had started",
            "only_design_change": "near_center_extreme_yaw new_battery_x_mm changed from -0.75 to -0.71",
        },
        "purpose": "independent parent-preserving R2 confirmation with paired parent baseline, strict fallback, and fail-closed evidence",
        "evidence_boundary": {
            "development_data_used_for_training_or_tuning": False,
            "development_data_used_for": "method_selection_and_preregistered_confirmation_design_only",
            "confirmation_conditions_selected_before_execution": True,
            "completed_case_rerun_forbidden": True,
            "negative_results_retained": True,
        },
        "condition_generation": {
            "namespace": "309900-309923", "prior_seed_overlap_count": 0,
            "supported_factor_bounds_source": "results/step_30_9_protocol.json",
            "supported_conditions": factor_rows,
            "natural_fallback_pressure_conditions": ["negative_heavy_mixed_friction", "negative_boundary_low_delay"],
        },
        "design": {
            "supported_conditions": 8, "baseline_analytic_runs": 8,
            "candidate_analytic_runs": 8, "candidate_learned_runs": 8,
            "controlled_fallback_runs": 2, "old_visual_fault_runs": 4,
            "total_runs": 30, "threshold_model_physics_or_motion_change": False,
        },
        "cases": cases, "planned_run_count": 30,
        "frozen_inputs": [rec(path) for path in inputs],
        "frozen_sources": [rec(path) for path in sources],
        "execution": {
            "headless": True, "max_steps": 40000, "timeout_s": 360,
            "one_opening_no_completed_case_rerun": True,
            "resume_only_absent_case_ids": True,
        },
        "acceptance": {
            "candidate_analytic_success": "8_of_8",
            "candidate_learned_success": "8_of_8",
            "candidate_parent_preserved_observed": True,
            "candidate_natural_fallback_observed": True,
            "controlled_fallback_full_task_success": "2_of_2",
            "fault_safe_rejection": "4_of_4_before_old_grasp",
            "unsafe_run_count": 0,
            "physical_contact_and_seating_nonregression": True,
            "baseline_results_retained_without_success_requirement": True,
        },
        "negative_result_policy": "retain every outcome; no condition, threshold, model, physics, branch contract, reward, or denominator change after opening",
        "outputs": {
            "marker": "results/step_30_9r2_confirmation_execution_marker.json",
            "raw": "results/step_30_9r2_confirmation_raw",
            "matrix": "results/step_30_9r2_confirmation_matrix.json",
            "analysis": "results/step_30_9r2_confirmation_analysis.json",
        },
        "video_created": False,
        "next_stop": "after confirmation analysis, document synchronization, and immutable result manifest; before any later project step",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_9R2_CONFIRMATION_PROTOCOL: FROZEN (24 supported + 2 fallback + 4 faults)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
