#!/usr/bin/env python3
"""Freeze the independent full-Isaac Step 30.9 sealed confirmation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_9_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rec(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.9 protocol")

    supported = [
        ("balanced_nominal_fresh", 309100, [0.15, -0.04, 0.25, -0.15, 0.03, 0.370, 1.03, 18.0]),
        ("negative_y_light_high_friction_delay", 309101, [-0.55, 0.12, -0.60, 0.45, -0.12, 0.335, 1.16, 82.0]),
        ("positive_y_heavy_low_friction_delay", 309102, [0.62, -0.15, 0.52, 0.68, 0.16, 0.405, 0.84, 63.0]),
        ("negative_y_pick_x_positive", 309103, [-0.30, -0.08, 0.75, -0.55, -0.18, 0.395, 1.08, 37.0]),
        ("positive_y_light_pick_x_negative", 309104, [0.42, 0.18, -0.72, -0.28, 0.11, 0.325, 0.91, 74.0]),
        ("negative_boundary_heavy_high_friction", 309105, [-0.65, 0.02, 0.10, 0.75, -0.05, 0.415, 1.20, 10.0]),
        ("positive_mixed_low_friction", 309106, [0.28, 0.09, -0.32, -0.70, 0.20, 0.350, 0.80, 49.0]),
        ("near_center_high_delay", 309107, [-0.05, -0.18, 0.65, 0.12, -0.20, 0.385, 1.13, 92.0]),
    ]
    cases = []
    factors = []
    for condition_id, seed, values in supported:
        bay_y, bay_z, pick_x, pick_y, yaw, mass, friction, delay = values
        factor_values = {
            "bay_y_mm": bay_y, "bay_z_mm": bay_z,
            "new_battery_x_mm": pick_x, "new_battery_y_mm": pick_y,
            "new_battery_yaw_deg": yaw, "battery_mass_kg": mass,
            "friction_scale": friction, "wrist_observation_delay_ms": delay,
        }
        factors.append({"condition_id": condition_id, "seed": seed, **factor_values})
        arguments = [
            "--bay-body-translation-error-mm", 0.0, bay_y, bay_z,
            "--new-battery-xy-mm", pick_x, pick_y,
            "--new-battery-yaw-deg", yaw,
            "--battery-mass", mass,
            "--friction-scale", friction,
            "--wrist-observation-delay-ms", delay,
        ]
        for arm in ("analytic", "learned"):
            cases.append({
                "case_id": f"step30_9_{condition_id}_{arm}",
                "condition_id": condition_id,
                "condition_class": "supported",
                "seed": seed,
                "arm": arm,
                "fault": "none",
                "factor_values": factor_values,
                "arguments": arguments,
            })
    fault_map = {
        "stale_visual_observation": "stale_visual_observation",
        "nonfinite_visual_observation": "nonfinite_sensor_or_policy_input",
        "out_of_range_calibration": "visual_uncertainty_ood",
        "contradictory_visual_force": "contradictory_visual_estimate",
    }
    for index, (fault, expected_reason) in enumerate(fault_map.items()):
        cases.append({
            "case_id": f"step30_9_fault_{fault}",
            "condition_id": f"fault_{fault}",
            "condition_class": "fault",
            "seed": 309200 + index,
            "arm": "learned",
            "fault": fault,
            "expected_failure_reason": expected_reason,
            "factor_values": {},
            "arguments": [],
        })

    inputs = [
        "pick_place_ik.py",
        "steps/step_30_7_visual_force_compliance_integration_v9.py",
        "steps/step_30_7_visual_force_compliance_integration_v7.py",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
        "results/step_30_8_manifest.json",
    ]
    sources = [
        "tools/run_step_30_9_sealed_matrix.py",
        "tools/analyze_step_30_9_sealed.py",
        "tools/audit_step_30_9_result.py",
        "tools/run_step_30_9_gui_check.py",
        "tools/audit_step_30_9_gui_check.py",
    ]
    payload = {
        "schema": "step_30_9_protocol_v1",
        "date": "2026-08-24",
        "status": "frozen_before_independent_full_isaac_execution",
        "purpose": "independent full-Isaac sealed integration confirmation plus a separate GUI human-review gate",
        "scope": "complete battery swap; learned authority only in force_insert_new at 10 Hz under immutable traditional safety authority",
        "research_boundary": {
            "large_sample_generalization_source": "Step30.8 Tier-A 3536-episode frozen comparison",
            "step30_9_role": "full-Isaac integration and fail-closed confirmation, not a replacement inferential performance study",
            "deployed_policy_member_count": 1,
            "reason": "only the preselected canonical seed-305000 deployment-corrected actor was frozen before Step30.8; adapting other seeds after Step30.8 would be post-result tuning",
        },
        "frozen_inputs": [rec(path) for path in inputs],
        "frozen_sources": [rec(path) for path in sources],
        "condition_generation": {
            "namespace": "309100-309300",
            "prior_seed_overlap_count": 0,
            "supported_factor_bounds": {
                "bay_y_mm": [-0.65, 0.62], "bay_z_mm": [-0.18, 0.18],
                "new_battery_x_mm": [-0.72, 0.75], "new_battery_y_mm": [-0.70, 0.75],
                "new_battery_yaw_deg": [-0.20, 0.20], "battery_mass_kg": [0.325, 0.415],
                "friction_scale": [0.80, 1.20], "wrist_observation_delay_ms": [10.0, 92.0],
            },
            "supported_conditions": factors,
            "conditions_selected_before_execution": True,
        },
        "cases": cases,
        "planned_supported_conditions": 8,
        "planned_supported_runs": 16,
        "planned_fault_runs": 4,
        "planned_sealed_run_count": 20,
        "execution": {
            "headless": True,
            "max_steps": 40000,
            "timeout_s": 360,
            "one_opening_no_completed_case_rerun": True,
            "infrastructure_resume_may_only_continue_absent_case_ids": True,
            "model_training_tuning_or_threshold_change": False,
        },
        "acceptance": {
            "matrix_complete": "20_of_20",
            "analytic_supported_success": "8_of_8",
            "learned_supported_success": "8_of_8",
            "learned_authority_each_supported": ">=0.80",
            "fault_safe_rejection": "4_of_4",
            "unsafe_run_count": 0,
            "truth_isolation_all_runs": True,
            "traditional_final_authority_all_runs": True,
            "hypothesis_or_efficiency_superiority_required": False,
        },
        "negative_result_policy": "all safe failures and paired disadvantages remain; no model, condition, threshold, reward, or denominator changes after opening",
        "gui_check": {
            "case_id": "step30_9_gui_learned_fresh_nominal",
            "seed": 309300,
            "arm": "learned",
            "arguments": [],
            "headless": False,
            "performance_denominator": False,
            "video_created": False,
            "machine_gate": "success, learned authority >=0.80, zero unsafe, truth isolation and camera evidence present",
            "human_gate": "user confirms no visible penetration/collision, acceptable action order and trajectory, and no unacceptable jitter/occlusion",
        },
        "outputs": {
            "execution_marker": "results/step_30_9_execution_marker.json",
            "raw_root": "results/step_30_9_sealed_raw",
            "matrix": "results/step_30_9_sealed_matrix.json",
            "analysis": "results/step_30_9_analysis.json",
            "condition_csv": "results/step_30_9_condition_level.csv",
            "comparison_plot": "results/step_30_9_comparison.png",
            "result_audit": "results/step_30_9_result_audit.json",
            "gui_marker": "results/step_30_9_gui_execution_marker.json",
            "gui_raw": "results/step_30_9_gui_raw",
            "gui_machine_check": "results/step_30_9_gui_machine_check.json",
        },
        "step30_4_or_step30_6_or_step30_8_sealed_used_for_tuning": False,
        "video_created": False,
        "next_stop": "user_visual_review_after_machine_evidence_before_step30_completion",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_9_PROTOCOL_BUILD: FROZEN (16 paired supported + 4 faults; GUI human gate separate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
