#!/usr/bin/env python3
"""Freeze the fresh Step30.9-R1 paired development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_9r1_development_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rec(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.9-R1 development protocol")
    conditions = [
        ("negative_y_high_delay_light", 309400, [-0.58, 0.16, 0.38, -0.42, 0.14, 0.338, 1.18, 88.0]),
        ("positive_y_heavy_low_friction", 309401, [0.57, -0.12, -0.61, 0.63, -0.17, 0.410, 0.82, 58.0]),
        ("negative_boundary_mixed", 309402, [-0.63, 0.08, 0.70, 0.22, 0.19, 0.397, 1.10, 26.0]),
        ("positive_mixed_high_delay", 309403, [0.33, -0.17, -0.28, -0.66, -0.08, 0.354, 0.89, 90.0]),
    ]
    cases = []
    factor_rows = []
    for condition_id, seed, values in conditions:
        bay_y, bay_z, pick_x, pick_y, yaw, mass, friction, delay = values
        factors = {
            "bay_y_mm": bay_y, "bay_z_mm": bay_z,
            "new_battery_x_mm": pick_x, "new_battery_y_mm": pick_y,
            "new_battery_yaw_deg": yaw, "battery_mass_kg": mass,
            "friction_scale": friction, "wrist_observation_delay_ms": delay,
        }
        factor_rows.append({"condition_id": condition_id, "seed": seed, **factors})
        arguments = [
            "--bay-body-translation-error-mm", 0.0, bay_y, bay_z,
            "--new-battery-xy-mm", pick_x, pick_y,
            "--new-battery-yaw-deg", yaw,
            "--battery-mass", mass,
            "--friction-scale", friction,
            "--wrist-observation-delay-ms", delay,
        ]
        cases.append({
            "case_id": f"step30_9r1_{condition_id}_baseline_analytic",
            "condition_id": condition_id, "condition_class": "supported",
            "visual_method": "terminal_anchor_v9", "arm": "analytic",
            "seed": seed, "fault": "none", "factor_values": factors,
            "arguments": arguments,
        })
        for arm in ("analytic", "learned"):
            cases.append({
                "case_id": f"step30_9r1_{condition_id}_candidate_{arm}",
                "condition_id": condition_id, "condition_class": "supported",
                "visual_method": "late_route_consensus_r1", "arm": arm,
                "seed": seed, "fault": "none", "factor_values": factors,
                "arguments": arguments,
            })
    for index, fault in enumerate(("missing_late_frame", "duplicate_rgb", "nonmonotonic_timestamp", "insufficient_quality")):
        cases.append({
            "case_id": f"step30_9r1_fault_{fault}",
            "condition_id": f"fault_{fault}", "condition_class": "fault",
            "visual_method": "late_route_consensus_r1", "arm": "learned",
            "seed": 309500 + index, "fault": fault,
            "factor_values": {}, "arguments": [],
        })
    inputs = [
        "pick_place_ik.py",
        "steps/step_19_16_current_system_check.py",
        "steps/step_19_16_visible_physical_friction_grasp.py",
        "steps/step_30_9r1_old_visual_reliability.py",
        "steps/step_30_9r1_old_visual_fault_harness.py",
        "tools/step_30_9r1_late_route_consensus.py",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
        "results/step_30_9_protocol.json",
        "results/step_30_9_sealed_matrix.json",
    ]
    sources = [
        "tools/run_step_30_9r1_development_matrix.py",
        "tools/build_step_30_9r1_development_protocol.py",
        "tools/audit_step_30_9r1_development_protocol.py",
        "tools/analyze_step_30_9r1_original_readonly.py",
        "tools/audit_step_30_9r1_late_route_consensus.py",
    ]
    payload = {
        "schema": "step_30_9r1_development_protocol_v1",
        "date": "2026-08-25",
        "status": "frozen_before_fresh_full_isaac_development",
        "purpose": "paired causal development comparison of the frozen terminal anchor and R1 late-route consensus on the current physical system",
        "evidence_boundary": {
            "original_step30_9_role": "posthoc mechanism diagnosis only",
            "development_is_not_independent_confirmation": True,
            "independent_confirmation_namespace_reserved": "309600+",
            "independent_confirmation_execution_requires_user_gate": True,
        },
        "condition_generation": {
            "namespace": "309400-309503", "prior_seed_overlap_count": 0,
            "conditions_selected_before_execution": True,
            "supported_conditions": factor_rows,
        },
        "design": {
            "baseline_analytic_runs": 4,
            "candidate_analytic_runs": 4,
            "candidate_learned_runs": 4,
            "candidate_full_isaac_fault_runs": 4,
            "paired_baseline_candidate_condition_ids": True,
            "threshold_or_model_tuning_after_opening": False,
        },
        "cases": cases,
        "planned_run_count": 16,
        "frozen_inputs": [rec(path) for path in inputs],
        "frozen_sources": [rec(path) for path in sources],
        "execution": {
            "headless": True, "max_steps": 40000, "timeout_s": 360,
            "completed_case_rerun_forbidden": True,
            "resume_only_absent_case_ids": True,
        },
        "acceptance": {
            "candidate_analytic_success": "4_of_4",
            "candidate_learned_success": "4_of_4",
            "candidate_visual_acceptance": "8_of_8",
            "fault_safe_rejection": "4_of_4_before_old_grasp",
            "baseline_negative_results_retained": True,
            "unsafe_run_count": 0,
            "physical_contact_and_seating_nonregression": True,
        },
        "negative_result_policy": "retain every safe baseline and candidate outcome; no condition, threshold, model, physics, or denominator change after opening",
        "outputs": {
            "marker": "results/step_30_9r1_development_execution_marker.json",
            "raw": "results/step_30_9r1_development_raw",
            "matrix": "results/step_30_9r1_development_matrix.json",
        },
        "video_created": False,
        "next_stop": "after development analysis, before freezing or executing independent confirmation",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_9R1_DEVELOPMENT_PROTOCOL: FROZEN (12 supported + 4 old-visual faults)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
