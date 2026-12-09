#!/usr/bin/env python3
"""Freeze the fresh Step19.17-v5 development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v5_development_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def arguments(values: list[float]) -> list:
    by, bz, px, py, yaw, mass, friction, delay = values
    return [
        "--bay-body-translation-error-mm", 0.0, by, bz,
        "--new-battery-xy-mm", px, py,
        "--new-battery-yaw-deg", yaw,
        "--battery-mass", mass,
        "--friction-scale", friction,
        "--wrist-observation-delay-ms", delay,
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v5 protocol")
    conditions = [
        ("negative_y_hysteresis", 192100, [-0.67, 0.13, 0.68, -0.46, 0.14, 0.413, 1.02, 51.0]),
        ("positive_y_hysteresis", 192101, [0.53, 0.09, 0.72, -0.47, -0.06, 0.416, 0.98, 36.0]),
        ("heavy_low_friction_fullguide", 192102, [0.62, -0.10, -0.63, 0.64, -0.22, 0.420, 0.80, 94.0]),
    ]
    cases = []
    for condition_id, seed, values in conditions:
        args = arguments(values)
        cases.append({
            "case_id": f"step19_17_v5_{condition_id}_current_analytic",
            "condition_id": condition_id,
            "condition_class": "supported",
            "physical_system": "step19_16_current_r2",
            "visual_method": "parent_preserving_r2",
            "arm": "analytic",
            "seed": seed,
            "fault": "none",
            "arguments": args,
        })
        for arm in ("analytic", "learned"):
            cases.append({
                "case_id": f"step19_17_v5_{condition_id}_candidate_{arm}",
                "condition_id": condition_id,
                "condition_class": "supported",
                "physical_system": "step19_17_v5_candidate_r2",
                "visual_method": "parent_preserving_r2",
                "arm": arm,
                "seed": seed,
                "fault": "none",
                "arguments": args,
            })
    inputs = [
        "pick_place_ik.py",
        "steps/step_19_16_visible_physical_friction_grasp.py",
        "steps/step_30_9r2_parent_preserving_reliability.py",
        "steps/step_19_17_v5_hysteretic_side_force_reliability.py",
        "tools/step_19_17_v5_hysteresis_force_control.py",
        "tools/step_30_9r2_parent_preserving_fallback.py",
        "results/step_19_17_v5_hysteresis_control_audit.json",
        "results/step_19_17_v5_definition.md",
        "results/step_19_17_development_matrix.json",
        "results/step_19_17_v2_development_matrix.json",
        "results/step_19_17_v3_development_matrix.json",
        "results/step_19_17_v4_development_matrix.json",
        "results/step_19_17_v4_force_chatter_diagnosis.json",
        "results/step_30_9r2_confirmation_matrix.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
    ]
    sources = [
        "tools/build_step_19_17_v5_development_protocol.py",
        "tools/audit_step_19_17_v5_development_protocol.py",
        "tools/run_step_19_17_v5_development_matrix.py",
        "tools/analyze_step_19_17_v5_development.py",
    ]
    payload = {
        "schema": "step_19_17_v5_development_protocol_v1",
        "date": "2026-08-25",
        "status": "frozen_before_fresh_v5_development",
        "scope": "Step19 hysteretic full-guide side-force unloading only; R2/RL/LfD unchanged",
        "candidate": {
            "contact_close_force_n": 50.0,
            "new_transport_force_n": 120.0,
            "clearance_guard_release_mm": [0.30, 0.40],
            "precenter_max_step_mm": 0.10,
            "support_unload_step_mm": 0.08,
            "load_transfer_overlap_mm": 200.0,
            "load_transfer_enable_force_n": 18.0,
            "hard_support_force_max_safe_n": 20.0,
            "side_enter_force_n": 2.0,
            "side_exit_force_n": 0.75,
            "side_imbalance_deadband_n": 0.50,
            "exit_dwell_steps": 8,
            "directional_reference_offset_mm": 0.50,
            "controlled_dual_sign_logic_audit_only": True,
            "new_true_bay_or_clearance_control": False,
            "hard_safety_threshold_change": False,
            "attachment": False,
        },
        "condition_generation": {
            "namespace": "192100-192102",
            "prior_seed_overlap_count": 0,
            "conditions_selected_before_execution": True,
            "conditions": [
                {"condition_id": condition_id, "seed": seed, "values": values}
                for condition_id, seed, values in conditions
            ],
        },
        "cases": cases,
        "planned_run_count": 9,
        "frozen_inputs": [record(item) for item in inputs],
        "frozen_sources": [record(item) for item in sources],
        "execution": {
            "headless": True,
            "max_steps": 40000,
            "timeout_s": 360,
            "completed_case_rerun_forbidden": True,
            "resume_only_absent": True,
        },
        "acceptance": {
            "candidate_complete_success": "6_of_6",
            "candidate_unsafe": 0,
            "maximum_grasp_slip_mm": 2.0,
            "maximum_absolute_contact_gap_mm": 0.20,
            "guide_crossing": 0,
            "release_latch_timeout": 0,
            "new_transport_margin_executed": "6_of_6",
            "hysteretic_controller_present": "6_of_6",
            "both_physical_unload_signs_required": False,
            "controlled_dual_sign_logic_audit_required": True,
            "baseline_outcomes_retained_without_success_requirement": True,
        },
        "frozen_inputs_policy": "all v1-v4 matrices and Step30.9-R2 confirmation remain unchanged",
        "negative_result_policy": "retain every row; no parameter, condition, threshold, denominator, learning, visual, or force-direction change after opening",
        "outputs": {
            "marker": "results/step_19_17_v5_development_execution_marker.json",
            "raw": "results/step_19_17_v5_development_raw",
            "matrix": "results/step_19_17_v5_development_matrix.json",
            "analysis": "results/step_19_17_v5_development_analysis.json",
        },
        "video_created": False,
        "next_stop": "after analysis/documentation; GUI only if accepted",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_19_17_V5_PROTOCOL: FROZEN (3 current + 6 candidate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
