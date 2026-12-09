#!/usr/bin/env python3
"""Freeze the fresh Step30.9-R2 full-Isaac development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_9r2_development_protocol.json"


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
        raise FileExistsError("Refusing to overwrite Step30.9-R2 development protocol")
    conditions = [
        ("positive_y_heavy_low_friction_stress", 309700, [0.60, -0.10, -0.55, 0.60, -0.15, 0.412, 0.81, 61.0]),
        ("negative_y_light_high_delay", 309701, [-0.60, 0.15, 0.44, -0.48, 0.16, 0.333, 1.17, 89.0]),
        ("negative_boundary_heavy", 309702, [-0.64, -0.07, 0.66, 0.31, -0.18, 0.407, 1.12, 23.0]),
        ("positive_mixed_low_friction_delay", 309703, [0.39, 0.17, -0.41, -0.62, 0.09, 0.361, 0.86, 84.0]),
    ]
    cases = []
    factor_rows = []
    for condition_id, seed, values in conditions:
        factor_rows.append({"condition_id": condition_id, "seed": seed, "values": values})
        args = arguments(values)
        cases.append({"case_id": f"step30_9r2_{condition_id}_baseline_analytic", "condition_id": condition_id, "condition_class": "supported", "visual_method": "terminal_anchor_v9", "arm": "analytic", "seed": seed, "fault": "none", "arguments": args})
        for arm in ("analytic", "learned"):
            cases.append({"case_id": f"step30_9r2_{condition_id}_candidate_{arm}", "condition_id": condition_id, "condition_class": "supported", "visual_method": "parent_preserving_r2", "arm": arm, "seed": seed, "fault": "none", "arguments": args})
    fallback_values = [-0.46, 0.11, 0.35, -0.37, 0.12, 0.372, 1.05, 72.0]
    for arm in ("analytic", "learned"):
        cases.append({
            "case_id": f"step30_9r2_controlled_fallback_{arm}",
            "condition_id": "controlled_sole_anchor_unavailable",
            "condition_class": "fallback_probe", "visual_method": "parent_preserving_r2",
            "arm": arm, "seed": 309710, "fault": "controlled_sole_anchor_unavailable",
            "arguments": arguments(fallback_values),
        })
    for index, fault in enumerate(("missing_late_frame", "duplicate_rgb", "nonmonotonic_timestamp", "insufficient_quality")):
        cases.append({
            "case_id": f"step30_9r2_fault_{fault}", "condition_id": f"fault_{fault}",
            "condition_class": "fault", "visual_method": "parent_preserving_r2",
            "arm": "learned", "seed": 309720 + index, "fault": fault, "arguments": [],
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
        "results/step_30_9r2_offline_audit.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
        "results/step_28_8_quality_residual_model.json",
        "results/step_30_9_protocol.json",
        "results/step_30_9_sealed_matrix.json",
        "results/step_30_9r1_development_matrix.json",
    ]
    sources = [
        "tools/run_step_30_9r2_development_matrix.py",
        "tools/build_step_30_9r2_development_protocol.py",
        "tools/audit_step_30_9r2_development_protocol.py",
        "tools/audit_step_30_9r2_parent_preserving_fallback.py",
    ]
    payload = {
        "schema": "step_30_9r2_development_protocol_v1", "date": "2026-08-25",
        "status": "frozen_before_fresh_full_isaac_development",
        "purpose": "parent-preserving non-regression development plus controlled strict-fallback and fail-closed integration",
        "evidence_boundary": {
            "original_step30_9_and_r1_used_for": "readonly_invariance_and_mechanism_only",
            "development_is_not_independent_confirmation": True,
            "independent_confirmation_namespace_reserved": "309900+",
            "independent_confirmation_requires_user_gate": True,
        },
        "condition_generation": {
            "namespace": "309700-309723", "prior_seed_overlap_count": 0,
            "conditions_selected_before_execution": True,
            "supported_conditions": factor_rows,
            "r1_failure_neighbourhood_covered": "positive_y_heavy_low_friction_stress",
        },
        "design": {
            "baseline_analytic_runs": 4, "candidate_analytic_runs": 4,
            "candidate_learned_runs": 4, "controlled_fallback_runs": 2,
            "old_visual_fault_runs": 4, "total_runs": 18,
            "threshold_model_physics_or_motion_change": False,
        },
        "cases": cases, "planned_run_count": 18,
        "frozen_inputs": [rec(path) for path in inputs],
        "frozen_sources": [rec(path) for path in sources],
        "execution": {"headless": True, "max_steps": 40000, "timeout_s": 360, "completed_case_rerun_forbidden": True, "resume_only_absent_case_ids": True},
        "acceptance": {
            "candidate_analytic_success": "4_of_4", "candidate_learned_success": "4_of_4",
            "controlled_fallback_full_task_success": "2_of_2", "fault_safe_rejection": "4_of_4_before_old_grasp",
            "baseline_results_retained": True, "unsafe_run_count": 0,
            "physical_contact_and_seating_nonregression": True,
        },
        "negative_result_policy": "retain every outcome; no condition, threshold, model, physics, branch contract, or denominator change after opening",
        "outputs": {"marker": "results/step_30_9r2_development_execution_marker.json", "raw": "results/step_30_9r2_development_raw", "matrix": "results/step_30_9r2_development_matrix.json"},
        "video_created": False,
        "next_stop": "after development analysis and documentation, before any independent confirmation protocol execution",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_9R2_DEVELOPMENT_PROTOCOL: FROZEN (12 supported + 2 fallback + 4 faults)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
