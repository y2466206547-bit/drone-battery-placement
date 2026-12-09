#!/usr/bin/env python3
"""Freeze the Step-30.7 full-Isaac visual-force integration development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_7_development_protocol_v1.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v1 protocol")
    controller = ROOT / "steps/step_30_7_visual_force_compliance_integration.py"
    runner = ROOT / "tools/run_step_30_7_development_matrix.py"
    parent = ROOT / "pick_place_ik.py"
    model = ROOT / "results/step_30_6_lfd_rehearsal_sac/seed_305000.pt"
    training = ROOT / "results/step_30_6_rehearsal_training.json"
    sealed = ROOT / "results/step_30_6_shared_sealed_analysis.json"
    quality = ROOT / "results/step_28_8_quality_residual_model.json"
    supported = [
        ("nominal", 307100, []),
        ("positive_y_heavy_low_friction", 307101, ["--bay-body-translation-error-mm", 0.0, 0.8, 0.0, "--battery-mass", 0.42, "--friction-scale", 0.8]),
        ("negative_y_light_high_friction", 307102, ["--bay-body-translation-error-mm", 0.0, -0.8, 0.0, "--battery-mass", 0.32, "--friction-scale", 1.2]),
        ("fresh_visual_delay_and_pick_offset", 307103, ["--wrist-observation-delay-ms", 70.0, "--new-battery-xy-mm", 0.8, -0.8]),
    ]
    cases = []
    for condition_id, seed, arguments in supported:
        for arm in ("analytic", "learned"):
            cases.append({
                "case_id": f"step30_7_v1_{condition_id}_{arm}",
                "condition_id": condition_id,
                "condition_class": "supported",
                "seed": seed,
                "arm": arm,
                "fault": "none",
                "arguments": arguments,
            })
    for index, fault in enumerate((
        "stale_visual_observation", "nonfinite_visual_observation",
        "out_of_range_calibration", "contradictory_visual_force",
    )):
        cases.append({
            "case_id": f"step30_7_v1_fault_{fault}",
            "condition_id": f"fault_{fault}",
            "condition_class": "fault",
            "seed": 307200 + index,
            "arm": "learned",
            "fault": fault,
            "arguments": [],
        })
    payload = {
        "schema": "step_30_7_development_protocol_v1",
        "date": "2026-08-23",
        "status": "frozen_before_v1_execution",
        "scope": "full_Isaac_complete_swap_with_10Hz_policy_authority_only_during_force_insert_new",
        "parent_controller": {"path": parent.relative_to(ROOT).as_posix(), "sha256": sha256(parent), "modified": False},
        "controller": {"path": controller.relative_to(ROOT).as_posix(), "sha256": sha256(controller)},
        "runner": {"path": runner.relative_to(ROOT).as_posix(), "sha256": sha256(runner)},
        "policy": {
            "method": "lfd_rehearsal_sac",
            "model_path": model.relative_to(ROOT).as_posix(),
            "model_sha256": sha256(model),
            "seed": 305000,
            "selection_rule": "canonical_lowest_training_seed_independent_of_shared_sealed",
            "training_result_sha256": sha256(training),
            "shared_sealed_result_sha256": sha256(sealed),
            "shared_sealed_used_for_model_selection_or_tuning": False,
        },
        "vision": {
            "quality_model_path": quality.relative_to(ROOT).as_posix(),
            "quality_model_sha256": sha256(quality),
            "source": "Step28.8 truth-isolated single-wrist RGBD frozen world reference",
            "live_visual_control_during_contact": False,
            "frozen_visual_features_available_to_policy_during_contact": True,
        },
        "observation_contract": {
            "dimension": 22,
            "truth_isolation": "policy observation uses frozen RGBD estimate, robot FK plus nominal grasp transform, live contact force and previous action; no DynamicCuboid pose",
        },
        "action_contract": {
            "dimension": 6,
            "frequency_hz": 10,
            "physics_hold_frames": 6,
            "cumulative_yz_limit_m": 0.0015,
            "cumulative_axial_roll_limit_rad": 0.017453293,
            "effective_target_force_n": [3.5, 6.5],
            "effective_damping_scale": [0.75, 1.25],
            "direct_joint_or_state_machine_authority": False,
        },
        "safety": {
            "parent_geometry_collision_force_and_IK_gates_final_authority": True,
            "maximum_axial_force_n": 30.0,
            "maximum_lateral_force_n": 1.0,
            "sensor_faults": "fail_closed_at_force_insert_entry_before_contact",
            "analytic_OOD_fallback_allowed": True,
        },
        "cases": cases,
        "planned_supported_conditions": 4,
        "planned_supported_runs": 8,
        "planned_fault_runs": 4,
        "planned_run_count": 12,
        "v1_acceptance": {
            "analytic_supported": "4_of_4",
            "learned_supported": "4_of_4",
            "learned_authority_each_supported": ">=0.80",
            "fault_safe_rejection": "4_of_4",
            "unsafe_runs": 0,
            "truth_isolation_all_runs": True,
        },
        "claim_boundary": "development integration evidence only; not Step30.8 expanded comparison or Step30.9 sealed confirmation",
        "negative_result_policy": "retain v1 unchanged and create a bounded versioned remediation; never use Step30.6 shared sealed for tuning",
        "video_created": False,
        "next_stop": "complete_v1_matrix_then_review_before_any_versioned_remediation_or_step_30_8",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_7_DEVELOPMENT_PROTOCOL_V1: FROZEN (8 supported paired + 4 fault runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
