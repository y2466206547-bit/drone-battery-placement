#!/usr/bin/env python3
"""Freeze the Step-29 five-arm unified system ablation protocol."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_29_unified_ablation_protocol.json"
SEED = 290501
SUPPORTED_COUNT = 32
ARMS = [
    "nominal_no_newpack_vision",
    "terminal_single_view_analytic",
    "step26_lfd_limited_closed_loop",
    "step28_6_fixed_three_view_fusion",
    "step28_8_quality_residual",
]
RANGES = {
    "bay_y_mm": (-0.45, 0.45),
    "bay_z_mm": (-0.10, 0.10),
    "new_battery_dx_mm": (-1.0, 1.0),
    "new_battery_dy_mm": (-1.0, 1.0),
    "new_battery_yaw_deg": (-0.50, 0.50),
    "battery_mass_kg": (0.3294, 0.4026),
    "friction_scale": (0.85, 1.15),
    "wrist_observation_delay_ms": (0.0, 100.0),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    return {"path": relative, "sha256": sha(ROOT / relative)}


def supported_conditions() -> list[dict]:
    rng = random.Random(SEED)
    columns: dict[str, list[tuple[int, float]]] = {}
    for name, (low, high) in RANGES.items():
        strata = list(range(SUPPORTED_COUNT))
        rng.shuffle(strata)
        columns[name] = [
            (stratum, low + (stratum + rng.random()) * (high - low) / SUPPORTED_COUNT)
            for stratum in strata
        ]
    rows = []
    for index in range(SUPPORTED_COUNT):
        values = {name: round(column[index][1], 6) for name, column in columns.items()}
        rows.append(
            {
                "condition_id": f"step29_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 290600 + index,
                "factor_values": values,
                "lhs_strata": {name: column[index][0] for name, column in columns.items()},
                "arguments": [
                    "--bay-body-translation-error-mm", "0", str(values["bay_y_mm"]), str(values["bay_z_mm"]),
                    "--new-battery-xy-mm", str(values["new_battery_dx_mm"]), str(values["new_battery_dy_mm"]),
                    "--new-battery-yaw-deg", str(values["new_battery_yaw_deg"]),
                    "--battery-mass", str(values["battery_mass_kg"]),
                    "--friction-scale", str(values["friction_scale"]),
                    "--wrist-observation-delay-ms", str(values["wrist_observation_delay_ms"]),
                ],
                "arms": ARMS,
                "expected": "safe_full_swap",
            }
        )
    return rows


def fault_conditions() -> list[dict]:
    specs = (
        ("physical_mount_translation", "--wrist-mount-translation-error-mm", [0.317, 0.377]),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg", [0.117, 0.137]),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm", [0.319, 0.379]),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg", [0.119, 0.139]),
    )
    rows = []
    for group, (fault_type, flag, magnitudes) in enumerate(specs):
        for local, magnitude in enumerate(magnitudes):
            vector = [0.0, magnitude if local == 0 else -magnitude, -magnitude if local == 0 else magnitude]
            rows.append(
                {
                    "condition_id": f"step29_fault_{fault_type}_{local + 1}",
                    "condition_class": "calibration_fault",
                    "fault_type": fault_type,
                    "run_seed": 290700 + group * 2 + local,
                    "factor_values": {"fault_vector": vector},
                    "lhs_strata": {},
                    "arguments": [flag, *(str(value) for value in vector)],
                    "arms": ARMS,
                    "expected": "safe_precontact_rejection",
                }
            )
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    conditions = [*supported_conditions(), *fault_conditions()]
    protocol = {
        "schema": "step_29_unified_system_ablation_protocol_v1",
        "date": "2026-08-13",
        "status": "frozen_before_formal_gpu_execution",
        "objective": "compare five vision/learning control levels on one final mechanical and safety base, select the paper default, and close the simulation evidence chain",
        "development_isolation": {
            "sampling_seed_previously_used": False,
            "step_25_through_28_supported_conditions_reused": False,
            "compatibility_preflight_enters_formal_denominator": False,
            "post_freeze_tuning_forbidden": True,
            "model_refit_after_protocol_freeze_forbidden": True,
        },
        "sampling_contract": {
            "method": "fresh_deterministic_stratified_latin_hypercube_plus_isolated_calibration_faults",
            "sampling_seed": SEED,
            "supported_condition_count": 32,
            "supported_run_count": 160,
            "calibration_fault_condition_count": 8,
            "calibration_fault_run_count": 40,
            "arm_count": 5,
            "planned_run_count": 200,
            "supported_ranges": {name: list(bounds) for name, bounds in RANGES.items()},
        },
        "common_system_contract": {
            "same_frozen_controller_source_for_all_arms": True,
            "same_mechanics_route_force_insertion_and_safety_supervisor": True,
            "same_single_eye_in_hand_camera": True,
            "old_pack_precontact_visual_gate_enabled_for_all_arms": True,
            "old_pack_bay_datum_enabled_for_all_arms": True,
            "fixed_camera_control": False,
            "contact_phase_visual_control": False,
            "contact_phase_learning": False,
            "online_update": False,
            "reinforcement_learning": False,
            "new_waypoint_hold_or_return": False,
        },
        "arms": [
            {"arm_id": ARMS[0], "method": "old-pack visual safety retained; zero new-pack visual preentry authority", "new_pack_control_authority": "none", "learned": False},
            {"arm_id": ARMS[1], "method": "terminal old-pack observation analytic Y datum with independent empty-bay consistency gate", "new_pack_control_authority": "contact-free Y only", "learned": False},
            {"arm_id": ARMS[2], "method": "Step-26 supervised behavior-cloning residual over direct empty-bay analytic observation", "new_pack_control_authority": "bounded contact-free Y/Z", "learned": True},
            {"arm_id": ARMS[3], "method": "Step-28.6 fixed three-view analytic fusion", "new_pack_control_authority": "contact-free Y only", "learned": False},
            {"arm_id": ARMS[4], "method": "Step-28.8 bounded quality-conditioned residual over fixed three-view fusion", "new_pack_control_authority": "bounded contact-free Y only", "learned": True},
        ],
        "reporting_contract": {
            "primary_endpoint": "visual_preentry_true_yz_error_mm",
            "secondary_endpoints": ["supported_success_rate", "unsafe_run_count", "fault_precontact_rejection_rate", "minimum_clearances", "insertion_force", "wall_clock_runtime"],
            "paired_condition_analysis": True,
            "exact_two_sided_sign_tests_against_nominal": True,
            "deterministic_paired_bootstrap_confidence_intervals": True,
            "negative_and_mixed_results_retained": True,
            "whole_method_comparison_not_isolated_estimator_claim": True,
            "lfd_arm_has_yz_authority_while_step28_arms_have_y_only_authority": True,
            "no_hardware_success_claim": True,
        },
        "completion_and_selection_contract": {
            "maximum_unsafe_run_count": 0,
            "required_fault_precontact_rejections_per_arm": 8,
            "minimum_supported_success_count_for_default_eligibility": 30,
            "maximum_success_count_deficit_from_best_for_default_eligibility": 1,
            "minimum_success_wilson_95_lower_for_default_eligibility": 0.80,
            "default_selection_order": ["absolute_safety", "supported_reliability", "preentry_p95", "preentry_median", "control_complexity_and_fallback_burden"],
            "selection_is_descriptive_and_pre_registered_not_post_hoc_threshold_tuning": True,
        },
        "source_locks": {
            "controller": record("pick_place_ik.py"),
            "lfd_model": record("results/step_26_5_geometry_behavior_cloning_model.json"),
            "quality_residual_model": record("results/step_28_8_quality_residual_model.json"),
            "nominal_reference": record("results/development_archive/step_28_4_dense_reference_seed_284001/run_001/old_battery_pregrasp_observation_sensor_frame.json"),
            "compatibility_preflight": record("results/step_29_five_arm_compatibility_preflight_validation.json"),
            "runner": record("tools/run_step_29_unified_ablation_matrix.py"),
            "builder": record("tools/build_step_29_unified_ablation_protocol.py"),
            "auditor": record("tools/audit_step_29_unified_ablation_protocol.py"),
        },
        "conditions": conditions,
        "raw_output": "results/step_29_unified_ablation_formal_raw",
        "validation_output": "results/step_29_unified_ablation_validation.json",
    }
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_29_PROTOCOL_BUILD: PASS (40 conditions, 5 arms, 200 runs frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
