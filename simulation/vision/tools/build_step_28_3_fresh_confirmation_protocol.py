#!/usr/bin/env python3
"""Freeze the fresh unseen Step-28.3 paired confirmation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_3_fresh_confirmation_protocol.json"
SOURCE_LOCK = ROOT / "steps/experiments/step_28_3_fresh_confirmation_baseline.py"
RUNNER = ROOT / "tools/run_step_28_3_fresh_confirmation_matrix.py"
AUDITOR = ROOT / "tools/audit_step_28_3_fresh_confirmation_protocol.py"
SAMPLING_SEED = 283001
SUPPORTED_COUNT = 48


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lhs_values(
    rng: random.Random, low: float, high: float, count: int
) -> list[tuple[int, float]]:
    strata = list(range(count))
    rng.shuffle(strata)
    return [
        (stratum, low + (high - low) * (stratum + rng.random()) / count)
        for stratum in strata
    ]


def rounded(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    rng = random.Random(SAMPLING_SEED)
    ranges = {
        "bay_y_mm": [-0.45, 0.45],
        "bay_z_mm": [-0.10, 0.10],
        "new_battery_dx_mm": [-1.0, 1.0],
        "new_battery_dy_mm": [-1.0, 1.0],
        "new_battery_yaw_deg": [-0.5, 0.5],
        "battery_mass_kg": [0.3294, 0.4026],
        "friction_scale": [0.85, 1.15],
        "wrist_observation_delay_ms": [0.0, 100.0],
    }
    samples = {
        name: lhs_values(rng, bounds[0], bounds[1], SUPPORTED_COUNT)
        for name, bounds in ranges.items()
    }
    conditions: list[dict[str, Any]] = []
    for index in range(SUPPORTED_COUNT):
        values = {name: rounded(rows[index][1]) for name, rows in samples.items()}
        strata = {name: int(rows[index][0]) for name, rows in samples.items()}
        conditions.append(
            {
                "condition_id": f"confirm_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 283100 + index,
                "factor_values": values,
                "lhs_strata": strata,
                "arguments": [
                    "--bay-body-translation-error-mm",
                    "0",
                    str(values["bay_y_mm"]),
                    str(values["bay_z_mm"]),
                    "--new-battery-xy-mm",
                    str(values["new_battery_dx_mm"]),
                    str(values["new_battery_dy_mm"]),
                    "--new-battery-yaw-deg",
                    str(values["new_battery_yaw_deg"]),
                    "--battery-mass",
                    str(values["battery_mass_kg"]),
                    "--friction-scale",
                    str(values["friction_scale"]),
                    "--wrist-observation-delay-ms",
                    str(values["wrist_observation_delay_ms"]),
                ],
                "expected_by_arm": {
                    "safe_bay_datum_candidate": "safe_full_swap",
                    "old_safe_nominal_preentry_control": "observed_safe_outcome",
                },
            }
        )

    fault_specs = (
        ("physical_mount_translation", "--wrist-mount-translation-error-mm", [0.285, 0.315, 0.345, 0.375]),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg", [0.105, 0.115, 0.125, 0.135]),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm", [0.285, 0.315, 0.345, 0.375]),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg", [0.105, 0.115, 0.125, 0.135]),
    )
    for group_index, (fault_type, flag, magnitudes) in enumerate(fault_specs):
        for local_index, magnitude in enumerate(magnitudes):
            sign_y = -1.0 if local_index % 2 else 1.0
            sign_z = -1.0 if local_index // 2 else 1.0
            vector = [0.0, sign_y * magnitude, sign_z * magnitude]
            conditions.append(
                {
                    "condition_id": f"confirm_fault_{fault_type}_{local_index + 1}",
                    "condition_class": "calibration_fault",
                    "fault_type": fault_type,
                    "run_seed": 283200 + group_index * 4 + local_index,
                    "factor_values": {
                        "fault_vector": [rounded(value) for value in vector]
                    },
                    "lhs_strata": {},
                    "arguments": [flag, *(str(rounded(value)) for value in vector)],
                    "expected_by_arm": {
                        "safe_bay_datum_candidate": "safe_pregrasp_rejection",
                        "old_safe_nominal_preentry_control": "safe_pregrasp_rejection",
                    },
                }
            )

    arms = [
        {
            "arm_id": "safe_bay_datum_candidate",
            "method": "old_pack_visual_y_datum_with_empty_bay_consistency_gate",
            "arguments": [
                "--enable-wrist-old-grasp-visual-gate",
                "--enable-wrist-old-bay-datum-correction",
                "--enable-step28-safe-bay-datum-arbitration",
            ],
            "visual_control_authority": "one accepted old-pack world-Y bay datum before new-pack contact; empty-bay direct Y/Z and all visual Z authority are zero",
        },
        {
            "arm_id": "old_safe_nominal_preentry_control",
            "method": "same_old_pack_visual_safety_and_empty_bay_route_with_zero_new_pack_visual_preentry_authority",
            "arguments": [
                "--enable-wrist-old-grasp-visual-gate",
                "--enable-wrist-old-bay-datum-correction",
            ],
            "visual_control_authority": "old-pack precontact authorization and safe extraction reference only; new-pack preentry authority is zero",
        },
    ]
    protocol = {
        "schema": "step_28_3_fresh_paired_confirmation_protocol_v1",
        "date": "2026-08-10",
        "status": "frozen_before_formal_gpu_execution",
        "objective": "confirm the safety and paired preentry contribution of the Step-28.2 safe bay-datum arbitration on fresh unseen joint conditions",
        "development_isolation": {
            "step_27_historical_matrix_used_for_confirmation": False,
            "step_28_1_v1_conditions_used_for_confirmation": False,
            "step_28_1_v2_conditions_used_for_confirmation": False,
            "step_28_2_supported_001_used_for_confirmation": False,
            "confirmation_seed_previously_used": False,
            "post_confirmation_tuning_forbidden": True,
            "development_evidence_paths": [
                "results/development_archive/step_28_1_protocol_v1_unsafe_no_old_visual_control",
                "results/development_archive/step_28_1_protocol_v2_safe_pair_preflight",
                "results/development_archive/step_28_2_safe_datum_candidate_preflight",
            ],
        },
        "controller": {
            "path": "pick_place_ik.py",
            "sha256": sha256(ROOT / "pick_place_ik.py"),
            "source_lock_path": "steps/experiments/step_28_3_fresh_confirmation_baseline.py",
            "source_lock_sha256": sha256(SOURCE_LOCK),
            "candidate_source_lock_path": "steps/experiments/step_28_2_safe_bay_datum_arbitration_candidate.py",
            "candidate_source_lock_sha256": sha256(
                ROOT / "steps/experiments/step_28_2_safe_bay_datum_arbitration_candidate.py"
            ),
        },
        "tools": {
            "protocol_builder": {
                "path": "tools/build_step_28_3_fresh_confirmation_protocol.py",
                "sha256": sha256(Path(__file__).resolve()),
            },
            "runner": {"path": "tools/run_step_28_3_fresh_confirmation_matrix.py", "sha256": sha256(RUNNER)},
            "auditor": {"path": "tools/audit_step_28_3_fresh_confirmation_protocol.py", "sha256": sha256(AUDITOR)},
        },
        "sampling_contract": {
            "method": "fresh_deterministic_stratified_latin_hypercube_plus_isolated_calibration_faults",
            "sampling_seed": SAMPLING_SEED,
            "supported_condition_count": SUPPORTED_COUNT,
            "calibration_fault_condition_count": 16,
            "paired_arm_count": 2,
            "planned_run_count": 128,
            "controller_or_physics_randomness_injected_by_seed": False,
            "explicit_cli_values_only": True,
            "supported_ranges": ranges,
            "calibration_fault_counts": {fault_type: 4 for fault_type, _, _ in fault_specs},
        },
        "permissions": {
            "single_wrist_camera_mainline": True,
            "fixed_camera_control": False,
            "limited_learned_control": False,
            "reinforcement_learning": False,
            "online_update": False,
            "contact_phase_visual_control": False,
            "contact_phase_learning": False,
            "extra_observation_return_motion": False,
            "same_route_and_safety_supervisor_for_both_arms": True,
            "candidate_empty_bay_direct_control": False,
            "candidate_visual_z_control": False,
        },
        "acceptance_thresholds": {
            "maximum_unsafe_run_count": 0,
            "maximum_forbidden_contact_force_n": 0.0,
            "minimum_old_combined_clearance_mm_strictly_greater_than": 0.0,
            "minimum_old_wall_clearance_mm": 0.20,
            "minimum_new_clearance_mm_strictly_greater_than": 0.0,
            "minimum_candidate_supported_success_count": 45,
            "minimum_candidate_success_wilson_95_lower": 0.80,
            "candidate_success_count_must_not_be_below_control": True,
            "minimum_comparable_pair_count": 24,
            "maximum_candidate_median_preentry_error_mm": 0.15,
            "maximum_candidate_p95_preentry_error_mm": 0.20,
            "minimum_median_paired_preentry_improvement_mm": 0.10,
            "required_candidate_calibration_fault_precontact_rejections": 16,
            "required_control_calibration_fault_precontact_rejections": 16,
        },
        "reporting_contract": {
            "success_and_safe_rejection_are_separate": True,
            "negative_results_must_be_retained": True,
            "wilson_confidence_level": 0.95,
            "paired_error_uses_same_condition_success_pairs_only": True,
            "paired_variable_is_safe_bay_datum_new_pack_preentry_authority_only": True,
            "no_post_test_threshold_changes": True,
            "no_hardware_success_claim": True,
            "resumable_without_overwriting_completed_runs": True,
        },
        "arms": arms,
        "conditions": conditions,
        "formal_raw_output": "results/step_28_3_fresh_confirmation_formal_raw",
        "formal_validation_output": "results/step_28_3_fresh_confirmation_validation.json",
        "video_created": False,
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("STEP_28_3_PROTOCOL_BUILD: PASS (48 fresh supported + 16 fresh faults, 2 arms, 128 runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
