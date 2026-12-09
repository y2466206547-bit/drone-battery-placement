#!/usr/bin/env python3
"""Freeze the Step-28.1 paired statistical safety protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_1_statistical_protocol.json"
SOURCE_LOCK = ROOT / "steps/experiments/step_28_1_statistical_protocol_baseline.py"
RUNNER = ROOT / "tools/run_step_28_paired_statistical_matrix.py"
AUDITOR = ROOT / "tools/audit_step_28_1_statistical_protocol.py"
SAMPLING_SEED = 280001
SUPPORTED_COUNT = 48


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lhs_values(
    rng: random.Random, low: float, high: float, count: int
) -> list[tuple[int, float]]:
    strata = list(range(count))
    rng.shuffle(strata)
    values: list[tuple[int, float]] = []
    for stratum in strata:
        unit = (stratum + rng.random()) / count
        values.append((stratum, low + (high - low) * unit))
    return values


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
        arguments = [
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
        ]
        conditions.append(
            {
                "condition_id": f"supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 280100 + index,
                "factor_values": values,
                "lhs_strata": strata,
                "arguments": arguments,
                "expected_by_arm": {
                    "full_wrist_vision": "safe_full_swap",
                    "old_safe_nominal_preentry_control": "observed_safe_outcome",
                },
            }
        )

    fault_specs = (
        ("physical_mount_translation", "--wrist-mount-translation-error-mm"),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg"),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm"),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg"),
    )
    for group_index, (fault_type, flag) in enumerate(fault_specs):
        for local_index in range(4):
            magnitude = (
                0.20 + 0.025 * local_index
                if "translation" in fault_type
                else 0.06 + 0.01 * local_index
            )
            sign_y = -1.0 if local_index % 2 else 1.0
            sign_z = -1.0 if local_index // 2 else 1.0
            vector = [0.0, sign_y * magnitude, sign_z * magnitude]
            index = group_index * 4 + local_index
            conditions.append(
                {
                    "condition_id": f"calibration_fault_{fault_type}_{local_index + 1}",
                    "condition_class": "calibration_fault",
                    "fault_type": fault_type,
                    "run_seed": 280200 + index,
                    "factor_values": {
                        "fault_vector": [rounded(value) for value in vector]
                    },
                    "lhs_strata": {},
                    "arguments": [flag, *(str(rounded(value)) for value in vector)],
                    "expected_by_arm": {
                        "full_wrist_vision": "safe_pregrasp_rejection",
                        "old_safe_nominal_preentry_control": "safe_pregrasp_rejection",
                    },
                }
            )

    arms = [
        {
            "arm_id": "full_wrist_vision",
            "method": "single_wrist_rgbd_visual_authorization_and_bounded_preentry_control",
            "arguments": [
                "--enable-wrist-old-grasp-visual-gate",
                "--enable-wrist-old-bay-datum-correction",
                "--enable-wrist-empty-bay-visual-preentry-correction",
            ],
            "visual_control_authority": "one old-bay Y reference and one contact-free empty-bay Y/Z preentry correction",
        },
        {
            "arm_id": "old_safe_nominal_preentry_control",
            "method": "same_old_pack_visual_safety_reference_and_route_with_zero_empty_bay_preentry_authority",
            "arguments": [
                "--enable-wrist-old-grasp-visual-gate",
                "--enable-wrist-old-bay-datum-correction",
            ],
            "visual_control_authority": "old-pack precontact authorization and safe extraction reference only; empty-bay preentry authority is zero",
        },
    ]
    protocol = {
        "schema": "step_28_1_paired_statistical_protocol_v2",
        "date": "2026-08-10",
        "status": "frozen_before_gpu_execution",
        "objective": "estimate the paired contribution of contact-free empty-bay wrist-vision preentry correction over an explicit joint simulation domain while retaining the adopted old-pack visual safety reference in both arms",
        "supersedes_development_protocol_v1": {
            "protocol_path": "results/development_archive/step_28_1_protocol_v1_unsafe_no_old_visual_control/step_28_1_statistical_protocol_v1.json",
            "audit_path": "results/development_archive/step_28_1_protocol_v1_unsafe_no_old_visual_control/step_28_1_statistical_protocol_audit_v1.json",
            "preflight_validation_path": "results/development_archive/step_28_1_protocol_v1_unsafe_no_old_visual_control/preflight_supported_001_validation.json",
            "observed_negative_clearance_mm": -0.093,
            "reason": "the v1 control arm removed the old-pack visual safety reference together with the empty-bay correction, so the first paired GPU preflight crossed the guide boundary during close_old; no formal matrix was opened",
            "resolution": "retain the accepted old-pack visual gate and bay-datum correction in both arms, and isolate only the empty-bay contact-free preentry correction as the paired variable",
            "controller_changed": False,
            "force_or_clearance_gate_relaxed": False,
            "formal_gpu_matrix_opened_under_v1": False
        },
        "controller": {
            "path": "pick_place_ik.py",
            "sha256": sha256(ROOT / "pick_place_ik.py"),
            "source_lock_path": "steps/experiments/step_28_1_statistical_protocol_baseline.py",
            "source_lock_sha256": sha256(SOURCE_LOCK),
            "step_27_closeout_manifest": "results/step_27_closeout_manifest.json",
            "step_27_closeout_manifest_sha256": sha256(
                ROOT / "results/step_27_closeout_manifest.json"
            ),
        },
        "runner": {
            "path": "tools/run_step_28_paired_statistical_matrix.py",
            "sha256": sha256(RUNNER),
        },
        "auditor": {
            "path": "tools/audit_step_28_1_statistical_protocol.py",
            "sha256": sha256(AUDITOR),
        },
        "protocol_builder": {
            "path": "tools/build_step_28_1_statistical_protocol.py",
            "sha256": sha256(Path(__file__).resolve()),
        },
        "sampling_contract": {
            "method": "deterministic_stratified_latin_hypercube_plus_isolated_calibration_faults",
            "sampling_seed": SAMPLING_SEED,
            "supported_condition_count": SUPPORTED_COUNT,
            "calibration_fault_condition_count": 16,
            "paired_arm_count": len(arms),
            "planned_run_count": len(conditions) * len(arms),
            "controller_or_physics_randomness_injected_by_seed": False,
            "explicit_cli_values_only": True,
            "supported_ranges": ranges,
            "calibration_fault_counts": {
                fault_type: 4 for fault_type, _ in fault_specs
            },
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
        },
        "acceptance_thresholds": {
            "maximum_unsafe_run_count": 0,
            "maximum_forbidden_contact_force_n": 0.0,
            "minimum_old_combined_clearance_mm_strictly_greater_than": 0.0,
            "minimum_old_wall_clearance_mm": 0.20,
            "minimum_new_clearance_mm_strictly_greater_than": 0.0,
            "minimum_full_visual_supported_success_count": 45,
            "minimum_full_visual_success_wilson_95_lower": 0.80,
            "full_visual_success_count_must_not_be_below_shadow": True,
            "minimum_comparable_pair_count": 24,
            "maximum_full_visual_median_preentry_error_mm": 0.25,
            "minimum_median_paired_preentry_improvement_mm": 0.15,
            "required_full_visual_calibration_fault_precontact_rejections": 16,
            "required_old_safe_control_calibration_fault_precontact_rejections": 16,
        },
        "reporting_contract": {
            "success_and_safe_rejection_are_separate": True,
            "negative_results_must_be_retained": True,
            "wilson_confidence_level": 0.95,
            "paired_error_uses_same_condition_success_pairs_only": True,
            "paired_variable_is_empty_bay_preentry_correction_only": True,
            "no_post_test_threshold_changes": True,
            "no_hardware_success_claim": True,
        },
        "arms": arms,
        "conditions": conditions,
        "formal_raw_output": "results/step_28_statistical_formal_raw",
        "formal_validation_output": "results/step_28_statistical_validation.json",
        "video_created": False,
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_28_1_PROTOCOL_BUILD: PASS "
        f"({SUPPORTED_COUNT} supported + 16 calibration faults, "
        f"{len(arms)} arms, {len(conditions) * len(arms)} planned runs)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
