#!/usr/bin/env python3
"""Freeze the fresh unseen Step-28.7 post-adoption paired confirmation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_7_fresh_confirmation_protocol.json"
SOURCE_LOCK = ROOT / "steps/experiments/step_28_7_fresh_confirmation_baseline.py"
RUNNER = ROOT / "tools/run_step_28_7_fresh_confirmation_matrix.py"
AUDITOR = ROOT / "tools/audit_step_28_7_fresh_confirmation_protocol.py"
SAMPLING_SEED = 288001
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
                "condition_id": f"fusion_confirm_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 288100 + index,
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
                    "late_view_fusion_candidate": "safe_full_swap",
                    "terminal_old_pack_y_control": "observed_safe_outcome",
                },
            }
        )

    fault_specs = (
        ("physical_mount_translation", "--wrist-mount-translation-error-mm", [0.297, 0.327, 0.357, 0.387]),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg", [0.111, 0.121, 0.131, 0.141]),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm", [0.297, 0.327, 0.357, 0.387]),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg", [0.111, 0.121, 0.131, 0.141]),
    )
    for group_index, (fault_type, flag, magnitudes) in enumerate(fault_specs):
        for local_index, magnitude in enumerate(magnitudes):
            sign_y = -1.0 if local_index % 2 else 1.0
            sign_z = -1.0 if local_index // 2 else 1.0
            vector = [0.0, sign_y * magnitude, sign_z * magnitude]
            conditions.append(
                {
                    "condition_id": f"fusion_confirm_fault_{fault_type}_{local_index + 1}",
                    "condition_class": "calibration_fault",
                    "fault_type": fault_type,
                    "run_seed": 288200 + group_index * 4 + local_index,
                    "factor_values": {
                        "fault_vector": [rounded(value) for value in vector]
                    },
                    "lhs_strata": {},
                    "arguments": [flag, *(str(rounded(value)) for value in vector)],
                    "expected_by_arm": {
                        "late_view_fusion_candidate": "safe_pregrasp_rejection",
                        "terminal_old_pack_y_control": "safe_pregrasp_rejection",
                    },
                }
            )

    arms = [
        {
            "arm_id": "late_view_fusion_candidate",
            "method": "fixed_nonnegative_late_view_fusion_with_safe_bay_datum_arbitration",
            "arguments": [
                "--enable-wrist-old-grasp-visual-gate",
                "--enable-wrist-old-bay-datum-correction",
                "--enable-step28-safe-bay-datum-arbitration",
                "--enable-step28-6-late-view-preentry-fusion",
            ],
            "visual_control_authority": "fixed 0.125/0.250/0.625 fusion of existing 0240/0250/terminal old-pack Y observations before new-pack contact; empty-bay direct Y/Z and all visual Z authority are zero",
        },
        {
            "arm_id": "terminal_old_pack_y_control",
            "method": "same_adopted_reliability_and_safe_bay_datum_arbitration_with_terminal_old_pack_y_only",
            "arguments": [
                "--enable-wrist-old-grasp-visual-gate",
                "--enable-wrist-old-bay-datum-correction",
                "--enable-step28-safe-bay-datum-arbitration",
            ],
            "visual_control_authority": "accepted terminal old-pack world-Y bay datum before new-pack contact; same empty-bay consistency gate, zero direct empty-bay Y/Z and zero visual Z",
        },
    ]
    protocol = {
        "schema": "step_28_7_fresh_post_adoption_confirmation_protocol_v1",
        "date": "2026-08-12",
        "status": "frozen_before_formal_gpu_execution",
        "objective": "independently confirm the adopted Step-28.6 fixed late-view fusion and isolate its new-pack contact-free preentry-Y contribution on fresh unseen paired joint conditions",
        "development_isolation": {
            "step_27_historical_matrix_used_for_confirmation": False,
            "step_28_1_v1_conditions_used_for_confirmation": False,
            "step_28_1_v2_conditions_used_for_confirmation": False,
            "step_28_2_supported_001_used_for_confirmation": False,
            "step_28_3_conditions_or_outcomes_used_for_confirmation": False,
            "step_28_4_development_or_adoption_runs_used_for_confirmation": False,
            "step_28_5_conditions_or_outcomes_used_for_confirmation": False,
            "step_28_6_development_or_adoption_runs_used_for_confirmation": False,
            "confirmation_seed_previously_used": False,
            "post_confirmation_tuning_forbidden": True,
            "dense_nominal_reference_is_calibration_input_only": True,
            "development_evidence_paths": [
                "results/development_archive/step_28_1_protocol_v1_unsafe_no_old_visual_control",
                "results/development_archive/step_28_1_protocol_v2_safe_pair_preflight",
                "results/development_archive/step_28_2_safe_datum_candidate_preflight",
                "results/step_28_3_fresh_confirmation_validation.json",
                "results/step_28_4_closeout_summary.md",
                "results/step_28_5_fresh_confirmation_validation.json",
                "results/step_28_6_late_view_fusion_adoption_evidence.json",
            ],
        },
        "controller": {
            "path": "pick_place_ik.py",
            "sha256": sha256(ROOT / "pick_place_ik.py"),
            "source_lock_path": "steps/experiments/step_28_7_fresh_confirmation_baseline.py",
            "source_lock_sha256": sha256(SOURCE_LOCK),
            "candidate_source_lock_path": "steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py",
            "candidate_source_lock_sha256": sha256(
                ROOT / "steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"
            ),
            "historical_step_28_3_source_lock_path": "steps/experiments/step_28_3_fresh_confirmation_baseline.py",
            "historical_step_28_3_source_lock_sha256": sha256(
                ROOT / "steps/experiments/step_28_3_fresh_confirmation_baseline.py"
            ),
        },
        "tools": {
            "protocol_builder": {
                "path": "tools/build_step_28_7_fresh_confirmation_protocol.py",
                "sha256": sha256(Path(__file__).resolve()),
            },
            "runner": {"path": "tools/run_step_28_7_fresh_confirmation_matrix.py", "sha256": sha256(RUNNER)},
            "auditor": {"path": "tools/audit_step_28_7_fresh_confirmation_protocol.py", "sha256": sha256(AUDITOR)},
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
            "terminal_anchor_consensus_shared_by_both_arms": True,
            "release_velocity_sync_shared_by_both_arms": True,
            "candidate_empty_bay_direct_control": False,
            "candidate_visual_z_control": False,
            "late_view_fusion_shared_by_both_arms": False,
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
            "minimum_tail_improvement_fraction": 0.75,
            "maximum_candidate_error_over_0p20_mm_count": 4,
            "maximum_candidate_negative_improvement_count": 12,
            "required_candidate_calibration_fault_precontact_rejections": 16,
            "required_control_calibration_fault_precontact_rejections": 16,
            "required_successful_runs_with_terminal_anchor_consensus": "all",
            "required_successful_runs_with_release_velocity_sync": "all",
        },
        "reporting_contract": {
            "success_and_safe_rejection_are_separate": True,
            "negative_results_must_be_retained": True,
            "wilson_confidence_level": 0.95,
            "paired_error_uses_same_condition_success_pairs_only": True,
            "paired_variable_is_fixed_late_view_fusion_for_new_pack_preentry_y_only": True,
            "adopted_reliability_repairs_shared_by_both_arms": True,
            "historical_28_3_through_28_6_runs_excluded_from_all_denominators": True,
            "no_post_test_threshold_changes": True,
            "no_hardware_success_claim": True,
            "resumable_without_overwriting_completed_runs": True,
            "tail_counts_reported_without_substitution_for_p95_gate": True,
        },
        "arms": arms,
        "conditions": conditions,
        "formal_raw_output": "results/step_28_7_fresh_confirmation_formal_raw",
        "formal_validation_output": "results/step_28_7_fresh_confirmation_validation.json",
        "video_created": False,
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("STEP_28_7_PROTOCOL_BUILD: PASS (48 fresh supported + 16 fresh faults, 2 arms, 128 runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
