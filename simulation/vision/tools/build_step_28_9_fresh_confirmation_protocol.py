#!/usr/bin/env python3
"""Freeze the fresh Step-28.9 post-adoption confirmation protocol."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_9_fresh_confirmation_protocol.json"
SEED = 289501
SUPPORTED_COUNT = 48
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
                "condition_id": f"quality_residual_confirm_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 289600 + index,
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
                "arms": ["quality_residual_candidate", "step_28_6_fixed_fusion_control"],
                "expected": "safe_full_swap",
            }
        )
    return rows


def fault_conditions() -> list[dict]:
    specs = (
        ("physical_mount_translation", "--wrist-mount-translation-error-mm", [0.303, 0.333, 0.363, 0.393]),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg", [0.113, 0.123, 0.133, 0.143]),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm", [0.306, 0.336, 0.366, 0.396]),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg", [0.114, 0.124, 0.134, 0.144]),
    )
    rows = []
    for group, (fault_type, flag, magnitudes) in enumerate(specs):
        for local, magnitude in enumerate(magnitudes):
            y_sign = -1.0 if local % 2 else 1.0
            z_sign = -1.0 if local // 2 else 1.0
            vector = [0.0, round(y_sign * magnitude, 6), round(z_sign * magnitude, 6)]
            rows.append(
                {
                    "condition_id": f"quality_residual_confirm_fault_{fault_type}_{local + 1}",
                    "condition_class": "calibration_fault",
                    "fault_type": fault_type,
                    "run_seed": 289700 + group * 4 + local,
                    "factor_values": {"fault_vector": vector},
                    "lhs_strata": {},
                    "arguments": [flag, *(str(value) for value in vector)],
                    "arms": ["quality_residual_candidate", "step_28_6_fixed_fusion_control"],
                    "expected": "safe_precontact_rejection",
                }
            )
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    conditions = [*supported_conditions(), *fault_conditions()]
    protocol = {
        "schema": "step_28_9_fresh_post_adoption_confirmation_protocol_v1",
        "date": "2026-08-13",
        "status": "frozen_before_formal_gpu_execution",
        "objective": "independently confirm the adopted Step-28.8 bounded quality residual on unseen paired supported conditions and calibration faults",
        "development_isolation": {
            "sampling_seed_previously_used": False,
            "step_28_3_through_28_8_conditions_reused": False,
            "development_or_adoption_runs_enter_confirmation_denominator": False,
            "post_confirmation_tuning_forbidden": True,
            "model_refit_after_protocol_freeze_forbidden": True,
        },
        "sampling_contract": {
            "method": "fresh_deterministic_stratified_latin_hypercube_plus_isolated_calibration_faults",
            "sampling_seed": SEED,
            "supported_condition_count": 48,
            "supported_paired_run_count": 96,
            "calibration_fault_condition_count": 16,
            "calibration_fault_paired_run_count": 32,
            "planned_run_count": 128,
            "supported_ranges": {name: list(bounds) for name, bounds in RANGES.items()},
        },
        "candidate_contract": {
            "maximum_fixed_fusion_residual_mm": 0.15,
            "source_hull_margin_mm": 0.05,
            "old_pack_control_unchanged": True,
            "new_pack_contact_free_preentry_y_only": True,
            "visual_z_authority": False,
            "new_motion_or_contact_vision": False,
            "safety_thresholds_unchanged": True,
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
            "maximum_candidate_preentry_error_mm": 0.30,
            "candidate_p95_must_be_strictly_better_than_control": True,
            "minimum_median_paired_preentry_improvement_mm": 0.01,
            "minimum_positive_paired_improvement_count": 36,
            "maximum_negative_paired_improvement_count": 12,
            "maximum_candidate_error_over_0p20_mm_count": 4,
            "required_candidate_calibration_fault_precontact_rejections": 16,
            "required_control_calibration_fault_precontact_rejections": 16,
        },
        "source_locks": {
            "candidate": record("steps/experiments/step_28_8_quality_residual_preentry_adopted.py"),
            "control": record("steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"),
            "model": record("results/step_28_8_quality_residual_model.json"),
            "adoption_evidence": record("results/step_28_8_quality_residual_adoption_evidence.json"),
            "runner": record("tools/run_step_28_9_fresh_confirmation_matrix.py"),
            "builder": record("tools/build_step_28_9_fresh_confirmation_protocol.py"),
            "auditor": record("tools/audit_step_28_9_fresh_confirmation_protocol.py"),
        },
        "conditions": conditions,
        "raw_output": "results/step_28_9_fresh_confirmation_formal_raw",
        "validation_output": "results/step_28_9_fresh_confirmation_validation.json",
    }
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_9_PROTOCOL_BUILD: PASS (64 conditions, 128 paired runs frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
