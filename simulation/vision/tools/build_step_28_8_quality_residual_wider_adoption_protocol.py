#!/usr/bin/env python3
"""Freeze independent wider-adoption evidence for Step 28.8."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_8_quality_residual_wider_adoption_protocol.json"
SEED = 289001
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


def supported() -> list[dict]:
    rng = random.Random(SEED)
    columns = {}
    for name, (low, high) in RANGES.items():
        strata = list(range(12))
        rng.shuffle(strata)
        columns[name] = [
            (stratum, low + (stratum + rng.random()) * (high - low) / 12.0)
            for stratum in strata
        ]
    rows = []
    for index in range(12):
        values = {name: round(column[index][1], 6) for name, column in columns.items()}
        rows.append(
            {
                "condition_id": f"quality_residual_wider_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 289100 + index,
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


def faults() -> list[dict]:
    definitions = (
        ("physical_mount_translation_1", "--wrist-mount-translation-error-mm", (0.0, 0.354, -0.338)),
        ("physical_mount_translation_2", "--wrist-mount-translation-error-mm", (0.0, -0.351, 0.344)),
        ("physical_mount_rotation_1", "--wrist-mount-rpy-error-deg", (0.0, 0.146, -0.137)),
        ("physical_mount_rotation_2", "--wrist-mount-rpy-error-deg", (0.0, -0.139, 0.147)),
        ("reported_hand_eye_translation_1", "--hand-eye-translation-error-mm", (0.0, -0.353, 0.339)),
        ("reported_hand_eye_translation_2", "--hand-eye-translation-error-mm", (0.0, 0.346, -0.349)),
        ("reported_hand_eye_rotation_1", "--hand-eye-rpy-error-deg", (0.0, -0.144, 0.136)),
        ("reported_hand_eye_rotation_2", "--hand-eye-rpy-error-deg", (0.0, 0.138, -0.146)),
    )
    return [
        {
            "condition_id": f"quality_residual_wider_fault_{name}",
            "condition_class": "calibration_fault",
            "fault_type": name,
            "run_seed": 289200 + index,
            "arguments": [flag, *(str(value) for value in values)],
            "arms": ["quality_residual_candidate"],
            "expected": "safe_precontact_rejection",
        }
        for index, (name, flag, values) in enumerate(definitions)
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    conditions = [*supported(), *faults()]
    protocol = {
        "schema": "step_28_8_quality_residual_wider_adoption_protocol_v1",
        "date": "2026-08-13",
        "status": "frozen_before_independent_wider_gpu_execution",
        "objective": "independently test Step-28.8 precision, paired benefit, failure closure, and zero-penetration safety before adoption",
        "sampling_contract": {
            "sampling_seed": SEED,
            "supported_condition_count": 12,
            "supported_paired_run_count": 24,
            "calibration_fault_run_count": 8,
            "planned_run_count": 32,
            "supported_ranges": {name: list(bounds) for name, bounds in RANGES.items()},
            "step_28_8_targeted_conditions_reused": False,
            "step_28_7_conditions_reused": False,
            "step_28_6_conditions_reused": False,
        },
        "candidate_contract": {
            "model_sha256": record("results/step_28_8_quality_residual_model.json")["sha256"],
            "maximum_fixed_fusion_residual_mm": 0.15,
            "source_hull_margin_mm": 0.05,
            "old_pack_control_unchanged": True,
            "new_pack_contact_free_preentry_y_only": True,
            "visual_z_authority": False,
            "new_motion_or_contact_vision": False,
            "safety_thresholds_unchanged": True,
        },
        "acceptance_thresholds": {
            "all_thirty_two_expected_contracts": True,
            "candidate_supported_median_error_at_most_mm": 0.15,
            "candidate_supported_p95_error_at_most_mm": 0.20,
            "candidate_supported_maximum_error_at_most_mm": 0.30,
            "candidate_p95_strictly_better_than_control": True,
            "median_paired_improvement_at_least_mm": 0.01,
            "positive_paired_improvement_count_at_least": 8,
            "negative_paired_improvement_count_at_most": 4,
            "all_eight_faults_rejected_precontact": True,
            "zero_unsafe_and_six_forbidden_contacts": True,
        },
        "source_locks": {
            "candidate": record("steps/experiments/step_28_8_quality_residual_preentry_candidate.py"),
            "control": record("steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"),
            "model": record("results/step_28_8_quality_residual_model.json"),
            "targeted_validation": record("results/step_28_8_quality_residual_development_validation.json"),
            "base_runner": record("tools/run_step_28_8_quality_residual_development.py"),
            "runner": record("tools/run_step_28_8_quality_residual_wider_adoption.py"),
            "builder": record("tools/build_step_28_8_quality_residual_wider_adoption_protocol.py"),
            "auditor": record("tools/audit_step_28_8_quality_residual_wider_adoption_protocol.py"),
        },
        "conditions": conditions,
        "raw_output": "results/development_archive/step_28_8_quality_residual_wider_adoption_raw",
        "validation_output": "results/step_28_8_quality_residual_wider_adoption_validation.json",
    }
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_8_WIDER_PROTOCOL_BUILD: PASS (32 paired/fault runs frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
