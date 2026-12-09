#!/usr/bin/env python3
"""Freeze fresh paired GPU development for the Step-28.8 estimator."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_8_quality_residual_development_protocol.json"
SEED = 288801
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
        strata = list(range(4))
        rng.shuffle(strata)
        columns[name] = [
            (stratum, low + (stratum + rng.random()) * (high - low) / 4.0)
            for stratum in strata
        ]
    rows = []
    for index in range(4):
        values = {name: round(column[index][1], 6) for name, column in columns.items()}
        rows.append(
            {
                "condition_id": f"quality_residual_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 288900 + index,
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
        ("physical_mount_translation", "--wrist-mount-translation-error-mm", (0.0, 0.343, -0.327)),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg", (0.0, 0.134, -0.139)),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm", (0.0, -0.337, 0.334)),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg", (0.0, -0.136, 0.127)),
    )
    return [
        {
            "condition_id": f"quality_residual_fault_{name}",
            "condition_class": "calibration_fault",
            "fault_type": name,
            "run_seed": 288950 + index,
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
        "schema": "step_28_8_quality_residual_development_protocol_v1",
        "date": "2026-08-13",
        "status": "frozen_before_fresh_gpu_development",
        "objective": "test whether a dual-bounded quality residual improves the Step-28.6 pre-entry tail while retaining the complete safety boundary",
        "sampling_contract": {
            "sampling_seed": SEED,
            "supported_condition_count": 4,
            "supported_paired_run_count": 8,
            "calibration_fault_run_count": 4,
            "planned_run_count": 12,
            "supported_ranges": {name: list(bounds) for name, bounds in RANGES.items()},
            "all_condition_ids_seeds_and_vectors_fresh": True,
        },
        "candidate_contract": {
            "model_sha256": record("results/step_28_8_quality_residual_model.json")["sha256"],
            "maximum_fixed_fusion_residual_mm": 0.15,
            "source_hull_margin_mm": 0.05,
            "old_pack_grasp_and_extraction_control_unchanged": True,
            "new_pack_contact_free_preentry_y_only": True,
            "visual_z_control_authority": False,
            "new_motion_state_waypoint_hold_or_return": False,
            "contact_phase_vision": False,
            "all_existing_safety_gates_unchanged": True,
        },
        "acceptance_thresholds": {
            "all_twelve_expected_contracts": True,
            "zero_unsafe_runs": True,
            "all_six_forbidden_contacts_zero": True,
            "candidate_supported_error_each_at_most_mm": 0.30,
            "candidate_supported_median_error_at_most_mm": 0.15,
            "candidate_supported_p95_error_at_most_mm": 0.20,
            "median_paired_improvement_at_least_mm": 0.01,
            "all_faults_rejected_precontact": True,
        },
        "source_locks": {
            "candidate": record("steps/experiments/step_28_8_quality_residual_preentry_candidate.py"),
            "control": record("steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"),
            "model": record("results/step_28_8_quality_residual_model.json"),
            "shadow_evaluation": record("results/step_28_8_quality_residual_shadow_evaluation.json"),
            "builder": record("tools/build_step_28_8_quality_residual_development_protocol.py"),
            "auditor": record("tools/audit_step_28_8_quality_residual_development_protocol.py"),
            "runner": record("tools/run_step_28_8_quality_residual_development.py"),
        },
        "conditions": conditions,
        "raw_output": "results/development_archive/step_28_8_quality_residual_development_raw",
        "validation_output": "results/step_28_8_quality_residual_development_validation.json",
    }
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_8_PROTOCOL_BUILD: PASS (12 fresh paired/fault runs frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
