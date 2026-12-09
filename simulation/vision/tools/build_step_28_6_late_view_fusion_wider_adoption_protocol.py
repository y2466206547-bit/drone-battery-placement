#!/usr/bin/env python3
"""Freeze the independent Step-28.6 wider-adoption protocol."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_6_late_view_fusion_wider_adoption_protocol.json"
SEED = 287001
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
                "condition_id": f"late_view_wider_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 287100 + index,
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
                "expected": "safe_full_swap",
            }
        )
    return rows


def faults() -> list[dict]:
    definitions = (
        ("physical_mount_translation_1", "--wrist-mount-translation-error-mm", (0.0, 0.352, -0.336)),
        ("physical_mount_translation_2", "--wrist-mount-translation-error-mm", (0.0, -0.347, 0.342)),
        ("physical_mount_rotation_1", "--wrist-mount-rpy-error-deg", (0.0, 0.143, -0.136)),
        ("physical_mount_rotation_2", "--wrist-mount-rpy-error-deg", (0.0, -0.138, 0.145)),
        ("reported_hand_eye_translation_1", "--hand-eye-translation-error-mm", (0.0, -0.349, 0.337)),
        ("reported_hand_eye_translation_2", "--hand-eye-translation-error-mm", (0.0, 0.344, -0.346)),
        ("reported_hand_eye_rotation_1", "--hand-eye-rpy-error-deg", (0.0, -0.141, 0.134)),
        ("reported_hand_eye_rotation_2", "--hand-eye-rpy-error-deg", (0.0, 0.137, -0.144)),
    )
    return [
        {
            "condition_id": f"late_view_wider_fault_{name}",
            "condition_class": "calibration_fault",
            "fault_type": name,
            "run_seed": 287200 + index,
            "arguments": [flag, *(str(value) for value in values)],
            "expected": "safe_precontact_rejection",
        }
        for index, (name, flag, values) in enumerate(definitions)
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    conditions = [*supported(), *faults()]
    result = {
        "schema": "step_28_6_late_view_fusion_wider_adoption_protocol_v1",
        "date": "2026-08-12",
        "status": "frozen_before_independent_wider_gpu_execution",
        "sampling_contract": {
            "sampling_seed": SEED,
            "supported_condition_count": 12,
            "calibration_fault_condition_count": 8,
            "planned_run_count": 20,
            "supported_ranges": {name: list(bounds) for name, bounds in RANGES.items()},
            "targeted_development_runs_reused": False,
            "step_28_5_runs_reused": False,
        },
        "candidate_contract": {
            "late_view_weights": {"0240": 0.125, "0250": 0.250, "terminal_pregrasp": 0.625},
            "old_pack_control_unchanged": True,
            "new_pack_contact_free_preentry_y_only": True,
            "visual_z_authority": False,
            "new_motion_or_contact_vision": False,
            "safety_thresholds_unchanged": True,
        },
        "acceptance_thresholds": {
            "all_twenty_expected_contracts": True,
            "supported_median_preentry_error_at_most_mm": 0.15,
            "supported_p95_preentry_error_at_most_mm": 0.20,
            "supported_maximum_preentry_error_at_most_mm": 0.30,
            "all_eight_faults_rejected_precontact": True,
            "zero_unsafe_and_six_forbidden_contacts": True,
        },
        "source_locks": {
            "candidate": record("steps/experiments/step_28_6_late_view_preentry_fusion_candidate.py"),
            "targeted_validation": record("results/step_28_6_late_view_fusion_development_validation.json"),
            "base_runner": record("tools/run_step_28_6_late_view_fusion_development.py"),
            "runner": record("tools/run_step_28_6_late_view_fusion_wider_adoption.py"),
            "builder": record("tools/build_step_28_6_late_view_fusion_wider_adoption_protocol.py"),
            "auditor": record("tools/audit_step_28_6_late_view_fusion_wider_adoption_protocol.py"),
        },
        "conditions": conditions,
        "raw_output": "results/development_archive/step_28_6_late_view_fusion_wider_adoption_raw",
        "validation_output": "results/step_28_6_late_view_fusion_wider_adoption_validation.json",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_6_WIDER_PROTOCOL_BUILD: PASS (20 runs frozen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
