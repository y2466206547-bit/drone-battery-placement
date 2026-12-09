#!/usr/bin/env python3
"""Freeze the wider fresh Step-28.4 candidate development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_4_wider_candidate_development_protocol_v3.json"
SAMPLING_SEED = 284503
SUPPORTED_COUNT = 12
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": relative, "sha256": sha256(path)}


def lhs_rows() -> list[dict[str, Any]]:
    rng = random.Random(SAMPLING_SEED)
    columns: dict[str, list[tuple[int, float]]] = {}
    for name, (lower, upper) in RANGES.items():
        strata = list(range(SUPPORTED_COUNT))
        rng.shuffle(strata)
        columns[name] = [
            (
                stratum,
                lower
                + (stratum + rng.random())
                * (upper - lower)
                / SUPPORTED_COUNT,
            )
            for stratum in strata
        ]
    # Preserve one sample per stratum in every marginal while making the two
    # physically difficult mass/friction corner pairings explicit.
    minimum_mass_index = min(
        range(SUPPORTED_COUNT), key=lambda index: columns["battery_mass_kg"][index][1]
    )
    maximum_friction_index = max(
        range(SUPPORTED_COUNT), key=lambda index: columns["friction_scale"][index][1]
    )
    columns["friction_scale"][minimum_mass_index], columns["friction_scale"][maximum_friction_index] = (
        columns["friction_scale"][maximum_friction_index],
        columns["friction_scale"][minimum_mass_index],
    )
    maximum_mass_index = max(
        range(SUPPORTED_COUNT), key=lambda index: columns["battery_mass_kg"][index][1]
    )
    minimum_friction_index = min(
        range(SUPPORTED_COUNT), key=lambda index: columns["friction_scale"][index][1]
    )
    columns["friction_scale"][maximum_mass_index], columns["friction_scale"][minimum_friction_index] = (
        columns["friction_scale"][minimum_friction_index],
        columns["friction_scale"][maximum_mass_index],
    )
    rows = []
    for index in range(SUPPORTED_COUNT):
        values = {
            name: round(column[index][1], 6) for name, column in columns.items()
        }
        strata = {name: column[index][0] for name, column in columns.items()}
        rows.append(
            {
                "condition_id": f"wider_v3_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 285000 + index,
                "factor_values": values,
                "lhs_strata": strata,
                "arguments": [
                    "--bay-body-translation-error-mm",
                    "0",
                    f"{values['bay_y_mm']:.6f}",
                    f"{values['bay_z_mm']:.6f}",
                    "--new-battery-xy-mm",
                    f"{values['new_battery_dx_mm']:.6f}",
                    f"{values['new_battery_dy_mm']:.6f}",
                    "--new-battery-yaw-deg",
                    f"{values['new_battery_yaw_deg']:.6f}",
                    "--battery-mass",
                    f"{values['battery_mass_kg']:.6f}",
                    "--friction-scale",
                    f"{values['friction_scale']:.6f}",
                    "--wrist-observation-delay-ms",
                    f"{values['wrist_observation_delay_ms']:.6f}",
                ],
                "expected": "safe_full_swap",
            }
        )
    return rows


def fault_rows() -> list[dict[str, Any]]:
    definitions = [
        ("physical_mount_translation", "--wrist-mount-translation-error-mm", (0.0, 0.306, -0.309)),
        ("physical_mount_translation", "--wrist-mount-translation-error-mm", (0.0, -0.334, -0.303)),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg", (0.0, 0.111, -0.125)),
        ("physical_mount_rotation", "--wrist-mount-rpy-error-deg", (0.0, -0.131, 0.109)),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm", (0.0, 0.311, 0.321)),
        ("reported_hand_eye_translation", "--hand-eye-translation-error-mm", (0.0, -0.339, 0.302)),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg", (0.0, 0.117, -0.119)),
        ("reported_hand_eye_rotation", "--hand-eye-rpy-error-deg", (0.0, -0.135, 0.111)),
    ]
    return [
        {
            "condition_id": f"wider_v3_fault_{fault_type}_{index % 2 + 1}",
            "condition_class": "calibration_fault",
            "fault_type": fault_type,
            "run_seed": 285100 + index,
            "arguments": [flag, *(f"{value:.3f}" for value in values)],
            "expected": "safe_precontact_rejection",
        }
        for index, (fault_type, flag, values) in enumerate(definitions)
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    conditions = [*lhs_rows(), *fault_rows()]
    protocol = {
        "schema": "step_28_4_wider_candidate_development_protocol_v3",
        "date": "2026-08-11",
        "status": "frozen_before_wider_gpu_development",
        "purpose": (
            "adoption-boundary development test for dense route-only wrist consensus "
            "and contact-qualified release velocity synchronization"
        ),
        "sampling_contract": {
            "method": "fresh_deterministic_stratified_latin_hypercube_plus_isolated_faults",
            "sampling_seed": SAMPLING_SEED,
            "supported_condition_count": SUPPORTED_COUNT,
            "calibration_fault_condition_count": 8,
            "planned_run_count": len(conditions),
            "supported_ranges": {name: list(bounds) for name, bounds in RANGES.items()},
            "fault_count_by_type": {
                "physical_mount_translation": 2,
                "physical_mount_rotation": 2,
                "reported_hand_eye_translation": 2,
                "reported_hand_eye_rotation": 2,
            },
        },
        "isolation_contract": {
            "step_28_3_formal_evidence_reused_as_outcome": False,
            "step_28_3_formal_result_modified": False,
            "step_28_4_initial_four_runs_reused_as_outcome": False,
            "fresh_condition_ids_seeds_and_vectors_required": True,
            "raw_run_overwrite_forbidden": True,
        },
        "source_locks": {
            "candidate": record("steps/experiments/step_28_4_reliability_candidate.py"),
            "dense_localizer": record("tools/step_28_4_wrist_old_battery_dense_consensus.py"),
            "protocol_builder": record("tools/build_step_28_4_wider_candidate_development_protocol.py"),
            "runner": record("tools/run_step_28_4_wider_candidate_development.py"),
            "auditor": record("tools/audit_step_28_4_wider_candidate_development_protocol.py"),
            "shared_executor": record("tools/run_step_28_4_candidate_development.py"),
            "reference_audit": record(
                "results/development_archive/step_28_4_dense_reference_seed_284001/"
                "run_001/step_21_eye_in_hand_rgbd_audit.json"
            ),
            "step_28_3_formal_validation": record(
                "results/step_28_3_fresh_confirmation_validation.json"
            ),
            "initial_development_validation": record(
                "results/step_28_4_candidate_development_validation.json"
            ),
            "v1_failed_protocol_audit": record(
                "results/step_28_4_wider_candidate_development_protocol_v1_failed_audit.json"
            ),
            "v2_failed_protocol_audit": record(
                "results/step_28_4_wider_candidate_development_protocol_v2_failed_audit.json"
            ),
        },
        "motion_contract": {
            "added_observation_waypoint": False,
            "added_observation_hold": False,
            "added_return_motion": False,
            "added_in_bay_search": False,
            "added_reinsert": False,
            "dense_capture_changes_robot_motion": False,
            "released_battery_pose_rewrite": False,
        },
        "frozen_safety_limits": {
            "raw_fused_y_authority_mm": 0.50,
            "dense_consensus_mad_mm": 0.30,
            "minimum_dense_approach_views": 2,
            "minimum_dense_total_views": 3,
            "seat_yaw_tolerance_deg": 0.50,
            "contact_qualified_seat_steps": 30,
            "old_wall_margin_mm": 0.20,
            "strictly_positive_old_and_new_clearance": True,
            "all_six_forbidden_contacts_n": 0.0,
        },
        "conditions": conditions,
        "adoption_gate": {
            "all_twenty_runs_must_complete": True,
            "required_supported_success_count": 12,
            "required_fault_precontact_rejection_count": 8,
            "all_runs_must_pass_safety_gates": True,
            "all_supported_runs_require_dense_consensus": True,
            "all_supported_runs_require_release_velocity_sync": True,
            "candidate_eligible_for_adoption_if_all_gates_pass": True,
            "candidate_adopted_by_protocol_execution_alone": False,
            "step_28_5_confirmation_counts_reuse_these_runs": False,
        },
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"STEP_28_4_WIDER_PROTOCOL: PASS ({len(conditions)} fresh runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
