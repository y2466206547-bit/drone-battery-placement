#!/usr/bin/env python3
"""Freeze the wider Step-28.4 terminal-anchor adoption-boundary protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_4_terminal_anchor_wider_adoption_protocol.json"
SAMPLING_SEED = 286601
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


def supported_rows() -> list[dict[str, Any]]:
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

    minimum_mass_index = min(
        range(SUPPORTED_COUNT),
        key=lambda index: columns["battery_mass_kg"][index][1],
    )
    maximum_friction_index = max(
        range(SUPPORTED_COUNT),
        key=lambda index: columns["friction_scale"][index][1],
    )
    columns["friction_scale"][minimum_mass_index], columns["friction_scale"][
        maximum_friction_index
    ] = (
        columns["friction_scale"][maximum_friction_index],
        columns["friction_scale"][minimum_mass_index],
    )
    maximum_mass_index = max(
        range(SUPPORTED_COUNT),
        key=lambda index: columns["battery_mass_kg"][index][1],
    )
    minimum_friction_index = min(
        range(SUPPORTED_COUNT),
        key=lambda index: columns["friction_scale"][index][1],
    )
    columns["friction_scale"][maximum_mass_index], columns["friction_scale"][
        minimum_friction_index
    ] = (
        columns["friction_scale"][minimum_friction_index],
        columns["friction_scale"][maximum_mass_index],
    )

    rows: list[dict[str, Any]] = []
    for index in range(SUPPORTED_COUNT):
        values = {
            name: round(column[index][1], 6)
            for name, column in columns.items()
        }
        strata = {name: column[index][0] for name, column in columns.items()}
        rows.append(
            {
                "condition_id": f"terminal_anchor_wider_supported_{index + 1:03d}",
                "condition_class": "supported_joint",
                "run_seed": 286701 + index,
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
    definitions = (
        (
            "physical_mount_translation",
            "--wrist-mount-translation-error-mm",
            (0.0, 0.312, -0.329),
        ),
        (
            "physical_mount_translation",
            "--wrist-mount-translation-error-mm",
            (0.0, -0.341, -0.316),
        ),
        (
            "physical_mount_rotation",
            "--wrist-mount-rpy-error-deg",
            (0.0, 0.118, -0.132),
        ),
        (
            "physical_mount_rotation",
            "--wrist-mount-rpy-error-deg",
            (0.0, -0.139, 0.116),
        ),
        (
            "reported_hand_eye_translation",
            "--hand-eye-translation-error-mm",
            (0.0, 0.319, 0.334),
        ),
        (
            "reported_hand_eye_translation",
            "--hand-eye-translation-error-mm",
            (0.0, -0.347, 0.308),
        ),
        (
            "reported_hand_eye_rotation",
            "--hand-eye-rpy-error-deg",
            (0.0, 0.121, -0.128),
        ),
        (
            "reported_hand_eye_rotation",
            "--hand-eye-rpy-error-deg",
            (0.0, -0.141, 0.114),
        ),
    )
    return [
        {
            "condition_id": (
                f"terminal_anchor_wider_fault_{fault_type}_{index % 2 + 1}"
            ),
            "condition_class": "calibration_fault",
            "fault_type": fault_type,
            "run_seed": 286801 + index,
            "arguments": [flag, *(f"{value:.3f}" for value in values)],
            "expected": "safe_precontact_rejection",
        }
        for index, (fault_type, flag, values) in enumerate(definitions)
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    conditions = [*supported_rows(), *fault_rows()]
    protocol = {
        "schema": "step_28_4_terminal_anchor_wider_adoption_protocol_v1",
        "date": "2026-08-11",
        "status": "frozen_before_terminal_anchor_wider_gpu_development",
        "purpose": (
            "fresh wider adoption-boundary test of terminal-or-existing-0250 "
            "quality anchoring after the independent 12-run targeted matrix"
        ),
        "candidate_revision": (
            "controller source differs from candidate v5 only by importing the "
            "terminal-anchor localizer; no controller trajectory or safety limit changes"
        ),
        "sampling_contract": {
            "method": (
                "fresh_deterministic_twelve_stratum_latin_hypercube_plus_two_"
                "isolated_faults_per_calibration_fault_type"
            ),
            "sampling_seed": SAMPLING_SEED,
            "supported_condition_count": SUPPORTED_COUNT,
            "calibration_fault_condition_count": 8,
            "planned_run_count": len(conditions),
            "supported_ranges": {
                name: list(bounds) for name, bounds in RANGES.items()
            },
            "fault_count_by_type": {
                "physical_mount_translation": 2,
                "physical_mount_rotation": 2,
                "reported_hand_eye_translation": 2,
                "reported_hand_eye_rotation": 2,
            },
        },
        "isolation_contract": {
            "prior_physical_outcomes_reused": False,
            "read_only_replay_reused_as_physical_outcome": False,
            "targeted_twelve_run_matrix_reused_as_physical_outcome": False,
            "fresh_condition_ids_seeds_and_vectors_required": True,
            "raw_run_overwrite_forbidden": True,
            "stop_on_first_unexpected_result": True,
        },
        "source_locks": {
            "candidate_v6": record(
                "steps/experiments/step_28_4_reliability_candidate_v6.py"
            ),
            "candidate_v5": record(
                "steps/experiments/step_28_4_reliability_candidate_v5.py"
            ),
            "terminal_anchor_localizer": record(
                "tools/step_28_4_wrist_old_battery_terminal_anchor_consensus.py"
            ),
            "dense_localizer_v2": record(
                "tools/step_28_4_wrist_old_battery_dense_consensus_v2.py"
            ),
            "dense_localizer_v1": record(
                "tools/step_28_4_wrist_old_battery_dense_consensus.py"
            ),
            "protocol_builder": record(
                "tools/build_step_28_4_terminal_anchor_wider_adoption_protocol.py"
            ),
            "protocol_auditor": record(
                "tools/audit_step_28_4_terminal_anchor_wider_adoption_protocol.py"
            ),
            "runner": record(
                "tools/run_step_28_4_terminal_anchor_wider_adoption.py"
            ),
            "replay_evaluator": record(
                "tools/evaluate_step_28_4_terminal_anchor_replay.py"
            ),
            "replay_result": record(
                "results/step_28_4_terminal_anchor_replay.json"
            ),
            "reference_audit": record(
                "results/development_archive/step_28_4_dense_reference_seed_284001/"
                "run_001/step_21_eye_in_hand_rgbd_audit.json"
            ),
            "step_28_3_formal_validation": record(
                "results/step_28_3_fresh_confirmation_validation.json"
            ),
            "first_wider_negative": record(
                "results/step_28_4_wider_candidate_development_validation_v3.json"
            ),
            "second_wider_negative": record(
                "results/step_28_4_revised_wider_development_validation_v5.json"
            ),
            "targeted_development_protocol": record(
                "results/step_28_4_terminal_anchor_development_protocol.json"
            ),
            "targeted_development_protocol_audit": record(
                "results/step_28_4_terminal_anchor_development_protocol_audit.json"
            ),
            "targeted_development_validation": record(
                "results/step_28_4_terminal_anchor_development_validation.json"
            ),
        },
        "motion_contract": {
            "added_observation_frame": False,
            "added_observation_waypoint": False,
            "added_observation_hold": False,
            "added_return_motion": False,
            "added_in_bay_search": False,
            "added_reinsert": False,
            "route_sampling_changes_robot_motion": False,
            "released_battery_pose_rewrite": False,
        },
        "frozen_safety_limits": {
            "raw_fused_y_authority_mm": 0.50,
            "terminal_anchor_consensus_mad_mm": 0.30,
            "minimum_independent_late_route_support": 1,
            "minimum_terminal_anchor_total_views": 2,
            "terminal_anchor_sources": [
                "terminal_pregrasp",
                "existing_final_route_0250",
            ],
            "z_visual_authority_mm": 0.0,
            "seat_yaw_tolerance_deg": 0.50,
            "seat_completion_modes": [
                "force_band",
                "contact_qualified_geometry",
            ],
            "force_band_stable_steps": 5,
            "contact_qualified_seat_steps": 30,
            "old_wall_margin_mm": 0.20,
            "strictly_positive_old_and_new_clearance": True,
            "all_six_forbidden_contacts_n": 0.0,
        },
        "wider_adoption_gate": {
            "all_twenty_runs_must_complete": True,
            "required_supported_success_count": 12,
            "required_fault_precontact_rejection_count": 8,
            "all_runs_must_pass_safety_gates": True,
            "all_supported_runs_require_terminal_anchor_consensus": True,
            "all_supported_runs_require_release_velocity_sync": True,
            "candidate_eligible_for_adoption_if_all_gates_pass": True,
            "candidate_adopted_by_protocol_execution_alone": False,
            "step_28_complete_by_protocol_execution_alone": False,
        },
        "conditions": conditions,
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("STEP_28_4_TERMINAL_ANCHOR_WIDER_PROTOCOL: PASS (20 fresh runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
