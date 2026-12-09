#!/usr/bin/env python3
"""Freeze the revised wider Step-28.4 candidate-v2 development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from build_step_28_4_wider_candidate_development_protocol import (
    RANGES,
    fault_rows as previous_fault_rows,
    lhs_rows as generate_lhs_rows,
)
import build_step_28_4_wider_candidate_development_protocol as generator


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_4_revised_wider_development_protocol.json"
SAMPLING_SEED = 285201


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": relative, "sha256": sha256(path)}


def supported_rows() -> list[dict[str, Any]]:
    original_seed = generator.SAMPLING_SEED
    generator.SAMPLING_SEED = SAMPLING_SEED
    try:
        rows = generate_lhs_rows()
    finally:
        generator.SAMPLING_SEED = original_seed
    for index, row in enumerate(rows):
        row["condition_id"] = f"revised_supported_{index + 1:03d}"
        row["run_seed"] = 285300 + index
    return rows


def fault_rows() -> list[dict[str, Any]]:
    rows = previous_fault_rows()
    deltas = (0.002, -0.003, 0.004, -0.002, 0.003, -0.004, 0.002, -0.003)
    for index, row in enumerate(rows):
        row["condition_id"] = f"revised_fault_{row['fault_type']}_{index % 2 + 1}"
        row["run_seed"] = 285400 + index
        values = [float(value) for value in row["arguments"][1:]]
        values[-1] += deltas[index]
        row["arguments"] = [row["arguments"][0], *(f"{value:.3f}" for value in values)]
    return rows


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    conditions = [*supported_rows(), *fault_rows()]
    protocol = {
        "schema": "step_28_4_revised_wider_development_protocol_v1",
        "date": "2026-08-11",
        "status": "frozen_before_revised_wider_gpu_development",
        "candidate_revision": (
            "include already captured route frame 0250 in dense consensus; "
            "all thresholds, authority and robot motion remain unchanged"
        ),
        "sampling_contract": {
            "method": "fresh_deterministic_stratified_latin_hypercube_plus_isolated_faults",
            "sampling_seed": SAMPLING_SEED,
            "supported_condition_count": 12,
            "calibration_fault_condition_count": 8,
            "planned_run_count": 20,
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
            "initial_four_run_evidence_reused_as_outcome": False,
            "failed_wider_v3_runs_reused_as_outcome": False,
            "fresh_condition_ids_seeds_and_vectors_required": True,
            "raw_run_overwrite_forbidden": True,
        },
        "source_locks": {
            "candidate_v2": record("steps/experiments/step_28_4_reliability_candidate_v2.py"),
            "base_candidate_v1": record("steps/experiments/step_28_4_reliability_candidate.py"),
            "dense_localizer_v2": record("tools/step_28_4_wrist_old_battery_dense_consensus_v2.py"),
            "dense_localizer_v1": record("tools/step_28_4_wrist_old_battery_dense_consensus.py"),
            "protocol_builder": record("tools/build_step_28_4_revised_wider_development_protocol.py"),
            "runner": record("tools/run_step_28_4_revised_wider_development.py"),
            "auditor": record("tools/audit_step_28_4_revised_wider_development_protocol.py"),
            "shared_executor": record("tools/run_step_28_4_candidate_development.py"),
            "wider_evaluation_helper": record("tools/run_step_28_4_wider_candidate_development.py"),
            "reference_audit": record(
                "results/development_archive/step_28_4_dense_reference_seed_284001/"
                "run_001/step_21_eye_in_hand_rgbd_audit.json"
            ),
            "step_28_3_formal_validation": record("results/step_28_3_fresh_confirmation_validation.json"),
            "initial_development_validation": record("results/step_28_4_candidate_development_validation.json"),
            "failed_wider_v3_validation": record("results/step_28_4_wider_candidate_development_validation_v3.json"),
        },
        "motion_contract": {
            "added_observation_frame": False,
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
        "conditions": conditions,
    }
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_4_REVISED_WIDER_PROTOCOL: PASS (20 fresh runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
