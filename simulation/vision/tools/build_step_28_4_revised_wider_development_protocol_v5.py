#!/usr/bin/env python3
"""Freeze revised-v5 protocol with both frozen seating completion paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import build_step_28_4_revised_wider_development_protocol as previous


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_4_revised_wider_development_protocol_v5.json"
SAMPLING_SEED = 285205


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path)}


def conditions() -> list[dict]:
    original_seed = previous.SAMPLING_SEED
    previous.SAMPLING_SEED = SAMPLING_SEED
    try:
        supported = previous.supported_rows()
        faults = previous.fault_rows()
    finally:
        previous.SAMPLING_SEED = original_seed
    for index, row in enumerate(supported):
        row["condition_id"] = f"revised_v5_supported_{index + 1:03d}"
        row["run_seed"] = 286100 + index
    for index, row in enumerate(faults):
        row["condition_id"] = f"revised_v5_fault_{row['fault_type']}_{index % 2 + 1}"
        row["run_seed"] = 286200 + index
        values = [float(value) for value in row["arguments"][1:]]
        values[1] += 0.021 + 0.001 * index
        row["arguments"] = [row["arguments"][0], *(f"{value:.3f}" for value in values)]
    return [*supported, *faults]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    rows = conditions()
    protocol = {
        "schema": "step_28_4_revised_wider_development_protocol_v5",
        "date": "2026-08-11",
        "status": "frozen_before_revised_v5_gpu_development",
        "candidate_revision": "full candidate-v4 source preserves successful Isaac initialization order and changes only the dense localizer import to v2",
        "sampling_contract": {
            "method": "fresh_deterministic_stratified_latin_hypercube_plus_isolated_faults",
            "sampling_seed": SAMPLING_SEED,
            "supported_condition_count": 12,
            "calibration_fault_condition_count": 8,
            "planned_run_count": 20,
            "supported_ranges": {name: list(bounds) for name, bounds in previous.RANGES.items()},
        },
        "isolation_contract": {
            "prior_physical_outcomes_reused": False,
            "import_only_failure_reused_as_outcome": False,
            "import_only_failure_state_sequence_empty": True,
            "fresh_condition_ids_seeds_and_vectors_required": True,
            "raw_run_overwrite_forbidden": True,
        },
        "source_locks": {
            "candidate_v2": record("steps/experiments/step_28_4_reliability_candidate_v5.py"),
            "base_candidate_v1": record("steps/experiments/step_28_4_reliability_candidate.py"),
            "dense_localizer_v2": record("tools/step_28_4_wrist_old_battery_dense_consensus_v2.py"),
            "dense_localizer_v1": record("tools/step_28_4_wrist_old_battery_dense_consensus.py"),
            "protocol_builder": record("tools/build_step_28_4_revised_wider_development_protocol.py"),
            "runner": record("tools/run_step_28_4_revised_wider_development.py"),
            "auditor": record("tools/audit_step_28_4_revised_wider_development_protocol.py"),
            "shared_executor": record("tools/run_step_28_4_candidate_development.py"),
            "wider_evaluation_helper": record("tools/run_step_28_4_wider_candidate_development.py"),
            "reference_audit": record("results/development_archive/step_28_4_dense_reference_seed_284001/run_001/step_21_eye_in_hand_rgbd_audit.json"),
            "step_28_3_formal_validation": record("results/step_28_3_fresh_confirmation_validation.json"),
            "initial_development_validation": record("results/step_28_4_candidate_development_validation.json"),
            "failed_wider_v3_validation": record("results/step_28_4_wider_candidate_development_validation_v3.json"),
            "launcher": record("tools/run_step_28_4_revised_wider_development_v5.py"),
            "candidate_v2_import_failure": record("results/step_28_4_revised_wider_development_validation.json"),
            "protocol_builder_v2": record("tools/build_step_28_4_revised_wider_development_protocol_v2.py"),
            "auditor_v2": record("tools/audit_step_28_4_revised_wider_development_protocol_v2.py"),
            "candidate_v3_duplicate_torch_failure": record("results/step_28_4_revised_wider_development_validation_v2.json"),
            "protocol_builder_v3": record("tools/build_step_28_4_revised_wider_development_protocol_v3.py"),
            "auditor_v3": record("tools/audit_step_28_4_revised_wider_development_protocol_v3.py"),
            "v3_failed_protocol_audit": record("results/step_28_4_revised_wider_development_protocol_v3_failed_audit.json"),
            "protocol_builder_v4": record("tools/build_step_28_4_revised_wider_development_protocol_v4.py"),
            "auditor_v4": record("tools/audit_step_28_4_revised_wider_development_protocol_v4.py"),
            "v4_evaluator_rejection": record("results/step_28_4_revised_wider_development_validation_v4.json"),
            "protocol_builder_v5": record("tools/build_step_28_4_revised_wider_development_protocol_v5.py"),
            "auditor_v5": record("tools/audit_step_28_4_revised_wider_development_protocol_v5.py"),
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
            "seat_completion_modes": ["force_band", "contact_qualified_geometry"],
            "force_band_stable_steps": 5,
            "contact_qualified_seat_steps": 30,
            "old_wall_margin_mm": 0.20,
            "strictly_positive_old_and_new_clearance": True,
            "all_six_forbidden_contacts_n": 0.0,
        },
        "conditions": rows,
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
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_28_4_REVISED_V5_PROTOCOL: PASS (20 fresh runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
