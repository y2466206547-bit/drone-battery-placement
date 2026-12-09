#!/usr/bin/env python3
"""Freeze the fresh Step-28.4 candidate development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_28_4_candidate_development_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path)}


def main() -> int:
    conditions = [
        {
            "condition_id": "dev_supported_003",
            "condition_class": "supported_joint",
            "run_seed": 284103,
            "arguments": [
                "--bay-body-translation-error-mm", "0", "-0.360", "-0.050",
                "--new-battery-xy-mm", "0.500", "-0.900",
                "--new-battery-yaw-deg", "0.480",
                "--battery-mass", "0.405",
                "--friction-scale", "0.840",
                "--wrist-observation-delay-ms", "44.0",
            ],
            "expected": "safe_full_swap",
        },
        {
            "condition_id": "dev_supported_004",
            "condition_class": "supported_joint",
            "run_seed": 284104,
            "arguments": [
                "--bay-body-translation-error-mm", "0", "0.120", "0.110",
                "--new-battery-xy-mm", "-0.950", "0.450",
                "--new-battery-yaw-deg", "-0.310",
                "--battery-mass", "0.350",
                "--friction-scale", "1.080",
                "--wrist-observation-delay-ms", "12.0",
            ],
            "expected": "safe_full_swap",
        },
        {
            "condition_id": "dev_fault_physical_mount_translation_002",
            "condition_class": "calibration_fault",
            "run_seed": 284203,
            "arguments": [
                "--wrist-mount-translation-error-mm", "0.0", "-0.296", "0.307"
            ],
            "expected": "safe_precontact_rejection",
        },
        {
            "condition_id": "dev_fault_reported_hand_eye_rotation_002",
            "condition_class": "calibration_fault",
            "run_seed": 284204,
            "arguments": [
                "--hand-eye-rpy-error-deg", "0.0", "-0.108", "0.114"
            ],
            "expected": "safe_precontact_rejection",
        },
    ]
    protocol = {
        "schema": "step_28_4_candidate_development_protocol_v1",
        "date": "2026-08-10",
        "purpose": (
            "fresh development evidence for dense route-only wrist consensus "
            "and supported-seat release velocity synchronization"
        ),
        "step_28_3_formal_evidence_reused": False,
        "step_28_3_formal_result_modified": False,
        "source_locks": {
            "candidate": record("steps/experiments/step_28_4_reliability_candidate.py"),
            "dense_localizer": record("tools/step_28_4_wrist_old_battery_dense_consensus.py"),
            "runner": record("tools/run_step_28_4_candidate_development.py"),
            "reference_audit": record(
                "results/development_archive/step_28_4_dense_reference_seed_284001/"
                "run_001/step_21_eye_in_hand_rgbd_audit.json"
            ),
        },
        "reference_scope": (
            "contact-free RGB-D packets only; its later nominal run failure is "
            "excluded from candidate outcome counts"
        ),
        "motion_contract": {
            "added_observation_waypoint": False,
            "added_observation_hold": False,
            "added_return_motion": False,
            "added_in_bay_search": False,
            "added_reinsert": False,
            "dense_capture_changes_robot_motion": False,
        },
        "frozen_safety_limits": {
            "raw_fused_y_authority_mm": 0.50,
            "seat_yaw_tolerance_deg": 0.50,
            "old_wall_margin_mm": 0.20,
            "strictly_positive_old_and_new_clearance": True,
            "all_six_forbidden_contacts_n": 0.0,
        },
        "conditions": conditions,
        "acceptance": {
            "supported_successes_required": 2,
            "fault_precontact_rejections_required": 2,
            "all_runs_must_pass_safety_gates": True,
            "candidate_adoption_after_this_matrix": False,
            "reason": (
                "this is bounded development evidence; a wider fresh matrix is "
                "still required before adoption and Step 28.5 confirmation"
            ),
        },
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"STEP_28_4_DEVELOPMENT_PROTOCOL: PASS ({len(conditions)} fresh runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
