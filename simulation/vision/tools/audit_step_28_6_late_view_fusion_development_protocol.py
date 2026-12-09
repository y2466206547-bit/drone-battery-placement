#!/usr/bin/env python3
"""Independent pre-execution audit of the Step-28.6 development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_6_late_view_fusion_development_protocol.json"
OUTPUT = ROOT / "results/step_28_6_late_view_fusion_development_protocol_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    conditions = protocol["conditions"]
    checks = {
        "schema": protocol.get("schema") == "step_28_6_late_view_fusion_development_protocol_v1",
        "fresh_seed": protocol["sampling_contract"]["sampling_seed"] == 286801,
        "eight_runs": len(conditions) == 8,
        "four_supported": sum(row["condition_class"] == "supported_joint" for row in conditions) == 4,
        "four_faults": sum(row["condition_class"] == "calibration_fault" for row in conditions) == 4,
        "unique_ids": len({row["condition_id"] for row in conditions}) == 8,
        "unique_run_seeds": len({row["run_seed"] for row in conditions}) == 8,
        "weights_sum_one": sum(protocol["candidate_contract"]["late_view_weights"].values()) == 1.0,
        "no_new_motion": protocol["candidate_contract"]["new_motion_state_waypoint_hold_or_return"] is False,
        "zero_z_authority": protocol["candidate_contract"]["visual_z_control_authority"] is False,
        "no_contact_vision": protocol["candidate_contract"]["contact_phase_vision"] is False,
        "old_pack_control_unchanged": protocol["candidate_contract"]["old_pack_grasp_and_extraction_control_unchanged"] is True,
        "raw_unopened": not (ROOT / protocol["raw_output"]).exists(),
        "validation_unopened": not (ROOT / protocol["validation_output"]).exists(),
    }
    for name, item in protocol["source_locks"].items():
        path = ROOT / item["path"]
        checks[f"source_{name}"] = path.is_file() and sha(path) == item["sha256"]
    result = {
        "schema": "step_28_6_late_view_fusion_development_protocol_audit_v1",
        "date": "2026-08-12",
        "protocol_sha256": sha(PROTOCOL),
        "check_count": len(checks),
        "checks": checks,
        "accepted": all(checks.values()),
        "formal_gpu_execution_started": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_6_PROTOCOL_AUDIT: {'PASS' if result['accepted'] else 'FAIL'} ({len(checks)} checks)")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
