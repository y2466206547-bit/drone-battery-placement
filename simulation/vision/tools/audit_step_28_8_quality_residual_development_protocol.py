#!/usr/bin/env python3
"""Independent pre-execution audit of the Step-28.8 protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_8_quality_residual_development_protocol.json"
OUTPUT = ROOT / "results/step_28_8_quality_residual_development_protocol_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    conditions = protocol["conditions"]
    supported = [row for row in conditions if row["condition_class"] == "supported_joint"]
    faults = [row for row in conditions if row["condition_class"] == "calibration_fault"]
    contract = protocol["candidate_contract"]
    checks = {
        "schema": protocol.get("schema") == "step_28_8_quality_residual_development_protocol_v1",
        "fresh_seed": protocol["sampling_contract"]["sampling_seed"] == 288801,
        "eight_unique_conditions": len(conditions) == len({row["condition_id"] for row in conditions}) == 8,
        "twelve_planned_runs": sum(len(row["arms"]) for row in conditions) == 12,
        "four_paired_supported": len(supported) == 4 and all(len(row["arms"]) == 2 for row in supported),
        "four_candidate_faults": len(faults) == 4 and all(row["arms"] == ["quality_residual_candidate"] for row in faults),
        "unique_run_seeds": len({row["run_seed"] for row in conditions}) == 8,
        "maximum_residual_0p15_mm": contract["maximum_fixed_fusion_residual_mm"] == 0.15,
        "source_hull_margin_0p05_mm": contract["source_hull_margin_mm"] == 0.05,
        "no_new_motion": contract["new_motion_state_waypoint_hold_or_return"] is False,
        "zero_z_authority": contract["visual_z_control_authority"] is False,
        "no_contact_vision": contract["contact_phase_vision"] is False,
        "old_pack_control_unchanged": contract["old_pack_grasp_and_extraction_control_unchanged"] is True,
        "fresh_raw_unopened": not (ROOT / protocol["raw_output"]).exists(),
        "validation_unopened": not (ROOT / protocol["validation_output"]).exists(),
    }
    for name, item in protocol["source_locks"].items():
        path = ROOT / item["path"]
        checks[f"source_{name}"] = path.is_file() and sha(path) == item["sha256"]
    result = {
        "schema": "step_28_8_quality_residual_development_protocol_audit_v1",
        "date": "2026-08-13",
        "protocol_sha256": sha(PROTOCOL),
        "check_count": len(checks),
        "checks": checks,
        "accepted": all(checks.values()),
        "gpu_execution_started": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_8_PROTOCOL_AUDIT: {'PASS' if result['accepted'] else 'FAIL'} ({len(checks)} checks)")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
