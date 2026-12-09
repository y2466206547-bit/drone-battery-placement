#!/usr/bin/env python3
"""Audit Step-28.8 wider-adoption protocol before GPU execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_8_quality_residual_wider_adoption_protocol.json"
OUTPUT = ROOT / "results/step_28_8_quality_residual_wider_adoption_protocol_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    rows = protocol["conditions"]
    supported = [row for row in rows if row["condition_class"] == "supported_joint"]
    faults = [row for row in rows if row["condition_class"] == "calibration_fault"]
    sampling = protocol["sampling_contract"]
    contract = protocol["candidate_contract"]
    thresholds = protocol["acceptance_thresholds"]
    checks = {
        "schema": protocol.get("schema") == "step_28_8_quality_residual_wider_adoption_protocol_v1",
        "fresh_seed": sampling["sampling_seed"] == 289001,
        "twenty_conditions": len(rows) == 20,
        "thirty_two_planned_runs": sum(len(row["arms"]) for row in rows) == 32 == sampling["planned_run_count"],
        "twelve_paired_supported": len(supported) == 12 and all(len(row["arms"]) == 2 for row in supported),
        "eight_candidate_faults": len(faults) == 8 and all(row["arms"] == ["quality_residual_candidate"] for row in faults),
        "unique_ids": len({row["condition_id"] for row in rows}) == 20,
        "unique_seeds": len({row["run_seed"] for row in rows}) == 20,
        "no_prior_condition_reuse": sampling["step_28_8_targeted_conditions_reused"] is False and sampling["step_28_7_conditions_reused"] is False and sampling["step_28_6_conditions_reused"] is False,
        "maximum_residual_0p15_mm": contract["maximum_fixed_fusion_residual_mm"] == 0.15,
        "source_hull_margin_0p05_mm": contract["source_hull_margin_mm"] == 0.05,
        "old_pack_unchanged": contract["old_pack_control_unchanged"] is True,
        "y_only": contract["new_pack_contact_free_preentry_y_only"] is True and contract["visual_z_authority"] is False,
        "no_new_motion_or_contact_vision": contract["new_motion_or_contact_vision"] is False,
        "precision_thresholds_frozen": thresholds["candidate_supported_median_error_at_most_mm"] == 0.15 and thresholds["candidate_supported_p95_error_at_most_mm"] == 0.20 and thresholds["candidate_supported_maximum_error_at_most_mm"] == 0.30,
        "paired_thresholds_frozen": thresholds["median_paired_improvement_at_least_mm"] == 0.01 and thresholds["positive_paired_improvement_count_at_least"] == 8 and thresholds["negative_paired_improvement_count_at_most"] == 4,
        "raw_unopened": not (ROOT / protocol["raw_output"]).exists(),
        "validation_unopened": not (ROOT / protocol["validation_output"]).exists(),
    }
    for name, item in protocol["source_locks"].items():
        path = ROOT / item["path"]
        checks[f"source_{name}"] = path.is_file() and sha(path) == item["sha256"]
    result = {
        "schema": "step_28_8_quality_residual_wider_adoption_protocol_audit_v1",
        "date": "2026-08-13",
        "protocol_sha256": sha(PROTOCOL),
        "check_count": len(checks),
        "checks": checks,
        "accepted": all(checks.values()),
        "gpu_execution_started": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_8_WIDER_PROTOCOL_AUDIT: {'PASS' if result['accepted'] else 'FAIL'} ({len(checks)} checks)")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
