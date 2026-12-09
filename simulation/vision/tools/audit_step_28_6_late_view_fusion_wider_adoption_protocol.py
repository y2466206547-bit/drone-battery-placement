#!/usr/bin/env python3
"""Audit the frozen Step-28.6 wider-adoption protocol before GPU execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_6_late_view_fusion_wider_adoption_protocol.json"
OUTPUT = ROOT / "results/step_28_6_late_view_fusion_wider_adoption_protocol_audit.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    rows = protocol["conditions"]
    checks = {
        "schema": protocol.get("schema") == "step_28_6_late_view_fusion_wider_adoption_protocol_v1",
        "fresh_seed": protocol["sampling_contract"]["sampling_seed"] == 287001,
        "twenty_rows": len(rows) == 20,
        "twelve_supported": sum(row["condition_class"] == "supported_joint" for row in rows) == 12,
        "eight_faults": sum(row["condition_class"] == "calibration_fault" for row in rows) == 8,
        "unique_ids": len({row["condition_id"] for row in rows}) == 20,
        "unique_seeds": len({row["run_seed"] for row in rows}) == 20,
        "no_reuse": protocol["sampling_contract"]["targeted_development_runs_reused"] is False and protocol["sampling_contract"]["step_28_5_runs_reused"] is False,
        "weights_sum_one": sum(protocol["candidate_contract"]["late_view_weights"].values()) == 1.0,
        "old_pack_unchanged": protocol["candidate_contract"]["old_pack_control_unchanged"] is True,
        "y_only": protocol["candidate_contract"]["new_pack_contact_free_preentry_y_only"] is True and protocol["candidate_contract"]["visual_z_authority"] is False,
        "no_new_motion": protocol["candidate_contract"]["new_motion_or_contact_vision"] is False,
        "thresholds": protocol["acceptance_thresholds"]["supported_median_preentry_error_at_most_mm"] == 0.15 and protocol["acceptance_thresholds"]["supported_p95_preentry_error_at_most_mm"] == 0.20 and protocol["acceptance_thresholds"]["supported_maximum_preentry_error_at_most_mm"] == 0.30,
        "raw_unopened": not (ROOT / protocol["raw_output"]).exists(),
        "validation_unopened": not (ROOT / protocol["validation_output"]).exists(),
    }
    for name, item in protocol["source_locks"].items():
        path = ROOT / item["path"]
        checks[f"source_{name}"] = path.is_file() and sha(path) == item["sha256"]
    result = {"schema": "step_28_6_late_view_fusion_wider_adoption_protocol_audit_v1", "date": "2026-08-12", "protocol_sha256": sha(PROTOCOL), "check_count": len(checks), "checks": checks, "accepted": all(checks.values()), "gpu_execution_started": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_28_6_WIDER_PROTOCOL_AUDIT: {'PASS' if result['accepted'] else 'FAIL'} ({len(checks)} checks)")
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
