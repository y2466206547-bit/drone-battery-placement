#!/usr/bin/env python3
"""Robust read-only analysis of the complete-negative Step19.17-v1 matrix."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_development_protocol.json"
MATRIX = ROOT / "results/step_19_17_development_matrix.json"
OUTPUT = ROOT / "results/step_19_17_development_analysis_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v1 analysis v2")
    protocol = json.loads(PROTOCOL.read_text())
    matrix = json.loads(MATRIX.read_text())
    rows = matrix["runs"]
    candidate = [r for r in rows if r["physical_system"] == "step19_17_candidate_r2"]
    baseline = [r for r in rows if r["physical_system"] == "step19_16_current_r2"]
    completed_candidate = [r for r in candidate if "max_grasp_slip_mm" in r.get("metrics", {})]
    contacts = [c for r in candidate for c in r["contacts"]]
    extraction_timeouts = [r for r in candidate if "extract_old' timed out" in r["result"]]
    checks = {
        "protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "complete_9": len(rows) == 9 and matrix["complete"],
        "candidate_6": len(candidate) == 6,
        "candidate_success_6": all(r["result"] == "SUCCESS" for r in candidate),
        "candidate_valid_6": all(r["valid_run"] for r in candidate),
        "candidate_safe_6": all(r["safe"] for r in candidate),
        "completed_candidate_slip_at_most_2mm": bool(completed_candidate) and all(float(r["metrics"]["max_grasp_slip_mm"]) <= 2.0 for r in completed_candidate),
        "all_expected_contacts_present_and_gap_valid": len(contacts) == 12 and all(abs(c["signed_total_aperture_gap_mm"]) <= 0.20 for c in contacts),
        "no_latch_timeout_in_candidate": all("release_latch' timed out" not in r["result"] for r in candidate),
        "no_guide_crossing_in_candidate": all("guide boundary" not in r["result"] for r in candidate),
        "console_hashes": all(sha256(ROOT / r["console_log"]) == r["console_sha256"] for r in rows),
        "prior_confirmation_unchanged": next(x["sha256"] for x in protocol["frozen_inputs"] if x["path"] == "results/step_30_9r2_confirmation_matrix.json") == sha256(ROOT / "results/step_30_9r2_confirmation_matrix.json"),
    }
    result = {
        "schema": "step_19_17_development_analysis_v2", "date": "2026-08-25",
        "supersedes_failed_analyzer": {"path": "tools/analyze_step_19_17_development.py", "failure": "KeyError on absent terminal max_grasp_slip_mm for early-stopped negative rows"},
        "passed": all(checks.values()), "classification": "complete_negative_v1_candidate",
        "checks": checks, "aggregate": matrix["aggregate"],
        "failure_attribution": {
            "candidate_visual_precontact_rejections": sum("multiview localization" in r["result"] for r in candidate),
            "candidate_extract_old_timeouts": len(extraction_timeouts),
            "candidate_unsafe": sum(not r["safe"] for r in candidate),
            "baseline_support_overload_unsafe": sum("lower-guide support load" in r["result"] for r in baseline),
            "v1_support_unload_direction_supported": len(extraction_timeouts) >= 1 and all("release_latch' timed out" not in r["result"] for r in candidate),
            "v1_clearance_release_unreachable": len(extraction_timeouts) == 5,
        },
        "decision": {"v1_adopted": False, "same_matrix_retune_forbidden": True, "v2_requires_new_conditions": True, "recommended_v2_change": "retain enhanced support unload and 120 N transport force; restore a reachable extraction guard/release pair below the approximately 0.50 mm guide-rest clearance"},
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V1_ANALYSIS_V2: COMPLETE_NEGATIVE ({sum(checks.values())}/{len(checks)} gates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
