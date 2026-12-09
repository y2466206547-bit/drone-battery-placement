#!/usr/bin/env python3
"""Audit the immutable Step30.9-C1 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/step_30_9c1_result_manifest.json"
OUTPUT = ROOT / "results/step_30_9c1_result_manifest_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step30.9-C1 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    artifacts = []
    for row in manifest["artifacts"]:
        path = ROOT / row["path"]
        passed = path.is_file() and sha256(path) == row["sha256"] and path.stat().st_size == row["bytes"]
        artifacts.append({"path": row["path"], "passed": passed})
    semantic = {
        "status_is_read_only_closeout": manifest["status"] == "complete_read_only_step30_execution_closeout_step31_user_gate",
        "step30_execution_complete": manifest["step30_execution_complete"] is True,
        "step30_acceptance_failed": manifest["step30_acceptance_passed"] is False,
        "thesis_evidence_sufficient": manifest["thesis_ai_evidence_sufficient"] is True,
        "strong_positive_not_claimed": manifest["strong_positive_method_paper_ready"] is False,
        "no_more_step30_9_recommended": manifest["additional_step30_9_recommended"] is False,
        "step31_not_authorized": manifest["step31_authorized"] is False,
        "no_training_sim_gui_video": not manifest["training_executed"] and not manifest["simulation_executed"] and not manifest["gui_opened"] and not manifest["video_created"],
        "project_sync_passed": manifest["project_sync_passed"] is True,
        "fifteen_frozen_source_hashes": len(manifest["source_hashes"]) == 15 and all(len(value) == 64 for value in manifest["source_hashes"].values()),
    }
    passed = all(row["passed"] for row in artifacts) and all(semantic.values())
    payload = {
        "schema": "step_30_9c1_result_manifest_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in artifacts) + sum(semantic.values()),
        "check_count": len(artifacts) + len(semantic),
        "manifest_sha256": sha256(MANIFEST),
        "artifact_checks": artifacts,
        "semantic_checks": semantic,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_30_9C1_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
