#!/usr/bin/env python3
"""Audit every file and tree in the immutable Step19.17-v10-R3 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/step_19_17_v10r3_result_manifest.json"
OUTPUT = ROOT / "results/step_19_17_v10r3_result_manifest_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path: Path) -> tuple[str, int, int]:
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file())
    total = 0
    for item in files:
        data = item.read_bytes()
        total += len(data)
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest(), len(files), total


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("R3 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks = []
    for row in manifest["artifacts"]:
        path = ROOT / row["path"]
        if row["kind"] == "file":
            passed = path.is_file() and sha256(path) == row["sha256"] and path.stat().st_size == row["bytes"]
        else:
            digest, count, size = tree(path)
            passed = path.is_dir() and digest == row["sha256"] and count == row["files"] and size == row["bytes"]
        checks.append({"path": row["path"], "passed": passed})
    semantic = {
        "status_is_partial_valid_no_adoption": manifest["status"] == "partial_valid_force_authority_established_no_candidate_adoption",
        "traditional_not_ai": manifest["step_is_traditional_physical_repair_not_ai"] is True,
        "two_valid_one_failed": manifest["r3r2_completed_valid_safe_rows"] == 2 and manifest["r3r2_failed_closed_rows"] == 1,
        "thirteen_exact_plateaus": manifest["r3r2_observed_exact_drive_plateaus"] == 13,
        "candidate_not_eligible": manifest["strict_candidate_eligible"] is False,
        "no_full_task_gui_video": not manifest["full_task_matrix_opened"] and not manifest["gui_opened"] and not manifest["video_created"],
        "no_safety_or_learning_change": not manifest["hard_safety_threshold_change"] and not manifest["learning_change"],
        "project_sync_passed": manifest["project_sync_passed"] is True,
    }
    passed = all(row["passed"] for row in checks) and all(semantic.values())
    payload = {
        "schema": "step_19_17_v10r3_result_manifest_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks) + sum(semantic.values()),
        "check_count": len(checks) + len(semantic),
        "manifest_sha256": sha256(MANIFEST),
        "artifact_checks": checks,
        "semantic_checks": semantic,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R3_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
