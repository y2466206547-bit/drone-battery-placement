#!/usr/bin/env python3
"""Audit the final v2 Step19.17-v10 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/step_19_17_v10_result_manifest_v2.json"
OUTPUT = ROOT / "results/step_19_17_v10_result_manifest_audit_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(candidate for candidate in path.rglob("*") if candidate.is_file()):
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(item.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite v10 v2 manifest audit")
    manifest = json.loads(MANIFEST.read_text())
    v1_audit = json.loads((ROOT / "results/step_19_17_v10_result_manifest_audit.json").read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("manifest_schema_v2", manifest["schema"] == "step_19_17_v10_result_manifest_v2")
    check("negative_integration_status", manifest["status"] == "complete_negative_integration_contract_unreachable")
    check("step_closed_without_full_task", manifest["step_complete"] and not manifest["full_task_candidate_opened"])
    check("no_gui_video_learning_or_safety_change", not any((manifest["gui_opened"], manifest["video_created"], manifest["learning_change"], manifest["hard_safety_threshold_change"])))
    check("v10_zero_physical_samples", manifest["initial_v10"]["physical_samples"] == 0)
    check("r1_six_safe_zero_adaptation", manifest["v10r1"]["completed_valid_safe_rows"] == 6 and manifest["v10r1"]["adaptive_reduction_executed_rows"] == 0)
    check("not_candidate_eligible", not manifest["v10r1"]["candidate_probe_eligible"])
    check("sync_v2_passed", manifest["project_sync_passed"])
    check("v1_failure_retained", v1_audit["passed_count"] == 11 and v1_audit["check_count"] == 12 and not v1_audit["passed"])
    check("audit_correction_changes_no_project_content", not manifest["audit_correction"]["v2_physical_or_controller_change"] and not manifest["audit_correction"]["v2_document_change"])
    check("artifact_count_43", len(manifest["artifacts"]) == 43)
    hashes_match = True
    sizes_match = True
    for record in manifest["artifacts"]:
        path = ROOT / record["path"]
        hashes_match = hashes_match and path.exists() and (tree_hash(path) if record["kind"] == "tree" else sha256(path)) == record["sha256"]
        if record["kind"] == "file":
            sizes_match = sizes_match and path.stat().st_size == record["bytes"]
        else:
            files = [item for item in path.rglob("*") if item.is_file()]
            sizes_match = sizes_match and len(files) == record["files"] and sum(item.stat().st_size for item in files) == record["bytes"]
    check("all_hashes_match", hashes_match)
    check("all_sizes_match", sizes_match)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v10_result_manifest_audit_v2",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "manifest_sha256": sha256(MANIFEST),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10_RESULT_MANIFEST_AUDIT_V2: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

