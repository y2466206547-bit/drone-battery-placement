#!/usr/bin/env python3
"""Audit the final Step19.17-v10-R2 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/step_19_17_v10r2_result_manifest.json"
OUTPUT = ROOT / "results/step_19_17_v10r2_result_manifest_audit.json"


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
        raise FileExistsError("refusing to overwrite R2 manifest audit")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("correct_step", manifest["step"] == "Step19.17-v10-R2")
    check("traditional_not_ai", manifest["step_is_traditional_physical_repair_not_ai"])
    check("complete_negative", manifest["status"] == "complete_negative_no_full_task_advancement")
    check("six_valid_four_safe", manifest["valid_rows"] == 6 and manifest["safe_50mm_rows"] == 4)
    check("candidate_two_safe_two_execute", manifest["adaptive_safe_50mm"] == 2 and manifest["adaptive_reduction_executed_rows"] == 2)
    check("candidate_not_eligible", not manifest["candidate_probe_eligible"])
    check("no_full_task_gui_video", not any((manifest["full_task_matrix_opened"], manifest["gui_opened"], manifest["video_created"])))
    check("no_safety_or_learning_change", not manifest["hard_safety_threshold_change"] and not manifest["learning_change"])
    check("sync_passed", manifest["project_sync_passed"])
    check("classification_preserves_signal_and_proxy_defect", "directional_wall_load_signal" in manifest["analysis_classification"] and "invalid_dynamic_normal_proxy" in manifest["analysis_classification"])
    check("artifact_count_27", len(manifest["artifacts"]) == 27)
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
        "schema": "step_19_17_v10r2_result_manifest_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "manifest_sha256": sha256(MANIFEST),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R2_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

