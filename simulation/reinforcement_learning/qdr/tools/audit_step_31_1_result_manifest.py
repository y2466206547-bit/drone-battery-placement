#!/usr/bin/env python3
"""Audit every hash in the immutable Step31.1 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "step_31_1_result_manifest.json"
OUTPUT = RESULTS / "step_31_1_result_manifest_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.1 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", manifest["schema"] == "step_31_1_result_manifest_v1")
    check("complete_pending_review", manifest["status"] == "complete_pending_user_review_before_step31_2")
    check("step31_1_complete", manifest["step31_1_complete"] is True)
    check("step31_2_not_authorized", manifest["step31_2_authorized"] is False)
    check("no_execution", not any(manifest[key] for key in ["algorithm_implemented", "training_executed", "simulation_executed", "gui_or_video_executed"]))
    check("document_count", len(manifest["documents"]) == 7)
    check("artifact_count", len(manifest["artifacts"]) == 6)
    check("source_count", len(manifest["sources"]) == 5)
    check("machine_feasibility", manifest["machine_results"]["data_feasibility"] == "17_of_17")
    check("machine_contract", manifest["machine_results"]["contract_evaluation"] == "64_of_64")
    check("row_counts", manifest["machine_results"]["train_transition_rows"] == 40_634 and manifest["machine_results"]["validation_transition_rows"] == 10_545)
    check("namespace", manifest["machine_results"]["fresh_seed_namespace"] == [31_000_000, 31_999_999])
    for group in ["documents", "artifacts", "sources"]:
        for row in manifest[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_1_result_manifest_audit_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "next_gate": manifest["frozen_next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_1_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
