#!/usr/bin/env python3
"""Audit every hash and boundary in the Step31.7 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "step_31_7_result_manifest.json"
OUTPUT = RESULTS / "step_31_7_result_manifest_audit.json"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.7 manifest audit already exists")
    manifest = json.loads(MANIFEST.read_text())
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", manifest["schema"] == "step_31_7_result_manifest_v1")
    check("status", manifest["status"] == "paper_evidence_package_complete_pending_user_content_review")
    check("counts", len(manifest["documents"]) == 6 and len(manifest["artifacts"]) == 13 and len(manifest["sources"]) == 8 and len(manifest["frozen_inputs"]) == 15)
    check("machine_counts", manifest["machine_results"]["comparison_arm_count"] == 8 and manifest["machine_results"]["claim_count"] == 6)
    check("sealed_counts", manifest["machine_results"]["qdr_success"] == 943 and manifest["machine_results"]["teacher_success"] == 959)
    check("mechanism", manifest["primary_supported_mechanism"] == "demonstration_transition_critic_warm_start_and_replay")
    check("negative_results", manifest["negative_results_retained"] == ["teacher_reliability_noninferiority_failed", "q_filter_overall_advantage_not_supported"])
    check("no_execution", manifest["training_simulation_full_isaac_gui_video_or_real_robot_executed"] is False)
    check("no_rerun_or_31_6", manifest["step31_5_rerun_allowed"] is False and manifest["step31_6_executed"] is False)
    check("user_gate", manifest["next_gate"].startswith("user_review"))
    for group in ["documents", "artifacts", "sources", "frozen_inputs"]:
        for row in manifest[group]:
            path = ROOT / row["path"]
            check(f"exists_{row['path']}", path.is_file())
            check(f"bytes_{row['path']}", path.stat().st_size == row["bytes"])
            check(f"sha256_{row['path']}", hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"])
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_7_result_manifest_audit_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "next_gate": manifest["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_7_RESULT_MANIFEST_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
