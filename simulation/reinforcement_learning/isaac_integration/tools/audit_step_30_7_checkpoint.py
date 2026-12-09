#!/usr/bin/env python3
"""Audit the completed Step 30.7 stop point and traceability manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    manifest = json.loads((ROOT / "results/step_30_7_manifest.json").read_text(encoding="utf-8"))
    evidence = json.loads((ROOT / "results/step_30_7_composite_evidence.json").read_text(encoding="utf-8"))
    closeout = json.loads((ROOT / "results/step_30_7_closeout_audit.json").read_text(encoding="utf-8"))
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise AssertionError(message)

    require(manifest["schema"] == "step_30_7_manifest_v1", "schema")
    require(manifest["status"] == "complete_development_integration_pending_user_review", "status")
    require(manifest["step_30_7_complete"] is True, "step30.7 completion")
    require(manifest["step_30_complete"] is False, "Step30 premature completion")
    require(manifest["full_isaac_policy_execution"] is True, "full Isaac evidence")
    require(manifest["parent_controller_modified"] is False, "parent controller")
    require(manifest["video_created"] is False, "video")
    require(manifest["negative_evidence_preserved"] is True, "negative evidence")
    require(manifest["step30_6_shared_sealed_used_for_tuning"] is False, "sealed isolation")
    require(manifest["composite_is_single_sealed_matrix"] is False, "composite boundary")
    require(manifest["next_stop"] == "user_review_before_step_30_8", "stop")
    require(evidence["step30_7_acceptance"]["passed"] is True, "acceptance")
    require(evidence["accepted_composite"]["supported_success_count"] == 8, "supported")
    require(evidence["accepted_composite"]["fault_safe_rejection_count"] == 4, "faults")
    require(evidence["accepted_composite"]["unsafe_run_count"] == 0, "unsafe")
    require(evidence["paired_descriptive_analysis"]["learned_slower_pair_count"] == 4, "efficiency boundary")
    require(closeout["passed"] is True and closeout["passed_count"] == closeout["check_count"] == 62, "closeout audit")

    records = manifest["documents"] + manifest["artifacts"] + manifest["sources"] + manifest["frozen_inputs"]
    require(len({row["path"] for row in records}) == len(records), "duplicate paths")
    for row in records:
        path = ROOT / row["path"]
        require(path.is_file(), f"missing {row['path']}")
        require(path.stat().st_size == row["bytes"], f"size {row['path']}")
        require(sha256(path) == row["sha256"], f"hash {row['path']}")

    print(f"STEP_30_7_CHECKPOINT_AUDIT: PASS ({checks} checks, {len(records)} hashes, next=Step30.8 after user review)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
