#!/usr/bin/env python3
"""Build the immutable Step19.17-v10-R3 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v10r3_result_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "kind": "file", "sha256": sha256(path), "bytes": path.stat().st_size}


def tree_record(relative: str) -> dict[str, object]:
    path = ROOT / relative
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
    return {"path": relative, "kind": "tree", "sha256": digest.hexdigest(), "files": len(files), "bytes": total}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite R3 result manifest")
    files = [
        "tools/step_19_17_v10r3_force_authority_diagnostic.py",
        "steps/step_19_17_v10r3_force_authority_diagnostic.py",
        "tools/freeze_step_19_17_v10r3_force_authority_probe.py",
        "tools/run_step_19_17_v10r3_force_authority_probe.py",
        "tools/run_step_19_17_v10r3r1_force_authority_probe.py",
        "tools/step_19_17_v10r3r2_post_parent_force_authority.py",
        "steps/step_19_17_v10r3r2_post_parent_force_authority.py",
        "tools/freeze_step_19_17_v10r3r2_force_authority_probe.py",
        "tools/run_step_19_17_v10r3r2_force_authority_probe.py",
        "tools/analyze_step_19_17_v10r3r2_force_authority.py",
        "tools/audit_step_19_17_v10r3_project_sync.py",
        "tools/build_step_19_17_v10r3_result_manifest.py",
        "tools/audit_step_19_17_v10r3_result_manifest.py",
        "results/step_19_17_v10r3_force_authority_definition.md",
        "results/step_19_17_v10r3_force_authority_isolation_audit.json",
        "results/step_19_17_v10r3_force_authority_protocol.json",
        "results/step_19_17_v10r3_force_authority_protocol_audit.json",
        "results/step_19_17_v10r3_force_authority_execution_marker.json",
        "results/step_19_17_v10r3_force_authority_matrix.json",
        "results/step_19_17_v10r3_infrastructure_analysis.json",
        "results/step_19_17_v10r3r1_force_authority_protocol.json",
        "results/step_19_17_v10r3r1_force_authority_protocol_audit.json",
        "results/step_19_17_v10r3r1_gpu_preflight.json",
        "results/step_19_17_v10r3r1_force_authority_execution_marker.json",
        "results/step_19_17_v10r3r1_force_authority_matrix.json",
        "results/step_19_17_v10r3r1_integration_analysis.json",
        "results/step_19_17_v10r3r2_force_authority_isolation_audit.json",
        "results/step_19_17_v10r3r2_force_authority_protocol.json",
        "results/step_19_17_v10r3r2_force_authority_protocol_audit.json",
        "results/step_19_17_v10r3r2_gpu_preflight.json",
        "results/step_19_17_v10r3r2_force_authority_execution_marker.json",
        "results/step_19_17_v10r3r2_force_authority_matrix.json",
        "results/step_19_17_v10r3r2_force_authority_analysis.json",
        "results/step_19_17_v10r3_force_authority_summary.md",
        "results/step_19_17_v10r3_project_sync_audit.json",
        "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_30_LOG.md",
    ]
    analysis = json.loads((ROOT / "results/step_19_17_v10r3r2_force_authority_analysis.json").read_text())
    sync = json.loads((ROOT / "results/step_19_17_v10r3_project_sync_audit.json").read_text())
    payload = {
        "schema": "step_19_17_v10r3_result_manifest_v1",
        "date": "2026-08-26",
        "status": "partial_valid_force_authority_established_no_candidate_adoption",
        "step": "Step19.17-v10-R3/R3-R1/R3-R2",
        "step_is_traditional_physical_repair_not_ai": True,
        "r3_infrastructure_invalid_rows": 3,
        "r3r1_safe_integration_negative_rows": 3,
        "r3r2_completed_valid_safe_rows": analysis["completed_valid_safe_runs"],
        "r3r2_failed_closed_rows": analysis["failed_closed_runs"],
        "r3r2_observed_exact_drive_plateaus": analysis["exact_drive_readback_plateaus"],
        "r3r2_force_response_r_squared": analysis["descending_force_response_fit"]["r_squared"],
        "strict_candidate_eligible": analysis["strict_candidate_eligible"],
        "full_task_matrix_opened": False,
        "gui_opened": False,
        "video_created": False,
        "hard_safety_threshold_change": False,
        "learning_change": False,
        "project_sync_passed": sync["passed"],
        "next_direction_gate": analysis["direction_gate"],
        "artifacts": [file_record(path) for path in files] + [
            tree_record("results/step_19_17_v10r3_force_authority_raw"),
            tree_record("results/step_19_17_v10r3r1_force_authority_raw"),
            tree_record("results/step_19_17_v10r3r2_force_authority_raw"),
        ],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R3_RESULT_MANIFEST: BUILT ({len(payload['artifacts'])} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
