#!/usr/bin/env python3
"""Build the immutable Step19.17-v10-R4 closeout manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v10r4_result_manifest.json"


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
        raise FileExistsError("refusing to overwrite R4 result manifest")
    files = [
        "tools/step_19_17_v10r4_post_parent_adaptive_integration.py",
        "steps/step_19_17_v10r4_post_parent_adaptive_integration.py",
        "tools/freeze_step_19_17_v10r4_adaptive_integration_probe.py",
        "tools/run_step_19_17_v10r4_adaptive_integration_probe.py",
        "tools/analyze_step_19_17_v10r4_adaptive_integration.py",
        "tools/audit_step_19_17_v10r4_project_sync.py",
        "tools/build_step_19_17_v10r4_result_manifest.py",
        "tools/audit_step_19_17_v10r4_result_manifest.py",
        "results/step_19_17_v10r4_adaptive_integration_definition.md",
        "results/step_19_17_v10r4_adaptive_integration_isolation_audit.json",
        "results/step_19_17_v10r4_adaptive_integration_protocol.json",
        "results/step_19_17_v10r4_adaptive_integration_protocol_audit.json",
        "results/step_19_17_v10r4_gpu_preflight.json",
        "results/step_19_17_v10r4_adaptive_integration_execution_marker.json",
        "results/step_19_17_v10r4_adaptive_integration_matrix.json",
        "results/step_19_17_v10r4_adaptive_integration_analysis.json",
        "results/step_19_17_v10r4_summary.md",
        "results/step_19_17_v10r4_project_sync_audit.json",
        "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_30_LOG.md",
    ]
    analysis = json.loads((ROOT / "results/step_19_17_v10r4_adaptive_integration_analysis.json").read_text())
    sync = json.loads((ROOT / "results/step_19_17_v10r4_project_sync_audit.json").read_text())
    payload = {
        "schema": "step_19_17_v10r4_result_manifest_v1",
        "date": "2026-08-26",
        "status": "complete_negative_step19_closed_no_adoption",
        "step": "Step19.17-v10-R4",
        "step_is_traditional_physical_repair_not_ai": True,
        "completed_rows": analysis["run_count"],
        "safe_50mm_rows": 0,
        "post_parent_authority_executed_3_of_3": analysis["mechanism_findings"]["post_parent_force_authority_executed_3_of_3"],
        "recovery_latched_to_50n_3_of_3": analysis["mechanism_findings"]["recovery_latched_to_50n_3_of_3"],
        "candidate_eligible": analysis["decision"]["adaptive_35_50n_candidate_eligible"],
        "r4_adopted": analysis["decision"]["adopt_r4_into_project_baseline"],
        "step19_closed": analysis["decision"]["step19_closeout"] == "closed_negative_after_v10r4",
        "full_task_matrix_opened": False,
        "gui_opened": False,
        "video_created": False,
        "hard_safety_threshold_change": False,
        "learning_change": False,
        "project_sync_passed": sync["passed"],
        "next_project_focus": analysis["decision"]["next_project_focus"],
        "artifacts": [file_record(path) for path in files] + [
            tree_record("results/step_19_17_v10r4_adaptive_integration_raw")
        ],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R4_RESULT_MANIFEST: BUILT ({len(payload['artifacts'])} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
