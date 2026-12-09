#!/usr/bin/env python3
"""Build the immutable Step19.17-v10-R2 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v10r2_result_manifest.json"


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
        raise FileExistsError("refusing to overwrite R2 result manifest")
    files = [
        "tools/step_19_17_v10r2_separated_load_transfer.py",
        "steps/step_19_17_v10r2_current_50n_diagnostic.py",
        "steps/step_19_17_v10r2_adaptive_bounded_diagnostic.py",
        "tools/run_step_19_17_v10r2_adaptive_grip_probe.py",
        "tools/freeze_step_19_17_v10r2_adaptive_grip_probe.py",
        "tools/analyze_step_19_17_v10r2_probe.py",
        "tools/audit_step_19_17_v10r2_project_sync.py",
        "tools/build_step_19_17_v10r2_result_manifest.py",
        "tools/audit_step_19_17_v10r2_result_manifest.py",
        "results/step_19_17_v10r2_adaptive_grip_probe_definition.md",
        "results/step_19_17_v10r2_isolation_audit.json",
        "results/step_19_17_v10r2_adaptive_grip_probe_protocol.json",
        "results/step_19_17_v10r2_adaptive_grip_probe_protocol_audit.json",
        "results/step_19_17_v10r2_adaptive_grip_probe_execution_marker.json",
        "results/step_19_17_v10r2_adaptive_grip_probe_matrix.json",
        "results/step_19_17_v10r2_adaptive_grip_probe_analysis.json",
        "results/step_19_17_v10r2_summary.md",
        "results/step_19_17_v10r2_project_sync_audit.json",
        "results/step_19_17_v10_result_manifest_v2.json",
        "results/step_19_17_v10_result_manifest_audit_v2.json",
        "README.md",
        "PROJECT_STATUS.md",
        "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md",
        "steps/README.md",
        "STEP_30_LOG.md",
    ]
    matrix = json.loads((ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_matrix.json").read_text())
    analysis = json.loads((ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_analysis.json").read_text())
    sync = json.loads((ROOT / "results/step_19_17_v10r2_project_sync_audit.json").read_text())
    payload = {
        "schema": "step_19_17_v10r2_result_manifest_v1",
        "date": "2026-08-26",
        "status": "complete_negative_no_full_task_advancement",
        "step": "Step19.17-v10-R2",
        "step_is_traditional_physical_repair_not_ai": True,
        "matrix_complete_interpretable": matrix["complete"] and matrix["interpretable"],
        "valid_rows": matrix["aggregate"]["valid_run_count"],
        "safe_50mm_rows": matrix["aggregate"]["safe_diagnostic_complete_count"],
        "adaptive_safe_50mm": matrix["aggregate"]["adaptive_safe_50mm"],
        "adaptive_reduction_executed_rows": matrix["aggregate"]["adaptive_reduction_executed"],
        "maximum_adaptive_slip_mm": matrix["aggregate"]["maximum_adaptive_slip_mm"],
        "candidate_probe_eligible": matrix["candidate_probe_eligible"],
        "analysis_classification": analysis["classification"],
        "full_task_matrix_opened": False,
        "gui_opened": False,
        "video_created": False,
        "hard_safety_threshold_change": False,
        "learning_change": False,
        "project_sync_passed": sync["passed"],
        "next_direction_gate": analysis["advancement"]["next_direction_gate"],
        "artifacts": [file_record(path) for path in files] + [tree_record("results/step_19_17_v10r2_adaptive_grip_probe_raw")],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10R2_RESULT_MANIFEST: BUILT ({len(payload['artifacts'])} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

