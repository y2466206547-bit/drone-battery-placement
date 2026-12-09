#!/usr/bin/env python3
"""Build the immutable Step19.17-v10/v10-R1 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v10_result_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    return {"path": relative, "sha256": digest.hexdigest(), "files": len(files), "bytes": total, "kind": "tree"}


def file_record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size, "kind": "file"}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite v10 result manifest")
    files = [
        "tools/step_19_17_v10_adaptive_grip_force_control.py",
        "tools/test_step_19_17_v10_adaptive_grip_force_control.py",
        "tools/step_19_17_v10_adaptive_grip_diagnostic.py",
        "steps/step_19_17_v10_current_50n_diagnostic.py",
        "steps/step_19_17_v10_adaptive_bounded_diagnostic.py",
        "tools/freeze_step_19_17_v10_adaptive_grip_probe.py",
        "tools/run_step_19_17_v10_adaptive_grip_probe.py",
        "steps/step_19_17_v10r1_current_50n_diagnostic.py",
        "steps/step_19_17_v10r1_adaptive_bounded_diagnostic.py",
        "tools/freeze_step_19_17_v10r1_adaptive_grip_probe.py",
        "tools/run_step_19_17_v10r1_adaptive_grip_probe.py",
        "tools/analyze_step_19_17_v10r1_integration.py",
        "tools/audit_step_19_17_v10_project_sync.py",
        "tools/build_step_19_17_v10_result_manifest.py",
        "tools/audit_step_19_17_v10_result_manifest.py",
        "results/step_19_17_v10_adaptive_grip_probe_definition.md",
        "results/step_19_17_v10_adaptive_grip_contract_audit.json",
        "results/step_19_17_v10_adaptive_grip_probe_protocol.json",
        "results/step_19_17_v10_adaptive_grip_probe_protocol_audit.json",
        "results/step_19_17_v10_adaptive_grip_probe_execution_marker.json",
        "results/step_19_17_v10_adaptive_grip_probe_matrix.json",
        "results/step_19_17_v10_invalid_execution_diagnosis.json",
        "results/step_19_17_v10r1_adaptive_grip_probe_protocol.json",
        "results/step_19_17_v10r1_adaptive_grip_probe_protocol_audit.json",
        "results/step_19_17_v10r1_adaptive_grip_probe_execution_marker.json",
        "results/step_19_17_v10r1_adaptive_grip_probe_matrix.json",
        "results/step_19_17_v10r1_integration_analysis.json",
        "results/step_19_17_v10_project_sync_audit.json",
        "results/step_19_17_v10_summary.md",
        "README.md",
        "PROJECT_STATUS.md",
        "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md",
        "steps/README.md",
        "STEP_30_LOG.md",
    ]
    trees = [
        "results/step_19_17_v10_adaptive_grip_probe_raw",
        "results/step_19_17_v10r1_adaptive_grip_probe_raw",
    ]
    matrix = json.loads((ROOT / "results/step_19_17_v10r1_adaptive_grip_probe_matrix.json").read_text())
    analysis = json.loads((ROOT / "results/step_19_17_v10r1_integration_analysis.json").read_text())
    sync = json.loads((ROOT / "results/step_19_17_v10_project_sync_audit.json").read_text())
    payload = {
        "schema": "step_19_17_v10_result_manifest_v1",
        "date": "2026-08-26",
        "status": "complete_negative_integration_contract_unreachable",
        "step_complete": True,
        "full_task_candidate_opened": False,
        "gui_opened": False,
        "video_created": False,
        "learning_change": False,
        "hard_safety_threshold_change": False,
        "original_mechanical_y_roll_retained": True,
        "initial_v10": {
            "classification": "infrastructure_invalid_not_physical_evidence",
            "rows": 6,
            "physical_samples": 0,
        },
        "v10r1": {
            "completed_valid_safe_rows": matrix["aggregate"]["safe_diagnostic_complete_count"],
            "adaptive_reduction_executed_rows": matrix["aggregate"]["adaptive_reduction_executed"],
            "candidate_maximum_slip_mm": matrix["aggregate"]["maximum_adaptive_slip_mm"],
            "candidate_probe_eligible": matrix["candidate_probe_eligible"],
            "classification": analysis["classification"],
        },
        "conclusion": "The parent v7 load-transfer command makes the frozen adaptive branch unreachable. R1 is not evidence for or against the physical benefit of adaptive grip force.",
        "next_direction_gate": analysis["recommended_next_direction_gate"],
        "project_sync_passed": sync["passed"],
        "artifacts": [file_record(relative) for relative in files] + [tree_record(relative) for relative in trees],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V10_RESULT_MANIFEST: BUILT ({len(payload['artifacts'])} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

