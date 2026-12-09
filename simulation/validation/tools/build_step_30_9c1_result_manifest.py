#!/usr/bin/env python3
"""Build the immutable Step30.9-C1 evidence-closeout manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_9c1_result_manifest.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {
        "path": relative,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite Step30.9-C1 manifest")
    files = [
        "tools/analyze_step_30_9c1_thesis_evidence.py",
        "tools/audit_step_30_9c1_project_sync.py",
        "tools/build_step_30_9c1_result_manifest.py",
        "tools/audit_step_30_9c1_result_manifest.py",
        "results/step_30_9c1_thesis_evidence_definition.md",
        "results/step_30_9c1_thesis_evidence_analysis.json",
        "results/step_30_9c1_thesis_evidence_summary.md",
        "results/step_30_9c1_project_sync_audit.json",
        "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_30_LOG.md",
    ]
    analysis = json.loads((ROOT / "results/step_30_9c1_thesis_evidence_analysis.json").read_text())
    sync = json.loads((ROOT / "results/step_30_9c1_project_sync_audit.json").read_text())
    payload = {
        "schema": "step_30_9c1_result_manifest_v1",
        "date": "2026-08-26",
        "status": "complete_read_only_step30_execution_closeout_step31_user_gate",
        "step": "Step30.9-C1",
        "step30_execution_complete": analysis["project_status_decision"]["step30_execution_complete"],
        "step30_acceptance_passed": analysis["project_status_decision"]["step30_acceptance_passed"],
        "thesis_ai_evidence_sufficient": analysis["graduation_and_publication_assessment"]["thesis_ai_chapter_evidence_sufficient"],
        "strong_positive_method_paper_ready": analysis["graduation_and_publication_assessment"]["strong_positive_method_paper_ready"],
        "additional_step30_9_recommended": analysis["project_status_decision"]["additional_step30_9_full_isaac_confirmation_recommended_now"],
        "step31_authorized": analysis["recommended_next_research"]["authorized_to_start"],
        "training_executed": False,
        "simulation_executed": False,
        "gui_opened": False,
        "video_created": False,
        "project_sync_passed": sync["passed"],
        "source_hashes": analysis["source_hashes"],
        "artifacts": [record(path) for path in files],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_30_9C1_RESULT_MANIFEST: BUILT ({len(payload['artifacts'])} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
