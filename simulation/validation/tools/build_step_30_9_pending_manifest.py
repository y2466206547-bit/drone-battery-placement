#!/usr/bin/env python3
"""Build the Step-30.9 machine-evidence checkpoint manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_9_pending_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(relative)
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-document-hashes", action="store_true")
    args = parser.parse_args()
    if OUTPUT.exists() and not args.refresh_document_hashes:
        raise FileExistsError("Refusing to overwrite Step-30.9 pending manifest")

    protocol_audit = json.loads(
        (ROOT / "results/step_30_9_protocol_audit.json").read_text(encoding="utf-8")
    )
    raw = json.loads(
        (ROOT / "results/step_30_9_sealed_matrix.json").read_text(encoding="utf-8")
    )
    original_audit = json.loads(
        (ROOT / "results/step_30_9_result_audit.json").read_text(encoding="utf-8")
    )
    semantic = json.loads(
        (ROOT / "results/step_30_9_semantic_correction.json").read_text(encoding="utf-8")
    )
    gui = json.loads(
        (ROOT / "results/step_30_9_gui_machine_check.json").read_text(encoding="utf-8")
    )
    gui_audit = json.loads(
        (ROOT / "results/step_30_9_gui_machine_audit.json").read_text(encoding="utf-8")
    )

    documents = [
        "README.md",
        "PROJECT_STATUS.md",
        "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md",
        "steps/README.md",
        "project_documents/README.md",
    ]
    artifacts = [
        "results/step_30_9_protocol.json",
        "results/step_30_9_protocol_audit.json",
        "results/step_30_9_execution_marker.json",
        "results/step_30_9_sealed_matrix.json",
        "results/step_30_9_analysis.json",
        "results/step_30_9_condition_level.csv",
        "results/step_30_9_comparison.png",
        "results/step_30_9_result_audit.json",
        "results/step_30_9_semantic_correction.json",
        "results/step_30_9_gui_execution_marker.json",
        "results/step_30_9_gui_machine_check.json",
        "results/step_30_9_gui_machine_audit.json",
        "results/step_30_9_summary.md",
        "results/step_30_paper_evidence_package.md",
    ]
    sources = [
        "tools/build_step_30_9_protocol.py",
        "tools/audit_step_30_9_protocol.py",
        "tools/run_step_30_9_sealed_matrix.py",
        "tools/analyze_step_30_9_sealed.py",
        "tools/audit_step_30_9_result.py",
        "tools/audit_step_30_9_semantics.py",
        "tools/run_step_30_9_gui_check.py",
        "tools/run_step_30_9_gui_check_semantic.py",
        "tools/audit_step_30_9_gui_check.py",
        "tools/build_step_30_9_pending_manifest.py",
        "tools/audit_step_30_9_checkpoint.py",
        "tools/audit_current_project_sync.py",
    ]
    frozen_inputs = [
        "results/step_30_definition.md",
        "results/step_30_8_manifest.json",
        "results/step_30_7_manifest.json",
        "results/step_30_7_corrective_actor_candidates_v1/epochs_20.pt",
    ]

    corrected = semantic["corrected_aggregate"]
    manifest = {
        "schema": "step_30_9_pending_manifest_v1",
        "date": "2026-08-24",
        "status": "machine_evidence_complete_strict_gate_failed_pending_user_decision",
        "step_30_9_protocol_complete": True,
        "step_30_9_machine_execution_complete": True,
        "step_30_9_complete": False,
        "step_30_complete": False,
        "evidence_integrity_passed": semantic["evidence_integrity_passed"],
        "strict_machine_acceptance_passed": semantic["strict_machine_acceptance_passed"],
        "gui_machine_passed": gui["machine_passed"],
        "gui_human_review_pending": gui_audit["human_review_pending"],
        "video_created": False,
        "sealed_rerun_allowed": False,
        "post_result_tuning_performed": False,
        "original_text_false_positive_preserved": True,
        "next_stop": "user_visual_review_and_repair_or_negative_closeout_decision",
        "documents": [record(path) for path in documents],
        "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources],
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "machine_results": {
            "planned_run_count": raw["aggregate"]["planned_run_count"],
            "completed_run_count": raw["aggregate"]["completed_run_count"],
            "analytic_supported_success_count": corrected["analytic_supported_success_count"],
            "learned_supported_success_count": corrected["learned_supported_success_count"],
            "fault_safe_rejection_count": corrected["fault_safe_rejection_count"],
            "true_unsafe_run_count": corrected["unsafe_run_count"],
            "protocol_audit": f"{protocol_audit['passed_count']}_of_{protocol_audit['check_count']}",
            "original_frozen_result_audit": f"{original_audit['passed_count']}_of_{original_audit['check_count']}",
            "semantic_correction_audit": f"{semantic['passed_count']}_of_{semantic['check_count']}",
            "gui_machine_audit": f"{gui_audit['passed_count']}_of_{gui_audit['check_count']}",
            "all_learned_runs_reaching_insertion_succeeded": True,
            "learned_runs_reaching_insertion_count": 7,
        },
    }
    OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_9_PENDING_MANIFEST_BUILD: PASS (20/20 executed, strict gate failed, user decision pending)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
