#!/usr/bin/env python3
"""Build the immutable Step31.1 result/document manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_1_result_manifest.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": relative, "sha256": digest, "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.1 result manifest already exists")
    documents = [
        "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md",
        "steps/README.md", "STEP_30_LOG.md", "STEP_31_LOG.md",
    ]
    artifacts = [
        "results/step_31_definition.md",
        "results/step_31_1_ai_method_contract.json",
        "results/step_31_1_data_feasibility_audit.json",
        "results/step_31_1_contract_evaluation.json",
        "results/step_31_1_project_sync_audit.json",
        "results/step_31_1_summary.md",
    ]
    sources = [
        "tools/build_step_31_1_contract.py",
        "tools/audit_step_31_1_contract.py",
        "tools/audit_step_31_1_project_sync.py",
        "tools/build_step_31_1_result_manifest.py",
        "tools/audit_step_31_1_result_manifest.py",
    ]
    contract = json.loads((RESULTS / "step_31_1_ai_method_contract.json").read_text())
    feasibility = json.loads((RESULTS / "step_31_1_data_feasibility_audit.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_1_contract_evaluation.json").read_text())
    sync = json.loads((RESULTS / "step_31_1_project_sync_audit.json").read_text())
    payload = {
        "schema": "step_31_1_result_manifest_v1",
        "date": "2026-08-27",
        "status": "complete_pending_user_review_before_step31_2",
        "step31_authorized": True,
        "step31_1_complete": True,
        "step31_2_authorized": False,
        "algorithm_implemented": False,
        "training_executed": False,
        "simulation_executed": False,
        "gui_or_video_executed": False,
        "documents": [record(path) for path in documents],
        "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources],
        "machine_results": {
            "data_feasibility": f"{feasibility['passed_count']}_of_{feasibility['check_count']}",
            "contract_evaluation": f"{evaluation['passed_count']}_of_{evaluation['check_count']}",
            "project_sync": f"{sync['passed_count']}_of_{sync['check_count']}",
            "train_transition_rows": feasibility["train"]["row_count"],
            "validation_transition_rows": feasibility["validation"]["row_count"],
            "fresh_seed_namespace": contract["seed_namespaces"]["all_step31"],
        },
        "frozen_next_gate": "user_review_before_step31_2_algorithm_implementation",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_1_RESULT_MANIFEST: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
