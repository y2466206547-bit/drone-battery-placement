#!/usr/bin/env python3
"""Build the immutable Step31.2 implementation/result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_2_result_manifest.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {
        "path": relative,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.2 result manifest already exists")
    tests = json.loads((RESULTS / "step_31_2_backend_unit_tests.json").read_text())
    audit = json.loads((RESULTS / "step_31_2_backend_audit.json").read_text())
    sync = json.loads((RESULTS / "step_31_2_project_sync_audit.json").read_text())
    documents = [
        "README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md",
    ]
    artifacts = [
        "results/step_31_2_backend_definition.md",
        "results/step_31_2_backend_unit_tests.json",
        "results/step_31_2_backend_audit.json",
        "results/step_31_2_project_sync_audit.json",
        "results/step_31_2_summary.md",
    ]
    sources = [
        "steps/step_31_2_qdr_sac.py",
        "tools/test_step_31_2_qdr_sac_backend.py",
        "tools/audit_step_31_2_backend.py",
        "tools/audit_step_31_2_project_sync.py",
        "tools/build_step_31_2_result_manifest.py",
        "tools/audit_step_31_2_result_manifest.py",
    ]
    frozen_inputs = [
        "results/step_31_1_ai_method_contract.json",
        "results/step_31_1_result_manifest.json",
        "steps/step_30_5_safe_residual_sac.py",
        "steps/step_30_6_demo_rehearsal_sac.py",
        "steps/step_30_6_lfd_sac_initialization.py",
    ]
    payload = {
        "schema": "step_31_2_result_manifest_v1",
        "date": "2026-08-27",
        "status": "implementation_complete_pending_user_review_before_step31_3_training",
        "step31_1_user_confirmed": True,
        "step31_2_complete": True,
        "step31_3_authorized": False,
        "algorithm_backend_implemented": True,
        "formal_training_executed": False,
        "simulation_executed": False,
        "gui_or_video_executed": False,
        "model_or_checkpoint_written": False,
        "documents": [record(path) for path in documents],
        "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources],
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "machine_results": {
            "unit_tests": f"{tests['passed_count']}_of_{tests['check_count']}",
            "backend_audit": f"{audit['passed_count']}_of_{audit['check_count']}",
            "project_sync": f"{sync['passed_count']}_of_{sync['check_count']}",
            "synthetic_optimizer_steps": tests["execution_boundary"]["synthetic_optimizer_steps"],
            "real_train_gradient_updates": tests["real_data_access"]["train_gradient_updates"],
            "validation_loaded": tests["real_data_access"]["validation_loaded"],
            "sealed_loaded_or_hashed": tests["real_data_access"]["sealed_loaded_or_hashed"],
        },
        "numeric_boundary": "unit_test_values_are_not_step31_3_adopted_hyperparameters",
        "frozen_next_gate": "user_review_before_step31_3_protocol_and_bounded_training",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_2_RESULT_MANIFEST: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
