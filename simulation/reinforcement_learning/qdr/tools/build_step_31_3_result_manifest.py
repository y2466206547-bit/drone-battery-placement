#!/usr/bin/env python3
"""Build the immutable Step31.3 bounded-development result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_3_result_manifest.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 result manifest already exists")
    protocol_audit = json.loads((RESULTS / "step_31_3_bounded_protocol_audit.json").read_text())
    training = json.loads((RESULTS / "step_31_3_bounded_training.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_3_bounded_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_3_bounded_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_3_result_audit.json").read_text())
    sync = json.loads((RESULTS / "step_31_3_project_sync_audit.json").read_text())
    documents = ["README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md"]
    artifacts = [
        "results/step_31_3_bounded_protocol.json", "results/step_31_3_bounded_protocol_audit.json",
        "results/step_31_3_bounded_training.json", "results/step_31_3_bounded_evaluation.json",
        "results/step_31_3_bounded_analysis.json", "results/step_31_3_bounded_dynamics.png",
        "results/step_31_3_result_audit.json", "results/step_31_3_project_sync_audit.json",
        "results/step_31_3_summary.md",
    ]
    sources = [
        "tools/build_step_31_3_bounded_protocol.py", "tools/audit_step_31_3_bounded_protocol.py",
        "tools/run_step_31_3_bounded_development.py", "tools/evaluate_step_31_3_bounded_development.py",
        "tools/analyze_step_31_3_bounded_development.py", "tools/plot_step_31_3_bounded_development.py",
        "tools/audit_step_31_3_result.py", "tools/audit_step_31_3_project_sync.py",
        "tools/build_step_31_3_result_manifest.py", "tools/audit_step_31_3_result_manifest.py",
    ]
    frozen_inputs = [
        "results/step_31_1_ai_method_contract.json", "results/step_31_1_result_manifest.json",
        "results/step_31_2_result_manifest.json", "steps/step_31_2_qdr_sac.py",
        "steps/step_30_5_safe_residual_sac.py", "steps/step_30_6_lfd_sac_initialization.py",
    ]
    models = [record(path.relative_to(ROOT).as_posix()) for path in sorted((RESULTS / "step_31_3_bounded_models").glob("*/*.pt"))]
    selected = analysis["selected_candidate"]
    payload = {
        "schema": "step_31_3_result_manifest_v1", "date": "2026-08-27",
        "status": "bounded_development_complete_directional_pass_pending_user_review_before_step31_4",
        "step31_2_user_confirmed": True, "step31_3_complete": True, "step31_4_authorized": False,
        "formal_five_seed_training_executed": False, "old_or_future_sealed_used": False,
        "full_isaac_simulation_executed": False, "gui_or_video_executed": False,
        "documents": [record(path) for path in documents], "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources], "frozen_inputs": [record(path) for path in frozen_inputs],
        "development_models": models,
        "machine_results": {
            "protocol_audit": f"{protocol_audit['passed_count']}_of_{protocol_audit['check_count']}",
            "environment_steps": training["aggregate_execution"]["environment_steps_total"],
            "online_updates": training["aggregate_execution"]["online_gradient_updates_total"],
            "training_unsafe_events": training["aggregate_execution"]["unsafe_event_count"],
            "independent_evaluation": f"{evaluation['passed_count']}_of_{evaluation['check_count']}",
            "result_audit": f"{result_audit['passed_count']}_of_{result_audit['check_count']}",
            "project_sync": f"{sync['passed_count']}_of_{sync['check_count']}",
            "selected_candidate_id": analysis["selected_candidate_id"],
            "selected_seed_success_total": selected["total_success_count"],
            "selected_fault_safe_total": selected["fault_safe_total"],
            "selected_unsafe_events": selected["unsafe_event_count"],
            "selected_median_seed_reduction": selected["median_seed_paired_decision_reduction_fraction"],
            "selected_minimum_seed_reduction": selected["minimum_seed_paired_decision_reduction_fraction"],
            "directional_gate_pass": analysis["directional_gate_pass"],
        },
        "claim_boundary": "directional_development_evidence_not_formal_H31_A_or_H31_B_confirmation",
        "frozen_next_gate": "user_review_before_step31_4_formal_five_seed_training",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_3_RESULT_MANIFEST: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
