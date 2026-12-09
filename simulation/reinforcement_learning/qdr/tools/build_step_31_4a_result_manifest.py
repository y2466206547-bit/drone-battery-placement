#!/usr/bin/env python3
"""Build the immutable Step31.4-A matched-ablation result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_4a_result_manifest.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A result manifest already exists")
    preflight = json.loads((RESULTS / "step_31_4a_ablation_protocol_audit.json").read_text())
    training = json.loads((RESULTS / "step_31_4a_ablation_training.json").read_text())
    evaluation = json.loads((RESULTS / "step_31_4a_ablation_evaluation.json").read_text())
    analysis = json.loads((RESULTS / "step_31_4a_ablation_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_4a_result_audit.json").read_text())
    sync = json.loads((RESULTS / "step_31_4a_project_sync_audit_v3.json").read_text())
    documents = ["README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md"]
    artifacts = [
        "results/step_31_4a_ablation_protocol.json", "results/step_31_4a_ablation_protocol_audit.json",
        "results/step_31_4a_ablation_training.json", "results/step_31_4a_ablation_evaluation.json",
        "results/step_31_4a_ablation_analysis.json", "results/step_31_4a_matched_ablation.png",
        "results/step_31_4a_result_audit.json", "results/step_31_4a_project_sync_audit.json",
        "results/step_31_4a_project_sync_audit_v2.json",
        "results/step_31_4a_project_sync_audit_v3.json",
        "results/step_31_4a_summary.md",
    ]
    sources = [
        "tools/build_step_31_4a_ablation_protocol.py", "tools/audit_step_31_4a_ablation_protocol.py",
        "tools/run_step_31_4a_formal_ablations.py", "tools/evaluate_step_31_4a_formal_ablations.py",
        "tools/analyze_step_31_4a_formal_ablations.py", "tools/plot_step_31_4a_formal_ablations.py",
        "tools/audit_step_31_4a_result.py", "tools/audit_step_31_4a_project_sync.py",
        "tools/build_step_31_4a_result_manifest.py", "tools/audit_step_31_4a_result_manifest.py",
    ]
    frozen_inputs = [
        "results/step_31_1_ai_method_contract.json", "results/step_31_4_result_manifest.json",
        "results/step_31_4_formal_analysis.json", "steps/step_31_2_qdr_sac.py",
        "tools/run_step_31_3_bounded_development.py",
        *[f"results/step_30_6_lfd_sac_initializers/member_{index}.pt" for index in range(5)],
    ]
    models = [record(path.relative_to(ROOT).as_posix()) for path in sorted((RESULTS / "step_31_4a_ablation_models").glob("*/*.pt"))]
    arms = {row["candidate_id"]: row for row in analysis["arm_results"]}
    payload = {
        "schema": "step_31_4a_result_manifest_v1", "date": "2026-08-27",
        "status": "formal_causal_ablations_frozen_ready_for_user_review_before_step31_5",
        "step31_4_complete": True, "step31_4a_complete": True, "step31_5_authorized": False,
        "one_shot_sealed_generated_or_opened": False, "old_sealed_used": False,
        "full_isaac_simulation_executed": False, "gui_or_video_executed": False,
        "documents": [record(path) for path in documents], "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources], "frozen_inputs": [record(path) for path in frozen_inputs],
        "ablation_models": models,
        "machine_results": {
            "protocol_audit": f"{preflight['passed_count']}_of_{preflight['check_count']}",
            "environment_steps": training["aggregate_execution"]["environment_steps_total"],
            "online_updates": training["aggregate_execution"]["online_gradient_updates_total"],
            "training_unsafe_events": training["aggregate_execution"]["unsafe_event_count"],
            "independent_evaluation": f"{evaluation['passed_count']}_of_{evaluation['check_count']}",
            "result_audit": f"{result_audit['passed_count']}_of_{result_audit['check_count']}",
            "project_sync": f"{sync['passed_count']}_of_{sync['check_count']}",
            "without_q_filter": {
                "selected_steps": [row["selected_environment_steps"] for row in arms["without_q_filter"]["seed_rows"]],
                "success_total": arms["without_q_filter"]["total_success_count"],
                "median_reduction": arms["without_q_filter"]["median_seed_reduction_fraction"],
                "minimum_reduction": arms["without_q_filter"]["minimum_seed_reduction_fraction"],
                "full_better_efficiency_seed_count": arms["without_q_filter"]["full_better_efficiency_seed_count"],
            },
            "without_demo_critic_replay": {
                "selected_steps": [row["selected_environment_steps"] for row in arms["without_demo_critic_replay"]["seed_rows"]],
                "success_total": arms["without_demo_critic_replay"]["total_success_count"],
                "median_reduction": arms["without_demo_critic_replay"]["median_seed_reduction_fraction"],
                "minimum_reduction": arms["without_demo_critic_replay"]["minimum_seed_reduction_fraction"],
                "full_better_efficiency_seed_count": arms["without_demo_critic_replay"]["full_better_efficiency_seed_count"],
            },
            "sealed_readiness_pass": analysis["sealed_readiness_pass"],
        },
        "claim_boundary": "matched_development_mechanism_evidence_not_independent_sealed_effect",
        "frozen_interpretation": "demo_critic_replay_supported_q_filter_efficiency_not_supported_on_development",
        "frozen_next_gate": "user_review_before_step31_5_one_shot_sealed",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_4A_RESULT_MANIFEST: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
