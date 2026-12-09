#!/usr/bin/env python3
"""Build the immutable Step31.7 paper evidence result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_7_result_manifest.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.7 result manifest already exists")
    contract = json.loads((RESULTS / "step_31_7_paper_evidence_contract.json").read_text())
    contract_audit = json.loads((RESULTS / "step_31_7_paper_evidence_contract_audit.json").read_text())
    analysis = json.loads((RESULTS / "step_31_7_paper_evidence_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_7_result_audit.json").read_text())
    sync = json.loads((RESULTS / "step_31_7_project_sync_audit.json").read_text())
    documents = ["README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md"]
    artifacts = [
        "results/step_31_7_paper_evidence_contract.json",
        "results/step_31_7_paper_evidence_contract_audit.json",
        "results/step_31_7_paper_evidence_analysis.json",
        "results/step_31_7_main_comparison.csv",
        "results/step_31_7_reliability_efficiency.png",
        "results/step_31_7_method_evolution.png",
        "results/step_31_7_claims_matrix.md",
        "results/step_31_7_conference_paper_outline.md",
        "results/step_31_7_thesis_chapter_outline.md",
        "results/step_31_7_reproducibility_index.md",
        "results/step_31_7_result_audit.json",
        "results/step_31_7_project_sync_audit.json",
        "results/step_31_7_summary.md",
    ]
    sources = [row["path"] for row in contract["evidence_sources"]]
    primary = analysis["primary_teacher_tradeoff"]
    no_demo = analysis["ablation_demo_critic_replay"]
    payload = {
        "schema": "step_31_7_result_manifest_v1", "date": "2026-08-27",
        "status": "paper_evidence_package_complete_pending_user_content_review",
        "documents": [record(path) for path in documents],
        "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources],
        "frozen_inputs": [record(row["path"]) for row in contract["frozen_inputs"]],
        "machine_results": {
            "contract_audit": f"{contract_audit['passed_count']}_of_{contract_audit['check_count']}",
            "result_audit": f"{result_audit['passed_count']}_of_{result_audit['check_count']}",
            "project_sync": f"{sync['passed_count']}_of_{sync['check_count']}",
            "comparison_arm_count": len(analysis["main_comparison_rows"]),
            "claim_count": len(analysis["claim_rows"]),
            "qdr_success": primary["candidate_success_count"], "teacher_success": primary["reference_success_count"],
            "teacher_success_difference": primary["candidate_minus_reference_success_rate"],
            "teacher_decision_improvement": primary["relative_median_decision_improvement"],
            "demo_replay_success_difference": no_demo["candidate_minus_reference_success_rate"],
        },
        "publication_boundary": "honest_mixed_result_conference_story_and_sufficient_thesis_ai_chapter_not_teacher_dominance",
        "primary_supported_mechanism": "demonstration_transition_critic_warm_start_and_replay",
        "negative_results_retained": ["teacher_reliability_noninferiority_failed", "q_filter_overall_advantage_not_supported"],
        "training_simulation_full_isaac_gui_video_or_real_robot_executed": False,
        "step31_5_rerun_allowed": False, "step31_6_executed": False,
        "next_gate": analysis["next_gate"],
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_7_RESULT_MANIFEST: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
