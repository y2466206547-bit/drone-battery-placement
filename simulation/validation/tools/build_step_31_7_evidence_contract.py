#!/usr/bin/env python3
"""Freeze the read-only inputs and claim boundary for Step31.7."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_7_paper_evidence_contract.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {
        "path": relative,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.7 evidence contract already exists")
    frozen_inputs = [
        "results/step_30_8_analysis.json",
        "results/step_30_8_manifest.json",
        "results/step_30_9c1_thesis_evidence_analysis.json",
        "results/step_30_9c1_result_manifest.json",
        "results/step_31_1_ai_method_contract.json",
        "results/step_31_1_result_manifest.json",
        "results/step_31_3_bounded_analysis.json",
        "results/step_31_3_result_manifest.json",
        "results/step_31_4_formal_analysis.json",
        "results/step_31_4_result_manifest.json",
        "results/step_31_4a_ablation_analysis.json",
        "results/step_31_4a_result_manifest.json",
        "results/step_31_5_sealed_analysis.json",
        "results/step_31_5_result_manifest.json",
        "results/step_31_5_execution_marker.json",
    ]
    sources = [
        "tools/build_step_31_7_evidence_contract.py",
        "tools/audit_step_31_7_evidence_contract.py",
        "tools/build_step_31_7_paper_evidence.py",
        "tools/plot_step_31_7_paper_evidence.py",
        "tools/audit_step_31_7_result.py",
        "tools/audit_step_31_7_project_sync.py",
        "tools/build_step_31_7_result_manifest.py",
        "tools/audit_step_31_7_result_manifest.py",
    ]
    payload = {
        "schema": "step_31_7_paper_evidence_contract_v1",
        "date": "2026-08-27",
        "status": "frozen_read_only_evidence_package_contract",
        "purpose_priority": [
            "master_graduation_and_thesis",
            "conference_submission_before_end_of_2026",
            "engineering_project_as_supporting_carrier",
        ],
        "allowed_operations": [
            "read_frozen_results",
            "derive_tables_and_figures_without_new_inference",
            "write_claim_matrix_paper_outline_thesis_outline_and_reproduction_index",
            "audit_document_sync_and_hashes",
        ],
        "forbidden_operations": [
            "training_or_checkpoint_selection",
            "simulation_or_sealed_rerun",
            "threshold_hyperparameter_or_claim_gate_change",
            "full_isaac_gui_or_video_execution",
            "step31_6_execution",
            "real_robot_claim",
        ],
        "frozen_inputs": [record(path) for path in frozen_inputs],
        "evidence_sources": [record(path) for path in sources],
        "paper_positioning": {
            "recommended_title_en": "Demonstration-Replay Safe Residual Reinforcement Learning for Vision-Force Battery Insertion: Reliability-Efficiency Trade-offs and Safety Evidence",
            "recommended_title_zh": "面向视觉—力觉无人机电池插装的示教回放安全残差强化学习：可靠性—效率权衡与安全证据",
            "primary_supported_mechanism": "demonstration_transition_critic_warm_start_and_replay",
            "secondary_system_contribution": "layered_vision_lfd_residual_rl_and_final_safety_shield",
            "historical_method_name": "QDR-SAC",
            "q_filter_status": "evaluated_but_sealed_overall_advantage_not_supported",
        },
        "required_claims": [
            "qdr_reliability_improves_over_step30_actor_only_rehearsal",
            "demo_critic_replay_has_supported_reliability_effect",
            "qdr_improves_decision_efficiency_over_matched_zero_step_teacher",
            "qdr_fails_preregistered_teacher_reliability_noninferiority",
            "q_filter_has_no_supported_overall_advantage",
            "all_reported_faults_safe_and_zero_unsafe_in_the_frozen_tier_a_scope",
            "five_nonzero_rl_checkpoints_have_high_learned_authority",
        ],
        "prohibited_claims": [
            "qdr_dominates_the_teacher",
            "teacher_reliability_is_preserved",
            "q_filter_is_proven_effective",
            "real_robot_or_full_isaac_validation_complete",
            "end_to_end_rl_or_end_to_end_lfd",
            "step31_6_was_executed",
            "sealed_result_was_rerun_or_retuned",
        ],
        "frozen_boundaries": {
            "step31_5_rerun_allowed": False,
            "step31_6_authorized": False,
            "training_simulation_gui_video_executed_in_step31_7": False,
            "next_gate": "user_review_of_step31_7_paper_content_before_any_new_research_or_manuscript_expansion",
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_7_EVIDENCE_CONTRACT: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
