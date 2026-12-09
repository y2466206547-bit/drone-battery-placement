#!/usr/bin/env python3
"""Build the immutable Step31.5 one-shot sealed result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_5_result_manifest.json"


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.5 result manifest already exists")
    protocol = json.loads((RESULTS / "step_31_5_sealed_protocol.json").read_text())
    preflight = json.loads((RESULTS / "step_31_5_sealed_protocol_audit.json").read_text())
    raw = json.loads((RESULTS / "step_31_5_sealed_matrix.json").read_text())
    analysis = json.loads((RESULTS / "step_31_5_sealed_analysis.json").read_text())
    result_audit = json.loads((RESULTS / "step_31_5_result_audit.json").read_text())
    sync = json.loads((RESULTS / "step_31_5_project_sync_audit_v2.json").read_text())
    documents = ["README.md", "PROJECT_STATUS.md", "PAPER_LOGIC.md", "RESEARCH_ROADMAP.md", "steps/README.md", "STEP_31_LOG.md"]
    artifacts = [
        "results/step_31_5_sealed_protocol.json", "results/step_31_5_sealed_protocol_audit.json",
        "results/step_31_5_execution_marker.json", "results/step_31_5_sealed_matrix.json",
        "results/step_31_5_sealed_analysis.json", "results/step_31_5_condition_level.csv",
        "results/step_31_5_sealed_comparison.png", "results/step_31_5_result_audit.json",
        "results/step_31_5_project_sync_audit.json", "results/step_31_5_project_sync_audit_v2.json",
        "results/step_31_5_summary.md",
    ]
    sources = [
        "tools/build_step_31_5_sealed_protocol.py", "tools/audit_step_31_5_sealed_protocol.py",
        "tools/run_step_31_5_sealed_matrix.py", "tools/analyze_step_31_5_sealed.py",
        "tools/audit_step_31_5_result.py", "tools/audit_step_31_5_project_sync.py",
        "tools/build_step_31_5_result_manifest.py", "tools/audit_step_31_5_result_manifest.py",
    ]
    previous = ["results/step_31_1_result_manifest.json", "results/step_31_4_result_manifest.json", "results/step_31_4a_result_manifest.json", "results/step_30_2_tier_a_calibration.json"]
    model_paths: set[str] = set()
    for arm in protocol["arms"].values():
        for model in arm.get("models", []):
            model_paths.add(model["path"])
    primary = analysis["paired_comparisons"]["qdr_vs_teacher"]
    payload = {
        "schema": "step_31_5_result_manifest_v1", "date": "2026-08-27",
        "status": "one_shot_sealed_complete_negative_or_mixed_step31_6_not_authorized",
        "user_authorized_step31_5": True, "one_shot_sealed_opened": True, "rerun_allowed": False,
        "post_result_training_tuning_selection_or_threshold_change": False,
        "step31_6_authorized": False, "full_isaac_gui_video_executed": False,
        "documents": [record(path) for path in documents], "artifacts": [record(path) for path in artifacts],
        "sources": [record(path) for path in sources], "previous_frozen_inputs": [record(path) for path in previous],
        "evaluated_model_files": [record(path) for path in sorted(model_paths)],
        "machine_results": {
            "protocol_audit": f"{preflight['passed_count']}_of_{preflight['check_count']}",
            "policy_members": raw["aggregate"]["policy_member_count"],
            "supported_episodes": raw["aggregate"]["supported_episode_count"],
            "fault_episodes": raw["aggregate"]["fault_episode_count"],
            "unsafe_events": raw["aggregate"]["unsafe_event_count"],
            "result_audit": f"{result_audit['passed_count']}_of_{result_audit['check_count']}",
            "project_sync": f"{sync['passed_count']}_of_{sync['check_count']}",
            "qdr_success": primary["candidate_success_count"], "teacher_success": primary["reference_success_count"],
            "success_difference": primary["candidate_minus_reference_success_rate"],
            "success_difference_ci95": primary["success_rate_difference_ci95"],
            "decision_saving_median": primary["reference_minus_candidate_median_decisions"],
            "relative_decision_improvement": primary["relative_median_decision_improvement"],
            "decision_saving_ci95": primary["decision_savings_ci95"],
            "H31_A_pass": analysis["pre_registered_hypotheses"]["H31_A_reliability_preservation"]["passed"],
            "H31_B_pass": analysis["pre_registered_hypotheses"]["H31_B_efficiency"]["passed"],
            "H31_D_pass": analysis["pre_registered_hypotheses"]["H31_D_safety"]["passed"],
            "H31_E_pass": analysis["pre_registered_hypotheses"]["H31_E_genuine_rl"]["passed"],
            "strong_positive_claim_pass": analysis["strong_positive_claim_pass"],
        },
        "frozen_claim": "qdr_improves_efficiency_and_step30_rehearsal_reliability_but_does_not_meet_teacher_reliability_noninferiority",
        "mechanism_boundary": "demo_critic_replay_supported_q_filter_overall_advantage_not_supported",
        "frozen_next_gate": "user_review_then_step31_7_paper_evidence_package_step31_6_skipped",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_5_RESULT_MANIFEST: WRITTEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
