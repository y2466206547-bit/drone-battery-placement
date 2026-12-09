#!/usr/bin/env python3
"""Read-only Step30 thesis-evidence and next-research decision audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_30_9c1_thesis_evidence_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("refusing to overwrite Step30.9-C1 evidence analysis")

    source_names = [
        "step_30_1_contract_evaluation.json",
        "step_30_2_evaluation.json",
        "step_30_2_expert_demonstrations.json",
        "step_30_3_evaluation.json",
        "step_30_4_sealed_evaluation.json",
        "step_30_4_sealed_evaluation_correction.json",
        "step_30_5_manifest.json",
        "step_30_6_manifest.json",
        "step_30_7_manifest.json",
        "step_30_8_analysis.json",
        "step_30_8_manifest.json",
        "step_30_9_pending_manifest.json",
        "step_30_9r1_development_analysis.json",
        "step_30_9r2_confirmation_analysis.json",
        "step_19_17_v10r4_adaptive_integration_analysis.json",
    ]
    source_hashes = {
        name: sha256(RESULTS / name) for name in source_names
    }
    s1 = load(source_names[0])
    s2_eval = load(source_names[1])
    s2_demo = load(source_names[2])
    s3 = load(source_names[3])
    s4 = load(source_names[4])
    s4_fix = load(source_names[5])
    s5 = load(source_names[6])
    s6 = load(source_names[7])
    s7 = load(source_names[8])
    s8 = load(source_names[9])
    s8_manifest = load(source_names[10])
    s9 = load(source_names[11])
    r1 = load(source_names[12])
    r2 = load(source_names[13])
    r4 = load(source_names[14])

    s8_h = s8["pre_registered_hypotheses"]
    arm = s8["arm_summaries"]
    step_rows = [
        {
            "step": "30.1",
            "classification": "positive_complete",
            "evidence": "problem/data/safety/evaluation contract",
            "headline": f"{s1['check_count']}/{s1['check_count']} contract checks passed",
        },
        {
            "step": "30.2",
            "classification": "positive_complete",
            "evidence": "fresh demonstrations and calibrated Tier-A environment",
            "headline": f"{s2_eval['passed_check_count']}/{s2_eval['check_count']} checks passed; 40634 train decisions",
        },
        {
            "step": "30.3",
            "classification": "positive_complete",
            "evidence": "five-member generalized LfD offline training",
            "headline": f"validation normalized MAE {s3['metrics']['normalized_mae']:.6f}; {s3['passed_check_count']}/{s3['check_count']} checks",
        },
        {
            "step": "30.4",
            "classification": "positive_with_preserved_audit_correction",
            "evidence": "one-shot sealed generalized LfD closed loop",
            "headline": f"LfD {s4['metrics']['lfd_success_count']}/40, authority {100*s4['metrics']['lfd_learned_authority_fraction']:.2f}%, faults {s4['metrics']['fault_safe_handling_count']}/8, unsafe 0",
        },
        {
            "step": "30.5",
            "classification": "positive_after_bounded_development_tuning",
            "evidence": "five-seed scratch safe residual SAC baseline",
            "headline": f"qualified seeds {s5['machine_results']['learning_qualified_seed_count']}/5; median {int(s5['machine_results']['median_steps_to_80'])} environment steps; unsafe 0",
        },
        {
            "step": "30.6",
            "classification": "mixed_complete",
            "evidence": "LfD initialization, forgetting ablation, actor rehearsal and shared sealed",
            "headline": f"development 5/5 qualified; sealed method {s6['machine_results']['shared_sealed_method_successes']}/200 vs scratch {s6['machine_results']['shared_sealed_reference_successes']}/200; superiority not supported",
        },
        {
            "step": "30.7",
            "classification": "positive_deployment_negative_performance",
            "evidence": "full-Isaac visual-force learned-control integration",
            "headline": f"support {s7['machine_results']['supported_successes']}, faults {s7['machine_results']['fault_safe_rejections']}, authority >= {100*s7['machine_results']['minimum_learned_authority_fraction']:.2f}%; learned slower 4/4",
        },
        {
            "step": "30.8",
            "classification": "mixed_complete_pre_registered",
            "evidence": "expanded five-arm generalization and statistical comparison",
            "headline": "3536/3536 episodes; H1/H4 passed, H2/H3 failed; unsafe 0",
        },
        {
            "step": "30.9",
            "classification": "execution_complete_strict_acceptance_failed",
            "evidence": "independent full-Isaac sealed, R1 and R2 confirmation",
            "headline": f"original learned {s9['machine_results']['learned_supported_success_count']}/8; R2 learned task {r2['aggregate']['r2_learned_success']}/8 but full contract and physical non-regression failed",
        },
    ]

    learning_chain_checks = {
        "fresh_demonstrations_and_isolation": s2_eval["accepted"] is True,
        "generalized_lfd_offline": s3["accepted"] is True,
        "generalized_lfd_sealed_closed_loop": (
            s4_fix["accepted"] is True and s4["metrics"]["lfd_success_count"] >= 36
        ),
        "five_seed_scratch_rl": s5["machine_results"]["learning_qualified_seed_count"] == 5,
        "lfd_initialized_rl_and_forgetting_ablation": (
            s6["step_30_6_training_complete"] is True
            and len(s6["machine_results"]["selected_success_counts"]) == 5
        ),
        "full_isaac_learned_authority": (
            s7["step_30_7_complete"] is True
            and s7["machine_results"]["minimum_learned_authority_fraction"] >= 0.98
        ),
        "expanded_statistics_and_faults": (
            s8_manifest["step_30_8_complete"] is True
            and s8_manifest["machine_results"]["total_episode_count"] == 3536
            and s8["safety"]["hard_safety_gate_passed"] is True
        ),
        "independent_full_isaac_execution": s9["step_30_9_machine_execution_complete"] is True,
    }
    learning_chain_execution_complete = all(learning_chain_checks.values())
    strong_superiority_supported = bool(
        s8_h["h2_method_vs_scratch_reliability_noninferiority_5pp"]["passed"]
        or s8_h["h3_method_vs_analytic_success_or_10pct_efficiency"]["passed"]
    )
    expanded_rates = {
        name: summary["cohorts"]["all_supported"]["mean_member_success_rate"]
        for name, summary in arm.items()
    }
    method_vs_zero = s8["paired_comparisons"][
        "lfd_rehearsal_safe_residual_sac_vs_naive_lfd_initialized_sac_step0"
    ]["candidate_minus_reference_success_rate"]

    payload = {
        "schema": "step_30_9c1_thesis_evidence_analysis_v1",
        "date": "2026-08-26",
        "status": "completed_read_only_decision_audit",
        "source_hashes": source_hashes,
        "source_precedence_notes": {
            "step30_4": "original 32/33 float-boundary audit and 13/13 correction both preserved",
            "step30_5": "final v4 manifest supersedes v3-only summary for current status",
            "step30_9": "original sealed, R1 and R2 are distinct frozen results; none is rewritten",
        },
        "step_evidence_rows": step_rows,
        "learning_chain_checks": learning_chain_checks,
        "learning_chain_execution_complete": learning_chain_execution_complete,
        "expanded_success_rates": expanded_rates,
        "expanded_safety": {
            "episodes": s8_manifest["machine_results"]["total_episode_count"],
            "fault_episodes": s8_manifest["machine_results"]["fault_episode_count"],
            "unsafe_events": s8_manifest["machine_results"]["unsafe_event_count"],
        },
        "hypothesis_outcomes": {
            "h1_sample_efficiency": True,
            "h2_method_vs_scratch_noninferiority": False,
            "h3_method_vs_analytic_advantage": False,
            "h4_safety": True,
            "strong_main_method_superiority_supported": strong_superiority_supported,
        },
        "key_mechanism_result": {
            "zero_step_lfd_initialized_success_rate": expanded_rates[
                "naive_lfd_initialized_sac_step0"
            ],
            "post_update_lfd_rehearsal_success_rate": expanded_rates[
                "lfd_rehearsal_safe_residual_sac"
            ],
            "post_update_minus_zero_step_percentage_points": 100.0 * method_vs_zero,
            "interpretation": (
                "LfD initialization is strong, while the current actor-only rehearsal does not "
                "prevent cross-seed degradation after SAC updates."
            ),
        },
        "claim_audit": {
            "defensible_positive_claims": [
                "A generalized LfD policy achieved 38/40 sealed Tier-A insertions with 98.34% learned authority and 8/8 fault-safe handling.",
                "LfD initialization reduced RL environment steps to the joint competence gate from a 20k scratch median to zero, with 40634 demonstration decisions reported separately.",
                "The safety shield produced zero unsafe events in the 3536-episode expanded comparison and safely handled 272/272 fault episodes.",
                "The learned visual-force policy exercised at least 98.90% authority in development full-Isaac insertion while traditional safety retained final authority.",
                "The independent full-Isaac evidence separates successful learned insertion from upstream old-battery visual and physical failures.",
            ],
            "required_negative_claims": [
                "The post-update LfD+rehearsal SAC method did not establish reliability non-inferiority to scratch SAC.",
                "The method did not establish success or robust efficiency superiority over the analytic expert.",
                "Post-update performance was 11.67 percentage points below the zero-step LfD-initialized ablation in the expanded evaluation.",
                "Step30.9 strict full-system acceptance failed; no real-robot generalization is established.",
            ],
            "prohibited_claims": [
                "RL fine-tuning improves grasping or old-battery extraction.",
                "LfD+RL is more reliable, faster, or lower-force than the analytic baseline.",
                "The full battery-swap system passed all simulation gates.",
                "The simulation force values validate real-hardware grip requirements.",
            ],
        },
        "graduation_and_publication_assessment": {
            "thesis_ai_workload_sufficient": learning_chain_execution_complete,
            "thesis_ai_chapter_evidence_sufficient": learning_chain_execution_complete,
            "conference_submission_possible_with_honest_mixed_story": True,
            "strong_positive_method_paper_ready": strong_superiority_supported,
            "risk": (
                "The present study is substantial and thesis-usable, but a conference paper led by "
                "method superiority would be weak because H2/H3 failed."
            ),
        },
        "project_status_decision": {
            "step30_execution_complete": True,
            "step30_acceptance_passed": False,
            "step30_label": "execution_complete_with_pre_registered_mixed_negative_outcome",
            "additional_step30_9_full_isaac_confirmation_recommended_now": False,
            "reason": (
                "Another full-system confirmation cannot repair the Tier-A learning-method "
                "degradation and would remain confounded by the frozen upstream physical boundary."
            ),
        },
        "recommended_next_research": {
            "step": "Step31",
            "working_title": "Q-filtered demonstration-replay safe residual SAC",
            "research_question": (
                "Can critic learning from expert transitions plus advantage-gated actor anchoring "
                "preserve the strong zero-step LfD policy while allowing safe efficiency improvement?"
            ),
            "method_core": [
                "Pretrain or warm-start the twin critics with the existing expert (s,a,r,s',done) transitions.",
                "Keep a frozen demonstration fraction in online replay instead of actor-only rehearsal.",
                "Apply behavior anchoring only when the frozen teacher action has higher conservative Q than the current policy action.",
                "Retain the unchanged traditional shield and use performance-constrained checkpoint eligibility.",
            ],
            "minimum_ablation": [
                "zero-step LfD initialization",
                "current actor-only rehearsal SAC",
                "demonstration replay without Q filter",
                "full Q-filtered demonstration-replay SAC",
                "scratch SAC and analytic expert as frozen references",
            ],
            "data_discipline": (
                "Use new training/development/sealed namespaces; never tune on Step30.6 shared sealed "
                "or Step30.8 conditions."
            ),
            "authorized_to_start": False,
        },
        "physical_boundary": {
            "step19_r4_adopted": r4["decision"]["adopt_r4_into_project_baseline"],
            "separate_from_ai_contribution": True,
            "full_system_confirmation_blocked_by_physical_uncertainty": True,
        },
        "no_training_or_simulation_executed": True,
        "overall_audit_pass": True,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_9C1_THESIS_EVIDENCE: PASS "
        f"(chain_complete={learning_chain_execution_complete}, "
        f"strong_superiority={strong_superiority_supported}, next=Step31_user_gate)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
