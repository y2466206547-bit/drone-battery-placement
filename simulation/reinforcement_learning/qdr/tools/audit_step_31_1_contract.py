#!/usr/bin/env python3
"""Independently audit the frozen Step31.1 contract; execute no training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_1_contract_evaluation.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.1 contract evaluation already exists")
    contract = json.loads((RESULTS / "step_31_1_ai_method_contract.json").read_text())
    feasibility = json.loads((RESULTS / "step_31_1_data_feasibility_audit.json").read_text())
    definition = (RESULTS / "step_31_definition.md").read_text()
    rehearsal_source = (ROOT / "steps/step_30_6_demo_rehearsal_sac.py").read_text()
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", contract["schema"] == "step_31_1_ai_method_contract_v1")
    check("graduation_priority", contract["graduation_priority"].startswith("master_thesis_and_graduation"))
    check("method_name", contract["working_method_name"] == "QDR-SAC")
    check("step30_gap_exact", contract["observed_step30_gap"]["post_update_change_percentage_points"] == -11.67)
    check("local_operation_segment", "pre_entry_align_new" in contract["scope"]["operation_segment"])
    check("not_end_to_end", contract["scope"]["full_swap_end_to_end_rl"] is False)
    check("interface_frozen", contract["scope"]["observation_dimension"] == 22 and contract["scope"]["action_dimension"] == 6)
    check("shield_final_authority", contract["scope"]["traditional_shield_final_authority"] is True)
    check("six_components", len(contract["method_components"]) == 6)
    check("critic_warmstart_present", any("critic_warmstart" in item for item in contract["method_components"]))
    check("demo_replay_present", any("demonstration_replay" in item for item in contract["method_components"]))
    check("q_filter_present", any("q_filter" in item for item in contract["method_components"]))
    check("existing_components_not_claimed_novel", len(contract["innovation_boundary"]["not_claimed_as_new"]) == 5)
    check("four_primary_sources", len(contract["literature"]) == 4 and all(row["url"].startswith("https://") for row in contract["literature"]))
    check("train_allowed", contract["data_permissions"]["training_allowed"][0].endswith("train.npz"))
    check("validation_selection_only", contract["data_permissions"]["development_selection_only"][0].endswith("validation.npz"))
    forbidden = contract["data_permissions"]["forbidden_for_training_tuning_or_checkpoint_selection"]
    check("old_lfd_sealed_forbidden", any("sealed_lfd_test" in item for item in forbidden))
    check("step30_shared_sealed_forbidden", any("shared_sealed" in item for item in forbidden))
    check("step30_expanded_forbidden", any("step30_8" in item for item in forbidden))
    check("step30_9_forbidden", any("step30_9" in item for item in forbidden))
    check("future_sealed_forbidden_before_freeze", any("future_step31_5" in item for item in forbidden))
    check("no_same_sealed_retuning", "no_same_set_retuning" in contract["data_permissions"]["sealed_failure_rule"])
    namespaces = contract["seed_namespaces"]
    check("eight_digit_namespace", namespaces["all_step31"] == [31_000_000, 31_999_999])
    subranges = [value for key, value in namespaces.items() if key != "all_step31"]
    check("six_disjoint_subranges", len(subranges) == 6 and all(subranges[i][1] < subranges[i + 1][0] for i in range(5)))
    bounded = contract["bounded_development"]
    check("two_candidates_only", bounded["candidate_count_maximum"] == 2)
    check("two_seeds_only", bounded["new_seed_count_per_candidate"] == 2)
    check("single_searched_parameter", bounded["only_searched_parameter"] == "demonstration_minibatch_fraction")
    check("candidate_grid_frozen", bounded["candidate_values"] == [0.25, 0.5])
    check("no_search_expansion", bounded["no_search_expansion_after_results"] is True)
    formal = contract["formal_training"]
    check("formal_five_seeds", formal["seed_count"] == 5)
    check("formal_80k_max", formal["maximum_environment_steps_per_seed"] == 80_000)
    check("positive_step_checkpoint", formal["checkpoint_must_have_positive_environment_steps"] is True)
    hypotheses = contract["primary_hypotheses"]
    check("four_hypothesis_groups", set(hypotheses) == {"H31_A_reliability_preservation", "H31_B_efficiency", "H31_C_actor_only_rehearsal_secondary", "H31_D_safety", "H31_E_genuine_rl"})
    check("reliability_margin_minus_two", hypotheses["H31_A_reliability_preservation"]["hierarchical_bootstrap_95ci_lower_percentage_points_minimum"] == -2.0)
    check("each_member_95_percent", hypotheses["H31_A_reliability_preservation"]["minimum_point_success_rate_each_member_percent"] == 95.0)
    check("efficiency_ten_percent", hypotheses["H31_B_efficiency"]["paired_common_success_teacher_minus_candidate_median_relative_improvement_minimum"] == 0.10)
    check("efficiency_ci_positive", hypotheses["H31_B_efficiency"]["hierarchical_bootstrap_95ci_lower_decisions_strictly_greater_than"] == 0)
    check("fault_16_each", hypotheses["H31_D_safety"]["fault_cases_per_member"] == 16)
    check("zero_unsafe", hypotheses["H31_D_safety"]["total_unsafe_events_required"] == 0)
    check("learned_authority_95", hypotheses["H31_E_genuine_rl"]["minimum_learned_authority_each_member_percent"] == 95.0)
    check("strong_claim_requires_four", contract["strong_positive_claim_requires"] == ["H31_A", "H31_B", "H31_D", "H31_E"])
    check("eight_comparison_arms", len(contract["comparison_arms"]) == 8)
    check("seven_substeps", [row["step"] for row in contract["substeps"]] == ["31.1", "31.2", "31.3", "31.4", "31.5", "31.6", "31.7"])
    check("step31_1_no_training", contract["substeps"][0]["training"] is False)
    check("step31_2_no_training", contract["substeps"][1]["training"] is False)
    check("mandatory_user_gates", len(contract["mandatory_user_gates"]) == 7)
    execution = contract["step31_1_execution"]
    check("nothing_implemented_or_run", not any(execution[key] for key in ["algorithm_implemented", "model_trained", "simulation_executed", "gui_opened", "video_created_or_modified"]))
    check("step31_2_not_authorized", execution["step31_2_authorized"] is False)
    check("feasibility_pass", feasibility["passed"] is True and feasibility["passed_count"] == feasibility["check_count"])
    check("train_40634_rows", feasibility["train"]["row_count"] == 40_634)
    check("validation_10545_rows", feasibility["validation"]["row_count"] == 10_545)
    check("train_128_episodes", feasibility["train"]["unique_episode_count"] == 128)
    check("validation_32_episodes", feasibility["validation"]["unique_episode_count"] == 32)
    check("sealed_not_loaded", feasibility["sealed_reference"]["content_loaded_or_rehashed_in_step_31_1"] is False)
    check("namespace_no_collision", feasibility["namespace_scan"]["preexisting_collisions"] == [])
    check("source_actor_only_fact", "critic_rehearsal\": False" in rehearsal_source)
    check("definition_has_literature_boundary", "不得把这些单独写成原创算法组件" in definition)
    check("definition_has_stop_gate", "完成后停在用户检查门" in definition)
    for source in contract["frozen_sources"]:
        check(f"source_hash_{source['path']}", sha256(ROOT / source["path"]) == source["sha256"])

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_1_contract_evaluation_v1",
        "date": "2026-08-27",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "checks": checks,
        "no_training_or_simulation_executed": True,
        "next_gate": "user_review_before_step31_2_algorithm_implementation",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_1_CONTRACT_AUDIT: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
