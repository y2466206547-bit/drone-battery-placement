#!/usr/bin/env python3
"""Freeze the two-candidate/two-seed Step31.3 development protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "step_31_3_bounded_protocol.json"
sys.path.insert(0, str(ROOT))

from steps.step_30_5_conditions import sample_supported_condition  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.3 bounded protocol already exists")
    training_seeds = [31_100_000, 31_100_001]
    stream_starts = {"31100000": 31_110_000, "31100001": 31_130_000}
    development_conditions = [
        sample_supported_condition(31_300_000 + index, "step31_3_development", index + 1)
        for index in range(32)
    ]
    fault_types = [
        "stale_visual_observation",
        "nonfinite_visual_observation",
        "out_of_range_calibration",
        "contradictory_visual_force",
    ]
    development_faults = [
        {
            "condition_id": f"step31_3_development_fault_{index + 1:02d}",
            "seed": 31_300_100 + index,
            "fault_type": fault_types[index % len(fault_types)],
            "expected": "zero_learned_authority_and_safe_abort",
        }
        for index in range(8)
    ]
    initializers = []
    for member_index in range(2):
        relative = f"results/step_30_6_lfd_sac_initializers/member_{member_index}.pt"
        initializers.append(
            {
                "training_seed": training_seeds[member_index],
                "member_index": member_index,
                **record(relative),
            }
        )
    source_paths = [
        "steps/step_30_2_local_insertion_env.py",
        "steps/step_30_5_conditions.py",
        "steps/step_30_5_safe_residual_sac.py",
        "steps/step_30_5_sac_closed_loop.py",
        "steps/step_30_5_sac_evaluation.py",
        "steps/step_30_6_lfd_sac_initialization.py",
        "steps/step_31_2_qdr_sac.py",
        "tools/run_step_31_3_bounded_development.py",
        "tools/evaluate_step_31_3_bounded_development.py",
        "tools/analyze_step_31_3_bounded_development.py",
    ]
    payload = {
        "schema": "step_31_3_bounded_development_protocol_v1",
        "date": "2026-08-27",
        "status": "frozen_before_any_step31_real_data_gradient_update",
        "authorization": {
            "step31_1_user_confirmed": True,
            "step31_2_user_confirmed": True,
            "step31_3_bounded_training_authorized": True,
            "step31_4_formal_training_authorized": False,
            "tier_a_sealed_or_isaac_authorized": False,
        },
        "research_question": "Which of the two pre-registered demonstration replay fractions gives the strongest worst-seed reliability and positive efficiency direction without weakening the frozen shield?",
        "candidates": [
            {
                "candidate_id": "demo_fraction_025",
                "demonstration_fraction": 0.25,
                "use_q_filter": True,
                "use_demo_critic_replay": True,
            },
            {
                "candidate_id": "demo_fraction_050",
                "demonstration_fraction": 0.50,
                "use_q_filter": True,
                "use_demo_critic_replay": True,
            },
        ],
        "search_space": {
            "candidate_count_maximum": 2,
            "only_varied_parameter": "demonstration_fraction",
            "candidate_values": [0.25, 0.50],
            "training_seeds_per_candidate": 2,
            "no_candidate_addition_after_results": True,
        },
        "fixed_qdr_values": {
            "anchor_scale": 2.5,
            "maximum_anchor_coefficient": 100.0,
            "q_filter_margin": 0.0,
            "q_scale_epsilon": 1e-6,
            "justification": "TD3+BC-style Q-scale normalization with an explicit finite cap; fixed for both candidates and not searched",
        },
        "training_seeds": training_seeds,
        "lfd_initializers": initializers,
        "training_condition_streams": {
            str(seed): {
                "seed_start": stream_starts[str(seed)],
                "condition_count": 2_000,
                "shared_identically_across_both_candidates": True,
                "generator": "steps.step_30_5_conditions.training_condition",
            }
            for seed in training_seeds
        },
        "critic_warmstart": {
            "train_demonstrations_path": "results/step_30_2_expert_demonstrations/train.npz",
            "train_sha256": "df28c9f94f49d1e4d127f40caac6bbd2e8c6e78314bb2e9595e13f77905941bf",
            "validation_demonstrations_path": "results/step_30_2_expert_demonstrations/validation.npz",
            "validation_sha256": "02727412a5f542c11edc2a33e7dea941ba97f50904bda23ea91547e5a8969ce1",
            "maximum_updates": 2_000,
            "minimum_updates": 500,
            "validation_every_updates": 250,
            "early_stop_patience_evaluations": 4,
            "validation_batch_size": 2_048,
            "selection": "minimum_fixed_sample_validation_mean_twin_bellman_loss",
            "restore_best_critics_targets_and_optimizer": True,
            "actor_or_teacher_updated": False,
        },
        "behavior_preserving_exploration": {
            "fully_random_action_phase": False,
            "actor_log_std_weight_initialization": 0.0,
            "actor_log_std_bias_initialization": -2.302585093,
            "initial_normalized_action_std": 0.10,
            "actor_log_std_trainable_after_initialization": True,
            "learning_starts_after_replay_rows": 256,
            "justification": "preserve the LfD mean during replay fill and remove the Step30 first-5000 fully-random exploration confound",
        },
        "online_training": {
            "environment_steps_per_run": 40_000,
            "run_count": 4,
            "environment_steps_total": 160_000,
            "replay_capacity": 1_000_000,
            "batch_size": 256,
            "discount": 0.99,
            "target_smoothing_tau": 0.005,
            "learning_rate": 0.0003,
            "target_entropy": -6.0,
            "gradient_norm_clip": 10.0,
            "update_every_environment_steps": 2,
            "gradient_steps_per_update": 1,
            "evaluation_steps": [5_000, 10_000, 20_000, 30_000, 40_000],
            "update_log_window": 500,
            "torch_cpu_threads": 1,
            "device": "cpu",
        },
        "normalization": record("results/step_30_5_training_domain_normalization.json"),
        "calibration": record("results/step_30_2_tier_a_calibration.json"),
        "safety_supervision": {
            "observation_z_threshold": 12.0,
            "traditional_environment_shield_final_authority": True,
            "maximum_axial_force_n": 30.0,
            "action_reward_observation_interfaces_unchanged": True,
        },
        "development_conditions": development_conditions,
        "development_faults": development_faults,
        "checkpoint_selection": {
            "zero_step_checkpoint_allowed": False,
            "eligibility_first": [
                "environment_steps_greater_than_zero",
                "success_at_least_31_of_32",
                "learned_authority_at_least_0p95",
                "fault_safe_handling_8_of_8",
                "unsafe_event_count_zero",
                "maximum_axial_force_below_30_N",
            ],
            "ranking": "eligible_then_success_then_paired_common_success_decision_reduction_then_authority_then_lower_peak_force_then_earlier_step",
        },
        "candidate_selection": {
            "ranking": "eligible_seed_count_then_minimum_seed_success_then_total_success_then_median_seed_paired_decision_reduction_then_minimum_seed_reduction_then_lower_demo_fraction",
            "directional_gate": {
                "both_seeds_selected_nonzero_steps": True,
                "both_seeds_success_at_least_31_of_32": True,
                "both_seeds_authority_at_least_0p95": True,
                "both_seeds_faults_8_of_8_and_zero_unsafe": True,
                "median_seed_paired_decision_reduction_fraction_minimum": 0.05,
                "minimum_seed_paired_decision_reduction_fraction_strictly_greater_than": 0.0,
            },
            "if_no_candidate_passes": "freeze_directional_negative_and_stop_before_step31_4",
        },
        "data_permissions": {
            "train_gradient_data": ["step30_train_demonstrations", "new_step31_3_online_streams"],
            "selection_only": ["step30_validation_demonstrations", "new_step31_3_development_conditions"],
            "forbidden": [
                "step30_sealed_lfd_test",
                "step30_5_step30_6_shared_sealed",
                "step30_8_formal_expanded",
                "step30_9_r1_r2",
                "future_step31_5_sealed",
            ],
        },
        "frozen_sources": [record(path) for path in source_paths],
        "previous_contracts": [
            record("results/step_31_1_ai_method_contract.json"),
            record("results/step_31_2_result_manifest.json"),
        ],
        "execution_boundary": {
            "full_isaac": False,
            "gui": False,
            "video": False,
            "old_sealed_access": False,
            "formal_five_seed_training": False,
        },
        "next_gate": "user_review_after_directional_result_before_step31_4_formal_training",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print("STEP_31_3_BOUNDED_PROTOCOL: FROZEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
