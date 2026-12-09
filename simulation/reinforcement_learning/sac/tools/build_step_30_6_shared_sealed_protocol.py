#!/usr/bin/env python3
"""Freeze the one-shot Step-30.5/30.6 paired shared-sealed protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_6_shared_sealed_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def frozen_members(training: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "member_index": int(row["member_index"]),
            "seed": int(row["seed"]),
            "model_path": row["model_path"],
            "model_sha256": row["model_sha256"],
            "selected_environment_steps": int(row["selected_environment_steps"]),
        }
        for row in training["members"]
    ]


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite frozen shared-sealed protocol")
    forbidden = [
        ROOT / "results/step_30_5_30_6_shared_sealed_open_marker.json",
        ROOT / "results/step_30_6_shared_sealed_evaluation.json",
        ROOT / "results/step_30_6_shared_sealed_analysis.json",
    ]
    if any(path.exists() for path in forbidden):
        raise RuntimeError("Shared sealed has already been opened or evaluated")

    conditions_path = ROOT / "results/step_30_5_30_6_shared_sealed_conditions.json"
    conditions = json.loads(conditions_path.read_text(encoding="utf-8"))
    scratch_path = ROOT / "results/step_30_5_training_v4.json"
    method_path = ROOT / "results/step_30_6_rehearsal_training.json"
    scratch = json.loads(scratch_path.read_text(encoding="utf-8"))
    method = json.loads(method_path.read_text(encoding="utf-8"))
    scratch_protocol = ROOT / "results/step_30_5_training_protocol_v4.json"
    method_protocol = ROOT / "results/step_30_6_rehearsal_training_protocol.json"
    calibration = ROOT / "results/step_30_2_tier_a_calibration.json"
    sources = [
        "steps/step_30_2_local_insertion_env.py",
        "steps/step_30_5_safe_residual_sac.py",
        "steps/step_30_5_sac_closed_loop.py",
        "steps/step_30_5_sac_evaluation.py",
        "tools/build_step_30_6_shared_sealed_protocol.py",
        "tools/audit_step_30_6_shared_sealed_preopen.py",
        "tools/run_step_30_6_shared_sealed.py",
        "tools/analyze_step_30_6_shared_sealed.py",
        "tools/audit_step_30_6_shared_sealed_result.py",
        "tools/plot_step_30_6_shared_sealed.py",
    ]
    payload = {
        "schema": "step_30_6_shared_sealed_protocol_v1",
        "date": "2026-08-23",
        "status": "frozen_before_authorized_one_shot_open",
        "user_authorization": {
            "received": True,
            "date": "2026-08-23",
            "scope": "follow_recommendation_to_execute_one_paired_shared_sealed_evaluation",
        },
        "prerequisites": {
            "scratch_training_path": scratch_path.relative_to(ROOT).as_posix(),
            "scratch_training_sha256": sha256(scratch_path),
            "scratch_training_accepted": scratch["accepted"] is True,
            "method_training_path": method_path.relative_to(ROOT).as_posix(),
            "method_training_sha256": sha256(method_path),
            "method_training_accepted": method["accepted"] is True,
            "scratch_protocol_sha256": sha256(scratch_protocol),
            "method_protocol_sha256": sha256(method_protocol),
            "step_30_6_checkpoint_audit_passed": True,
        },
        "sealed_cohort": {
            "path": conditions_path.relative_to(ROOT).as_posix(),
            "file_sha256": sha256(conditions_path),
            "canonical_condition_sha256": canonical_hash(conditions["conditions"]),
            "condition_count": 40,
            "condition_ids_in_frozen_order": [row["condition_id"] for row in conditions["conditions"]],
            "used_before_authorized_open": False,
        },
        "arms": {
            "reference": {
                "arm_id": "scratch_sac_v4",
                "training_steps_total": 400000,
                "members": frozen_members(scratch),
            },
            "method": {
                "arm_id": "lfd_rehearsal_sac",
                "training_steps_total": 400000,
                "offline_demonstration_train_decisions": 40634,
                "members": frozen_members(method),
            },
        },
        "fairness": {
            "paired_by_training_seed_and_sealed_condition": True,
            "members_per_arm": 5,
            "conditions_per_member": 40,
            "episodes_per_arm": 200,
            "same_environment_reward_action_bounds_shield_and_calibration": True,
            "deterministic_actor_mean_action": True,
            "model_selection_or_tuning_after_open": False,
            "rerun_after_open": False,
        },
        "execution": {
            "device": "cpu",
            "torch_threads": 1,
            "calibration_path": calibration.relative_to(ROOT).as_posix(),
            "calibration_sha256": sha256(calibration),
            "observation_z_threshold": 12.0,
            "maximum_decisions": 480,
            "maximum_axial_force_n": 30.0,
            "open_marker_created_before_first_episode": True,
        },
        "analysis_contract": {
            "primary_metrics": ["paired_success", "unsafe_events", "maximum_axial_force_n"],
            "secondary_metrics": ["paired_both_success_decision_count", "learned_authority_fraction", "peak_force"],
            "success_comparison": "paired totals, per-seed differences, discordant-pair exact two-sided binomial test, and hierarchical bootstrap rate-difference CI",
            "decision_comparison": "reference minus method among paired both-success episodes; per-seed medians and hierarchical bootstrap median CI",
            "force_comparison": "reference minus method among paired both-success episodes; descriptive per-seed medians and hierarchical bootstrap median CI",
            "bootstrap_draws": 100000,
            "bootstrap_seed": 306601,
            "hierarchy": "resample five training seeds with replacement, then forty sealed conditions within each sampled seed",
            "reliability_preserved_rule": "method_total_successes_at_least_reference_total_successes_and_zero_unsafe_events",
            "independent_decision_efficiency_rule": "hierarchical_bootstrap_95_percent_lower_bound_strictly_above_zero",
            "sample_efficiency_source": "frozen development qualification only; scratch median 20000 RL steps versus LfD initialization 0 RL steps, with 40634 demonstration decisions reported separately",
            "multiplicity_boundary": "decision and force are secondary; no post-open threshold selection",
        },
        "frozen_source_hashes": {path: sha256(ROOT / path) for path in sources},
        "outputs": {
            "open_marker": "results/step_30_5_30_6_shared_sealed_open_marker.json",
            "raw_evaluation": "results/step_30_6_shared_sealed_evaluation.json",
            "analysis": "results/step_30_6_shared_sealed_analysis.json",
            "result_audit": "results/step_30_6_shared_sealed_result_audit.json",
            "plot": "results/step_30_6_shared_sealed_comparison.png",
        },
        "next_stop": "complete_one_shot_analysis_and_freeze_then_user_review_before_step_30_7",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_6_SHARED_SEALED_PROTOCOL: FROZEN (5x40 pairs/arm, one shot)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
