#!/usr/bin/env python3
"""Freeze a bounded, development-only Step-30.5 SAC tuning study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE_PROTOCOL = ROOT / "results/step_30_5_training_protocol_v3.json"
BASE_NORMALIZATION = ROOT / "results/step_30_3_lfd_ensemble/normalization.json"
NORMALIZATION = ROOT / "results/step_30_5_training_domain_normalization.json"
PROTOCOL = ROOT / "results/step_30_5_tuning_protocol.json"
CANDIDATE_DIR = ROOT / "results/step_30_5_tuning_candidate_protocols"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    base = json.loads(BASE_PROTOCOL.read_text(encoding="utf-8"))
    old_normalization = json.loads(BASE_NORMALIZATION.read_text(encoding="utf-8"))
    mean = np.asarray(old_normalization["observation_mean"], dtype=np.float64)
    old_std = np.asarray(old_normalization["observation_std"], dtype=np.float64)

    # Floors come only from already-frozen action and safety envelopes. They are
    # not fitted to Step-30.5 outcomes or to shared sealed conditions.
    floor_by_index = {
        11: 1.0,       # raw axial force: normal controlled-contact scale, N
        12: 0.75,      # filtered axial force: normal controlled-contact scale, N
        13: 0.5,       # lateral force Y: 12 sigma remains near the 5 N shield, N
        14: 0.5,       # lateral force Z
        17: 0.0004 / 6.0,              # previous lateral-Y action range / 6
        18: 0.0004 / 6.0,              # previous lateral-Z action range / 6
        19: (2.0 * 0.000872665) / 6.0,  # previous yaw action range / 6
        20: 1.25 / 6.0,                 # previous axial-speed action range / 6
        21: 2.0 / 6.0,                  # encoded compliance range / 6
    }
    new_std = old_std.copy()
    changes = []
    for index, floor in floor_by_index.items():
        new_std[index] = max(new_std[index], floor)
        changes.append(
            {
                "observation_index": index,
                "old_std": float(old_std[index]),
                "physical_floor": float(floor),
                "new_std": float(new_std[index]),
            }
        )
    normalization = {
        "schema": "step_30_5_training_domain_normalization_v1",
        "date": "2026-08-22",
        "observation_mean": mean.tolist(),
        "observation_std": new_std.tolist(),
        "action_low": old_normalization["action_low"],
        "action_high": old_normalization["action_high"],
        "source": "step_30_3_train_only_mean_with_physical_training_domain_std_floors",
        "base_normalization": {
            "path": "results/step_30_3_lfd_ensemble/normalization.json",
            "sha256": sha256(BASE_NORMALIZATION),
        },
        "std_floor_changes": changes,
        "sealed_data_used": False,
        "safety_threshold_changed": False,
    }
    write_json(NORMALIZATION, normalization)

    candidates = [
        {
            "candidate_id": "norm_u4_lr3e4",
            "learning_rate": 3e-4,
            "update_every_environment_steps": 4,
            "rationale": "normalization repair only; isolates the diagnosed defect",
        },
        {
            "candidate_id": "norm_u2_lr3e4",
            "learning_rate": 3e-4,
            "update_every_environment_steps": 2,
            "rationale": "normalization repair plus twice the critic/actor update density",
        },
        {
            "candidate_id": "norm_u2_lr1e4",
            "learning_rate": 1e-4,
            "update_every_environment_steps": 2,
            "rationale": "higher update density with a more conservative optimizer step",
        },
    ]
    tuning_seeds = [305100, 305101]
    stream_starts = {"305100": 3101000, "305101": 3111000}
    candidate_paths = []
    for candidate in candidates:
        payload = json.loads(json.dumps(base))
        payload["schema"] = "step_30_5_tuning_candidate_protocol_v1"
        payload["status"] = "frozen_development_only_tuning_candidate"
        payload["arm"] = f"scratch_safe_residual_sac_tuning_{candidate['candidate_id']}"
        payload["training_seeds"] = tuning_seeds
        payload["training_condition_streams"] = {
            str(seed): {
                "seed_start": stream_starts[str(seed)],
                "condition_count": 4096,
                "generator": "steps.step_30_5_conditions.training_condition",
                "same_ordered_stream_for_all_tuning_candidates": True,
                "reserved_for_step_30_6": False,
            }
            for seed in tuning_seeds
        }
        payload["training"]["environment_steps_per_seed"] = 40000
        payload["training"]["environment_steps_total"] = 80000
        payload["training"]["evaluation_steps"] = [10000, 20000, 30000, 40000]
        payload["training"]["learning_rate"] = candidate["learning_rate"]
        payload["training"]["update_every_environment_steps"] = candidate[
            "update_every_environment_steps"
        ]
        payload["normalization"] = {
            "path": "results/step_30_5_training_domain_normalization.json",
            "sha256": sha256(NORMALIZATION),
            "reason": "physical-domain std floors repair degenerate expert-only contact/action dimensions",
        }
        payload["tuning_candidate"] = candidate
        payload["shared_sealed"]["executed_in_step_30_5"] = False
        payload["fairness_reserved_for_step_30_6"] = []
        payload["step_30_5_completion"] = "development_tuning_only_not_a_final_result"
        payload["next_stop"] = "select_one_candidate_without_shared_sealed_then_freeze_final_five_seed_protocol"
        candidate_path = CANDIDATE_DIR / f"{candidate['candidate_id']}.json"
        write_json(candidate_path, payload)
        candidate_paths.append(
            {
                **candidate,
                "protocol_path": candidate_path.relative_to(ROOT).as_posix(),
                "protocol_sha256": sha256(candidate_path),
            }
        )

    protocol = {
        "schema": "step_30_5_bounded_tuning_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_before_tuning_execution",
        "purpose": "repair diagnosed normalization pathology and select one SAC optimizer configuration",
        "v3_formal_negative_preserved": {
            "path": "results/step_30_5_training_v3.json",
            "sha256": sha256(ROOT / "results/step_30_5_training_v3.json"),
            "may_be_overwritten": False,
        },
        "diagnosis": {
            "lateral_force_std_was_1e_minus_6_n": True,
            "previous_axial_speed_std_was_0p0114": True,
            "effect": "ordinary learned contact/action states can exceed the 12-sigma OOD gate and destabilize critic inputs",
            "safety_gate_relaxed": False,
        },
        "normalization": {
            "path": NORMALIZATION.relative_to(ROOT).as_posix(),
            "sha256": sha256(NORMALIZATION),
        },
        "tuning_seeds": tuning_seeds,
        "tuning_stream_starts": stream_starts,
        "same_training_streams_across_candidates": True,
        "environment_steps_per_candidate": 80000,
        "candidates": candidate_paths,
        "selection_rule": [
            "maximize_count_of_learning_qualified_tuning_seeds",
            "minimize_median_steps_to_joint_26_of_32_success_and_0p80_authority",
            "maximize_minimum_selected_learning_authority",
            "maximize_total_selected_success",
            "minimize_update_density_then_learning_rate_then_candidate_id",
        ],
        "fixed_across_candidates": [
            "actor_and_critic_architecture",
            "reward_function",
            "action_bounds",
            "traditional_safety_shield",
            "development_conditions_and_faults",
            "checkpoint_eligibility_and_selection",
        ],
        "final_confirmation": {
            "training_seeds": [305000, 305001, 305002, 305003, 305004],
            "environment_steps_per_seed": 80000,
            "same_step_30_5_30_6_streams": True,
            "shared_sealed_executed": False,
        },
        "shared_sealed": {
            "path": "results/step_30_5_30_6_shared_sealed_conditions.json",
            "sha256": sha256(ROOT / "results/step_30_5_30_6_shared_sealed_conditions.json"),
            "executed": False,
        },
    }
    write_json(PROTOCOL, protocol)
    print(
        "STEP_30_5_TUNING_PROTOCOL_BUILD: PASS "
        f"({len(candidates)} candidates, {len(tuning_seeds)} tuning seeds, sealed closed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
