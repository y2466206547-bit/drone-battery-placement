#!/usr/bin/env python3
"""Freeze the paired LfD-initialized SAC protocol for Step-30.6."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/step_30_5_training_protocol_v4.json"
INITIALIZERS = ROOT / "results/step_30_6_lfd_initialization_training.json"
OUTPUT = ROOT / "results/step_30_6_training_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.6 training protocol")
    payload = json.loads(BASE.read_text(encoding="utf-8"))
    initializers = json.loads(INITIALIZERS.read_text(encoding="utf-8"))
    if not initializers["accepted"] or len(initializers["members"]) != 5:
        raise RuntimeError("LfD initializers are not accepted")
    payload["schema"] = "step_30_6_lfd_initialized_sac_training_protocol_v1"
    payload["status"] = "frozen_before_lfd_initialized_sac_training"
    payload["arm"] = "lfd_initialized_safe_residual_sac"
    payload["algorithm"]["actor_initialization"] = "matched_generalized_lfd_member_mean_pathway"
    payload["algorithm"]["critic_initialization"] = "random_identical_seed_constructor_to_scratch_v4"
    payload["algorithm"]["lfd_weights_loaded"] = True
    payload["lfd_initializers"] = {
        "training_result_path": INITIALIZERS.relative_to(ROOT).as_posix(),
        "training_result_sha256": sha256(INITIALIZERS),
        "initialization_test_path": "results/step_30_6_lfd_sac_initialization_tests.json",
        "initialization_test_sha256": sha256(ROOT / "results/step_30_6_lfd_sac_initialization_tests.json"),
        "seed_mapping": {
            str(row["paired_rl_seed"]): {"path": row["path"], "sha256": row["sha256"]}
            for row in initializers["members"]
        },
        "log_std_critic_temperature_pretrained": False,
    }
    payload["scratch_v4_reference"] = {
        "path": "results/step_30_5_training_v4.json",
        "sha256": sha256(ROOT / "results/step_30_5_training_v4.json"),
        "median_steps_to_joint_qualification": 20000.0,
        "qualified_seed_count": 5,
    }
    payload["sample_efficiency_gate"] = {
        "primary_common_evaluation_grid": payload["training"]["evaluation_steps"],
        "scratch_median_steps": 20000.0,
        "maximum_ratio": 0.75,
        "maximum_lfd_initialized_median_steps": 15000.0,
        "note": "With the common 10k grid, a passing finite nonzero median must be at most 10k; step zero is valid LfD initialization competence but demonstration cost is reported separately.",
    }
    payload["fairness_against_scratch_v4"] = {
        "same_training_seeds": True,
        "same_ordered_training_condition_streams": True,
        "same_environment_steps": True,
        "same_learning_starts_and_random_exploration": True,
        "same_update_density_learning_rate_and_batch": True,
        "same_architecture_except_mean_path_initialization": True,
        "same_reward_action_bounds_observation_and_shield": True,
        "same_development_and_shared_sealed_conditions": True,
        "only_mean_actor_initialization_differs": True,
    }
    payload["shared_sealed"]["executed_in_step_30_5"] = False
    payload["shared_sealed"]["executed_in_step_30_6_training"] = False
    payload["frozen_source_hashes"].update(
        {
            "steps/step_30_6_lfd_sac_initialization.py": sha256(ROOT / "steps/step_30_6_lfd_sac_initialization.py"),
            "tools/train_step_30_6_lfd_initialized_sac.py": sha256(ROOT / "tools/train_step_30_6_lfd_initialized_sac.py"),
            "tools/evaluate_step_30_6_lfd_initialized_sac.py": sha256(ROOT / "tools/evaluate_step_30_6_lfd_initialized_sac.py"),
            "tools/build_step_30_6_training_protocol.py": sha256(ROOT / "tools/build_step_30_6_training_protocol.py"),
            "tools/audit_step_30_6_training_protocol.py": sha256(ROOT / "tools/audit_step_30_6_training_protocol.py"),
        }
    )
    payload["step_30_6_completion"] = "five_lfd_initialized_models_frozen_and_independently_reproduced_before_paired_shared_sealed_open"
    payload["next_stop"] = "train_five_lfd_initialized_seeds_then_independent_evaluation_and_user_review_before_shared_sealed"
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_6_TRAINING_PROTOCOL_BUILD: PASS (paired to scratch v4, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
