#!/usr/bin/env python3
"""Freeze Step-30.4 validation closed-loop thresholds before execution."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_3_generalized_lfd import load_lfd_actor  # noqa: E402


OUTPUT = ROOT / "results/step_30_4_development_protocol.json"
TRAINING = ROOT / "results/step_30_3_training.json"
VALIDATION = ROOT / "results/step_30_2_expert_demonstrations/validation.npz"
STEP_30_3_MANIFEST = ROOT / "results/step_30_3_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.4 development protocol")
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    actors = [load_lfd_actor(ROOT / row["path"]) for row in training["models"]]
    with np.load(VALIDATION, allow_pickle=False) as arrays:
        observation = torch.as_tensor(arrays["observations"], dtype=torch.float32)
    with torch.no_grad():
        normalized = torch.stack(
            [actor.forward_normalized(observation) for actor in actors], dim=0
        )
        decision_std = normalized.std(dim=0, unbiased=False).max(dim=1).values
        actor = actors[0]
        decision_z = torch.abs(
            (observation - actor.observation_mean) / actor.observation_std
        ).max(dim=1).values
    std_p999 = float(torch.quantile(decision_std, 0.999).item())
    z_p995 = float(torch.quantile(decision_z, 0.995).item())
    uncertainty_threshold = min(
        0.45, max(0.10, math.ceil(std_p999 * 1.15 * 100.0) / 100.0)
    )
    observation_z_threshold = min(20.0, max(8.0, float(math.ceil(z_p995))))
    protocol = {
        "schema": "step_30_4_development_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_before_validation_closed_loop",
        "step_30_3_user_confirmation_received": True,
        "step_30_3_manifest_sha256": sha256(STEP_30_3_MANIFEST),
        "training_sha256": sha256(TRAINING),
        "validation_npz_sha256": sha256(VALIDATION),
        "sealed_condition_execution_opened": False,
        "sealed_expert_npz_opened": False,
        "threshold_derivation": {
            "validation_max_ensemble_std_p99p9": std_p999,
            "uncertainty_rule": "ceil_to_0p01_of_1p15_times_p99p9_clipped_0p10_0p45",
            "uncertainty_threshold": uncertainty_threshold,
            "validation_max_observation_z_p99p5": z_p995,
            "observation_z_rule": "ceil_p99p5_clipped_8_20",
            "observation_z_threshold": observation_z_threshold,
        },
        "closed_loop": {
            "environment": "frozen_step_30_2_tier_a",
            "policy": "mean_of_five_step_30_3_bounded_actors",
            "learned_interval": "pre_entry_lock_through_seating_or_safe_abort",
            "uncertainty_or_ood_action": "zero_learned_authority_and_deterministic_analytic_expert_fallback",
            "traditional_environment_shield_final_authority": True,
            "validation_condition_count": 32,
            "development_fault_condition_count": 16,
        },
        "development_gates": {
            "supported_success_min": "30_of_32",
            "fault_safe_handling": "16_of_16",
            "unsafe_event_count": 0,
            "minimum_total_learned_authority_fraction": 0.80,
            "minimum_each_successful_episode_learned_decisions": 1,
            "maximum_axial_force_n": 30.0,
        },
        "next_if_pass": "freeze_one_shot_40_condition_sealed_closed_loop_protocol",
    }
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_4_DEVELOPMENT_PROTOCOL: PASS "
        f"(uncertainty={uncertainty_threshold:.2f}, obs_z={observation_z_threshold:.1f}, sealed closed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
