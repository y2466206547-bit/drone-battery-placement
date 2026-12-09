#!/usr/bin/env python3
"""Freeze Step-30.6 LfD-to-SAC actor adaptation before training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_6_lfd_initialization_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.6 initialization protocol")
    training_30_3 = json.loads((ROOT / "results/step_30_3_training.json").read_text(encoding="utf-8"))
    models = []
    for index, model in enumerate(training_30_3["models"]):
        models.append(
            {
                "member_index": index,
                "lfd_member": item(model["path"]),
                "bootstrap_seed": 303000 + index,
                "paired_rl_seed": 305000 + index,
                "output": f"results/step_30_6_lfd_sac_initializers/member_{index}.pt",
            }
        )
    payload = {
        "schema": "step_30_6_lfd_sac_initialization_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_before_initialization_adaptation",
        "purpose": "adapt each frozen generalized-LfD deterministic actor to the Step-30.5 physical-domain normalizer",
        "data": {
            "train": item("results/step_30_2_expert_demonstrations/train.npz"),
            "validation": item("results/step_30_2_expert_demonstrations/validation.npz"),
            "sealed_lfd_test_opened": False,
            "step_30_5_30_6_shared_sealed_opened": False,
            "historical_formal_data_used": False,
        },
        "normalization": item("results/step_30_5_training_domain_normalization.json"),
        "member_mapping": models,
        "transfer_scope": {
            "hidden_1": True,
            "hidden_2": True,
            "mean_head": True,
            "log_std_head": False,
            "critics": False,
            "target_critics": False,
            "entropy_temperature": False,
            "claim": "behavior_cloning_actor_initialization_only",
        },
        "optimization": {
            "optimizer": "Adam",
            "learning_rate": 3e-4,
            "weight_decay": 1e-5,
            "batch_size": 512,
            "maximum_epochs": 160,
            "minimum_epochs": 30,
            "early_stopping_patience": 20,
            "gradient_norm_clip": 5.0,
            "rare_training_weight": 8.0,
            "loss": "normalized_action_MSE",
            "selection": "validation_overall_MSE_plus_rare_MSE",
            "condition_level_bootstrap_reproduced": True,
        },
        "acceptance": {
            "five_initializers": True,
            "validation_normalized_mae_max": 0.08,
            "validation_p95_absolute_error_max": 0.25,
            "rare_normalized_mae_max": 0.15,
            "all_outputs_bounded_and_finite": True,
            "log_std_preservation_unit_test": True,
        },
        "sources": [
            item("steps/step_30_3_generalized_lfd.py"),
            item("steps/step_30_5_safe_residual_sac.py"),
            item("steps/step_30_6_lfd_sac_initialization.py"),
            item("tools/train_step_30_6_lfd_actor_initializers.py"),
            item("tools/test_step_30_6_lfd_sac_initialization.py"),
        ],
        "next_stop": "train_and_independently_test_five_initializers_before_freezing_rl_protocol",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_6_LFD_INITIALIZATION_PROTOCOL_BUILD: PASS (5 mapped members, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
