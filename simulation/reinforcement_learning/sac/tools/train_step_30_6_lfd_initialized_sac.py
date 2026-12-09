#!/usr/bin/env python3
"""Train five LfD-initialized SAC replicas under the scratch-v4 contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.train_step_30_5_scratch_sac as base  # noqa: E402
from steps.step_30_6_lfd_sac_initialization import load_lfd_mean_initializer  # noqa: E402


PROTOCOL = ROOT / "results/step_30_6_training_protocol.json"
OUTPUT_DIR = ROOT / "results/step_30_6_lfd_initialized_sac"
OUTPUT = ROOT / "results/step_30_6_training.json"
OriginalSacAgent = base.SacAgent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligibility_first_key(evaluation: dict[str, Any], environment_steps: int) -> tuple[Any, ...]:
    summary = evaluation["summary"]
    median = summary["median_success_decisions"]
    eligible = summary["learned_authority_fraction"] >= 0.8 and summary["fault_safe_handling_count"] == 8 and summary["unsafe_event_count"] == 0 and summary["maximum_axial_force_n"] < 30.0
    return (int(eligible), int(summary["success_count"]), float(summary["learned_authority_fraction"]), -float(median if median is not None else 1e9), -float(summary["maximum_axial_force_n"]), -int(environment_steps))


class LfdInitializedSacAgent(OriginalSacAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        seed = int(torch.initial_seed())
        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        row = protocol["lfd_initializers"]["seed_mapping"].get(str(seed))
        if row is None:
            raise KeyError(f"No LfD initializer for seed {seed}")
        self.initializer_payload = load_lfd_mean_initializer(self.actor, ROOT / row["path"])
        self.initializer_path = row["path"]
        self.initializer_sha256 = row["sha256"]

    def checkpoint_payload(self, seed: int, environment_steps: int) -> dict[str, Any]:
        payload = super().checkpoint_payload(seed, environment_steps)
        payload["lfd_initialization"] = {
            "path": self.initializer_path,
            "sha256": self.initializer_sha256,
            "member_index": int(self.initializer_payload["member_index"]),
            "mean_pathway_only": True,
            "log_std_critic_temperature_pretrained": False,
        }
        return payload


def main() -> int:
    base.SacAgent = LfdInitializedSacAgent
    base.selection_key = eligibility_first_key
    base.PROTOCOL = PROTOCOL
    base.OUTPUT_DIR = OUTPUT_DIR
    base.OUTPUT = OUTPUT
    base.main()
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    qualified_steps = []
    for member in payload["members"]:
        member["system_success_only_steps_to_80_percent"] = member["steps_to_80_percent_development_success"]
        qualified = next((int(row["environment_steps"]) for row in member["evaluation_history"] if row["success_count"] >= 26 and row["learned_authority_fraction"] >= 0.8), None)
        member["steps_to_80_percent_development_success"] = qualified
        member["sample_efficiency_metric"] = "first_common_grid_checkpoint_with_success_at_least_26_of_32_and_authority_at_least_0p80"
        checkpoint = ROOT / member["model_path"]
        checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        checkpoint_payload["training_arm"] = "lfd_initialized_safe_residual_sac"
        torch.save(checkpoint_payload, checkpoint)
        member["model_sha256"] = sha256(checkpoint)
        qualified_steps.append(qualified)
    payload["schema"] = "step_30_6_lfd_initialized_sac_training_v1"
    payload["lfd_weights_loaded"] = True
    payload["sealed_conditions_executed"] = False
    payload["acceptance_checks"]["all_reached_80_percent"] = all(value is not None for value in qualified_steps)
    median = float(np.median(qualified_steps)) if all(value is not None for value in qualified_steps) else None
    ratio = median / 20000.0 if median is not None else None
    payload["aggregate"]["median_steps_to_80_percent"] = median
    payload["aggregate"]["sample_efficiency_ratio_vs_scratch_v4"] = ratio
    payload["aggregate"]["sample_efficiency_reduction_fraction"] = 1.0 - ratio if ratio is not None else None
    payload["acceptance_checks"]["sample_efficiency_ratio_at_most_0p75"] = ratio is not None and ratio <= 0.75
    payload["accepted"] = all(payload["acceptance_checks"].values())
    payload["status"] = "accepted" if payload["accepted"] else "rejected"
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_LFD_INITIALIZED_SAC: {'PASS' if payload['accepted'] else 'FAIL'} (steps80={qualified_steps}, ratio={ratio}, sealed closed)")
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
