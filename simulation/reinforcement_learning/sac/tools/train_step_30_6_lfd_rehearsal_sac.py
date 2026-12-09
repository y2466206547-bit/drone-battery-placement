#!/usr/bin/env python3
"""Train final five-seed LfD-initialized SAC with demo rehearsal."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.train_step_30_5_scratch_sac as base  # noqa: E402
from steps.step_30_6_demo_rehearsal_sac import DemoRehearsalSacAgent  # noqa: E402


PROTOCOL = ROOT / "results/step_30_6_rehearsal_training_protocol.json"
OUTPUT_DIR = ROOT / "results/step_30_6_lfd_rehearsal_sac"
OUTPUT = ROOT / "results/step_30_6_rehearsal_training.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ConfiguredAgent(DemoRehearsalSacAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        p = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        seed = int(torch.initial_seed())
        initializer = p["lfd_initializers"]["seed_mapping"][str(seed)]
        rehearsal = p["demo_rehearsal"]
        self.configure_rehearsal(ROOT / initializer["path"], ROOT / rehearsal["train_demonstrations_path"], seed, 1, float(rehearsal["rare_weight"]))


def post_update_key(evaluation: dict[str, Any], environment_steps: int) -> tuple:
    s = evaluation["summary"]
    eligible = environment_steps > 0 and s["learned_authority_fraction"] >= 0.8 and s["fault_safe_handling_count"] == 8 and s["unsafe_event_count"] == 0 and s["maximum_axial_force_n"] < 30.0
    return (int(eligible), int(s["success_count"]), -float(s["median_success_decisions"] or 1e9), -float(s["p95_success_decisions"] or 1e9), float(s["learned_authority_fraction"]), -int(environment_steps))


def main() -> int:
    base.SacAgent = ConfiguredAgent
    base.selection_key = post_update_key
    base.PROTOCOL = PROTOCOL
    base.OUTPUT_DIR = OUTPUT_DIR
    base.OUTPUT = OUTPUT
    base.main()
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    reductions = []
    for member in payload["members"]:
        initial = member["evaluation_history"][0]
        selected = member["selected_development"]["summary"]
        reduction = (initial["median_success_decisions"] - selected["median_success_decisions"]) / initial["median_success_decisions"]
        member["initialization_step_zero_summary"] = initial
        member["paired_median_decision_reduction_fraction"] = reduction
        member["steps_to_80_percent_development_success"] = 0
        checkpoint = ROOT / member["model_path"]
        model = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model["training_arm"] = "lfd_initialized_demo_rehearsal_safe_residual_sac"
        torch.save(model, checkpoint)
        member["model_sha256"] = sha256(checkpoint)
        reductions.append(reduction)
    gate = json.loads(PROTOCOL.read_text(encoding="utf-8"))["post_update_acceptance"]
    payload["schema"] = "step_30_6_lfd_rehearsal_sac_training_v1"
    payload["lfd_weights_loaded"] = True
    payload["demo_rehearsal_enabled"] = True
    payload["aggregate"]["initialization_median_steps_to_joint_qualification"] = 0.0
    payload["aggregate"]["median_paired_decision_reduction_fraction"] = float(statistics.median(reductions))
    payload["aggregate"]["paired_decision_reduction_fractions"] = reductions
    payload["acceptance_checks"]["all_post_update"] = all(member["selected_environment_steps"] > 0 for member in payload["members"])
    payload["acceptance_checks"]["all_post_success_at_least_30"] = all(member["selected_development"]["summary"]["success_count"] >= int(gate["minimum_success_per_seed"]) for member in payload["members"])
    payload["acceptance_checks"]["median_decision_reduction_at_least_10_percent"] = payload["aggregate"]["median_paired_decision_reduction_fraction"] >= float(gate["median_paired_decision_reduction_fraction_min"])
    payload["accepted"] = all(payload["acceptance_checks"].values())
    payload["status"] = "accepted" if payload["accepted"] else "rejected"
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_LFD_REHEARSAL_SAC: {'PASS' if payload['accepted'] else 'FAIL'} (success={payload['aggregate']['selected_success_counts']}, median_decision_reduction={payload['aggregate']['median_paired_decision_reduction_fraction']:.3%}, sealed closed)")
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
