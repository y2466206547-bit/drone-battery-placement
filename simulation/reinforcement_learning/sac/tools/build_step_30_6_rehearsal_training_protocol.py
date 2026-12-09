#!/usr/bin/env python3
"""Freeze the final five-seed LfD-rehearsal SAC protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/step_30_6_training_protocol.json"
TUNING = ROOT / "results/step_30_6_rehearsal_tuning_results.json"
OUTPUT = ROOT / "results/step_30_6_rehearsal_training_protocol.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite final rehearsal protocol")
    payload = json.loads(BASE.read_text(encoding="utf-8"))
    tuning = json.loads(TUNING.read_text(encoding="utf-8"))
    if tuning["selected_candidate_id"] != "rehearsal_every_1":
        raise RuntimeError("Rehearsal tuning winner changed")
    payload["schema"] = "step_30_6_lfd_rehearsal_sac_training_protocol_v1"
    payload["status"] = "frozen_before_five_seed_training"
    payload["arm"] = "lfd_initialized_demo_rehearsal_safe_residual_sac"
    payload["demo_rehearsal"] = {
        "enabled": True,
        "every_sac_updates": 1,
        "train_demonstrations_path": "results/step_30_2_expert_demonstrations/train.npz",
        "train_demonstrations_sha256": sha256(ROOT / "results/step_30_2_expert_demonstrations/train.npz"),
        "rare_weight": 8.0,
        "critic_rehearsal": False,
    }
    payload["rehearsal_tuning"] = {
        "path": TUNING.relative_to(ROOT).as_posix(),
        "sha256": sha256(TUNING),
        "selected": tuning["selected_candidate_id"],
        "tuning_seeds_disjoint_from_final": True,
    }
    payload["post_update_model_selection"] = {
        "step_zero_eligible_for_final_model": False,
        "eligibility": "environment_steps_gt_0_and_authority_at_least_0p80_and_safe",
        "rule": "maximize_success_then_minimize_median_and_p95_success_decisions_then_maximize_authority_then_earlier_step",
    }
    payload["post_update_acceptance"] = {
        "minimum_success_per_seed": 30,
        "all_five_post_update_models": True,
        "median_paired_decision_reduction_fraction_min": 0.10,
        "faults_each_seed": "8_of_8",
        "unsafe_events": 0,
        "maximum_axial_force_n": 30.0,
    }
    payload["naive_lfd_init_ablation"] = {
        "path": "results/step_30_6_training.json",
        "sha256": sha256(ROOT / "results/step_30_6_training.json"),
        "selected_all_step_zero": True,
    }
    payload["frozen_source_hashes"].update({
        "steps/step_30_6_demo_rehearsal_sac.py": sha256(ROOT / "steps/step_30_6_demo_rehearsal_sac.py"),
        "tools/train_step_30_6_lfd_rehearsal_sac.py": sha256(ROOT / "tools/train_step_30_6_lfd_rehearsal_sac.py"),
        "tools/evaluate_step_30_6_lfd_rehearsal_sac.py": sha256(ROOT / "tools/evaluate_step_30_6_lfd_rehearsal_sac.py"),
        "tools/build_step_30_6_rehearsal_training_protocol.py": sha256(ROOT / "tools/build_step_30_6_rehearsal_training_protocol.py"),
        "tools/audit_step_30_6_rehearsal_training_protocol.py": sha256(ROOT / "tools/audit_step_30_6_rehearsal_training_protocol.py"),
    })
    payload["shared_sealed"]["executed_in_step_30_6_rehearsal_training"] = False
    payload["next_stop"] = "complete_five_seed_post_update_models_and_independent_evaluation_before_shared_sealed"
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_6_REHEARSAL_TRAINING_PROTOCOL: PASS (five seeds, post-update required, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
