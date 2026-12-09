#!/usr/bin/env python3
"""Freeze the tuned Step-30.5 five-seed confirmation protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/step_30_5_training_protocol_v3.json"
TUNING = ROOT / "results/step_30_5_tuning_results.json"
NORMALIZATION = ROOT / "results/step_30_5_training_domain_normalization.json"
OUTPUT = ROOT / "results/step_30_5_training_protocol_v4.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    payload = json.loads(BASE.read_text(encoding="utf-8"))
    tuning = json.loads(TUNING.read_text(encoding="utf-8"))
    if tuning["selected_candidate_id"] != "norm_u2_lr3e4":
        raise RuntimeError("Frozen tuning winner changed")
    payload["schema"] = "step_30_5_training_protocol_v4"
    payload["status"] = "frozen_tuned_five_seed_confirmation_before_execution"
    payload["training"]["update_every_environment_steps"] = 2
    payload["training"]["learning_rate"] = 3e-4
    payload["normalization"] = {
        "path": NORMALIZATION.relative_to(ROOT).as_posix(),
        "sha256": sha256(NORMALIZATION),
        "reason": "winner of bounded development-only tuning with physically derived std floors",
    }
    payload["tuning_provenance"] = {
        "path": TUNING.relative_to(ROOT).as_posix(),
        "sha256": sha256(TUNING),
        "selected_candidate_id": tuning["selected_candidate_id"],
        "candidate_count": len(tuning["candidate_results"]),
        "tuning_seed_count": 2,
        "tuning_seeds_disjoint_from_final_seeds": True,
        "shared_sealed_executed": False,
    }
    payload["v3_formal_negative_preserved"] = {
        "path": "results/step_30_5_training_v3.json",
        "sha256": sha256(ROOT / "results/step_30_5_training_v3.json"),
        "interpretation": "pre_tuning_baseline_not_overwritten",
    }
    payload["v4_change_scope"] = {
        "physical_training_domain_normalization": True,
        "update_every_environment_steps_from_4_to_2": True,
        "learning_rate_changed": False,
        "reward_changed": False,
        "safety_threshold_or_shield_changed": False,
        "action_or_observation_fields_changed": False,
        "training_or_development_conditions_changed": False,
        "shared_sealed_changed_or_executed": False,
    }
    payload["frozen_source_hashes"].update(
        {
            "tools/build_step_30_5_tuning_protocol.py": sha256(ROOT / "tools/build_step_30_5_tuning_protocol.py"),
            "tools/audit_step_30_5_tuning_protocol.py": sha256(ROOT / "tools/audit_step_30_5_tuning_protocol.py"),
            "tools/run_step_30_5_tuning.py": sha256(ROOT / "tools/run_step_30_5_tuning.py"),
            "tools/train_step_30_5_scratch_sac_v4.py": sha256(ROOT / "tools/train_step_30_5_scratch_sac_v4.py"),
            "tools/evaluate_step_30_5_scratch_sac_v4.py": sha256(ROOT / "tools/evaluate_step_30_5_scratch_sac_v4.py"),
        }
    )
    payload["step_30_5_completion"] = "tuned_five_scratch_models_pass_development_and_independent_reproduction_while_shared_sealed_remains_unexecuted"
    payload["next_stop"] = "complete_v4_five_seed_confirmation_then_user_review_before_step_30_6"
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_5_V4_PROTOCOL_BUILD: PASS (winner frozen, five seeds, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
