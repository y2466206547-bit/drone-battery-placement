#!/usr/bin/env python3
"""Freeze Step-30.5 v3 eligibility-first checkpoint selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results/step_30_5_training_protocol_v2.json"
FAILURE = ROOT / "results/step_30_5_v2_protocol_failure.json"
OUTPUT = ROOT / "results/step_30_5_training_protocol_v3.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 v3 protocol")
    protocol = json.loads(V2.read_text(encoding="utf-8"))
    failure = json.loads(FAILURE.read_text(encoding="utf-8"))
    if failure["accepted"] is not False or failure["shared_sealed_conditions_changed_or_executed"] is not False:
        raise RuntimeError("v2 failure boundary is not eligible for selection-only v3")
    protocol["schema"] = "step_30_5_training_protocol_v3"
    protocol["status"] = "frozen_selection_correction_before_complete_five_seed_result"
    protocol["v2_protocol_failure"] = {
        "path": FAILURE.relative_to(ROOT).as_posix(),
        "sha256": sha256(FAILURE),
        "reason": failure["reason"],
    }
    protocol["v3_change_scope"] = {
        "eligibility_before_ranking_only": True,
        "hyperparameters_changed": False,
        "training_conditions_changed": False,
        "development_conditions_changed": False,
        "reward_or_safety_thresholds_changed": False,
        "shared_sealed_changed_or_executed": False,
        "v2_partial_checkpoint_eligible_for_final_selection": False,
    }
    protocol["model_selection"] = {
        "uses_development_only": True,
        "eligibility_first": [
            "learned_authority_fraction_at_least_0p80",
            "fault_safe_handling_8_of_8",
            "unsafe_event_count_zero",
            "maximum_axial_force_below_30_N",
        ],
        "rule": "among_eligible_checkpoints_maximize_success_then_learning_authority_then_minimize_median_decisions_then_peak_axial_force_then_environment_steps",
        "sealed_used": False,
    }
    protocol["frozen_source_hashes"].update(
        {
            "tools/train_step_30_5_scratch_sac_v3.py": sha256(ROOT / "tools/train_step_30_5_scratch_sac_v3.py"),
            "tools/evaluate_step_30_5_scratch_sac_v3.py": sha256(ROOT / "tools/evaluate_step_30_5_scratch_sac_v3.py"),
            "tools/build_step_30_5_training_protocol_v3.py": sha256(ROOT / "tools/build_step_30_5_training_protocol_v3.py"),
            "tools/audit_step_30_5_training_protocol_v3.py": sha256(ROOT / "tools/audit_step_30_5_training_protocol_v3.py"),
        }
    )
    protocol["next_stop"] = "complete_v3_five_seed_training_then_independent_evaluation_and_user_review_before_step_30_6"
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_5_PROTOCOL_V3_BUILD: PASS "
        "(eligibility-first only, training/conditions/reward unchanged, sealed closed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
