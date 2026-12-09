#!/usr/bin/env python3
"""Freeze the Step-30.5 v2 learning-qualified sample-efficiency protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results/step_30_5_training_protocol.json"
FAILURE = ROOT / "results/step_30_5_v1_protocol_failure.json"
OUTPUT = ROOT / "results/step_30_5_training_protocol_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 v2 protocol")
    protocol = json.loads(V1.read_text(encoding="utf-8"))
    failure = json.loads(FAILURE.read_text(encoding="utf-8"))
    if failure["accepted"] is not False or failure["shared_sealed_conditions_changed_or_executed"] is not False:
        raise RuntimeError("v1 failure boundary is not eligible for metric-only v2")
    protocol["schema"] = "step_30_5_training_protocol_v2"
    protocol["status"] = "frozen_metric_correction_before_any_model_freeze"
    protocol["v1_protocol_failure"] = {
        "path": FAILURE.relative_to(ROOT).as_posix(),
        "sha256": sha256(FAILURE),
        "reason": failure["reason"],
    }
    protocol["v2_change_scope"] = {
        "sample_efficiency_denominator_semantics_only": True,
        "hyperparameters_changed": False,
        "training_conditions_changed": False,
        "development_conditions_changed": False,
        "reward_or_safety_changed": False,
        "shared_sealed_changed_or_executed": False,
    }
    protocol["development_gates"]["learning_qualified_minimum_authority_fraction"] = 0.80
    protocol["development_gates"]["steps_to_80_definition"] = (
        "first_frozen_checkpoint_with_success_at_least_26_of_32_and_"
        "learned_authority_fraction_at_least_0p80_in_the_same_evaluation"
    )
    protocol["model_selection"]["rule"] = (
        "maximize_success_then_learning_authority_then_minimize_median_"
        "decisions_then_peak_axial_force_then_environment_steps; sample_"
        "efficiency_qualification_requires_success_and_authority_together"
    )
    protocol["frozen_source_hashes"].update(
        {
            "tools/train_step_30_5_scratch_sac_v2.py": sha256(ROOT / "tools/train_step_30_5_scratch_sac_v2.py"),
            "tools/evaluate_step_30_5_scratch_sac_v2.py": sha256(ROOT / "tools/evaluate_step_30_5_scratch_sac_v2.py"),
            "tools/build_step_30_5_training_protocol_v2.py": sha256(ROOT / "tools/build_step_30_5_training_protocol_v2.py"),
            "tools/audit_step_30_5_training_protocol_v2.py": sha256(ROOT / "tools/audit_step_30_5_training_protocol_v2.py"),
        }
    )
    protocol["next_stop"] = "v2_training_then_independent_evaluation_and_user_review_before_step_30_6"
    OUTPUT.write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_5_PROTOCOL_V2_BUILD: PASS "
        "(metric-only correction, all conditions/hyperparameters unchanged, sealed closed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
