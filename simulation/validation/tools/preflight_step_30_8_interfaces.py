#!/usr/bin/env python3
"""Non-formal one-condition compatibility check for the Step 30.8 four arms."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_4_lfd_closed_loop import SafetySupervisedLfdPolicy  # noqa: E402
from steps.step_30_5_conditions import sample_supported_condition  # noqa: E402
from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_closed_loop import SafetySupervisedSacPolicy  # noqa: E402
from steps.step_30_8_unified_comparison import (  # noqa: E402
    SensorSupervisedAnalyticPolicy,
    UnifiedLfdPolicy,
    UnifiedSacPolicy,
    run_supported_episode,
)


OUTPUT = ROOT / "results/step_30_8_interface_preflight.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.8 interface preflight")
    calibration_path = ROOT / "results/step_30_2_tier_a_calibration.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    lfd_training = json.loads((ROOT / "results/step_30_3_training.json").read_text(encoding="utf-8"))
    scratch_training = json.loads((ROOT / "results/step_30_5_training_v4.json").read_text(encoding="utf-8"))
    method_training = json.loads((ROOT / "results/step_30_6_rehearsal_training.json").read_text(encoding="utf-8"))
    condition = sample_supported_condition(307950, "step30_8_preflight", 1)
    condition["cohort"] = "preflight_not_formal"
    lfd = SafetySupervisedLfdPolicy(
        [ROOT / row["path"] for row in lfd_training["models"]],
        uncertainty_threshold=0.35,
        observation_z_threshold=12.0,
        device="cpu",
    )
    scratch_member = scratch_training["members"][0]
    method_member = method_training["members"][0]
    scratch_actor, _ = load_sac_actor(ROOT / scratch_member["model_path"], "cpu")
    method_actor, _ = load_sac_actor(ROOT / method_member["model_path"], "cpu")
    policies = [
        ("frozen_analytic_expert", None, SensorSupervisedAnalyticPolicy()),
        ("generalized_lfd_ensemble", None, UnifiedLfdPolicy(lfd)),
        (
            "scratch_safe_residual_sac",
            int(scratch_member["seed"]),
            UnifiedSacPolicy(SafetySupervisedSacPolicy(scratch_actor, 12.0, "cpu")),
        ),
        (
            "lfd_rehearsal_safe_residual_sac",
            int(method_member["seed"]),
            UnifiedSacPolicy(SafetySupervisedSacPolicy(method_actor, 12.0, "cpu")),
        ),
    ]
    rows = [
        run_supported_episode(arm, seed, policy, condition, calibration)
        for arm, seed, policy in policies
    ]
    payload = {
        "schema": "step_30_8_interface_preflight_v1",
        "date": "2026-08-24",
        "status": "accepted" if all(row["success"] and not row["unsafe_event"] for row in rows) else "negative",
        "accepted": all(row["success"] and not row["unsafe_event"] for row in rows),
        "formal_denominator": 0,
        "condition": condition,
        "runs": rows,
        "calibration_sha256": sha256(calibration_path),
        "shared_sealed_accessed": False,
        "model_or_threshold_tuning_performed": False,
        "claim_boundary": "interface compatibility only; excluded from Step30.8 formal matrix and statistics",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_8_INTERFACE_PREFLIGHT: "
        f"{'PASS' if payload['accepted'] else 'NEGATIVE'} "
        f"({sum(row['success'] for row in rows)}/4 success, unsafe={sum(row['unsafe_event'] for row in rows)})"
    )
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
