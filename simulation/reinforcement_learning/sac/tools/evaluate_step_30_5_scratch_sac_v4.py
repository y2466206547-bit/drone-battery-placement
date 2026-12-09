#!/usr/bin/env python3
"""Independently reproduce the tuned Step-30.5 selected checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_evaluation import evaluate_actor  # noqa: E402


PROTOCOL = ROOT / "results/step_30_5_training_protocol_v4.json"
TRAINING = ROOT / "results/step_30_5_training_v4.json"
OUTPUT = ROOT / "results/step_30_5_evaluation_v4.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    calibration = json.loads((ROOT / protocol["calibration"]["path"]).read_text(encoding="utf-8"))
    checks = []
    reproduced = []
    torch.set_num_threads(1)
    for member in training["members"]:
        model_path = ROOT / member["model_path"]
        actor, checkpoint = load_sac_actor(model_path)
        evaluation = evaluate_actor(
            actor, protocol["development_conditions"], protocol["development_faults"],
            calibration, float(protocol["safety_supervision"]["observation_z_threshold"]),
        )
        expected = member["selected_development"]["summary"]
        observed = evaluation["summary"]
        seed = int(member["seed"])
        checks.extend(
            [
                {"name": f"seed_{seed}_model_hash", "passed": sha256(model_path) == member["model_sha256"]},
                {"name": f"seed_{seed}_success", "passed": observed["success_count"] == expected["success_count"]},
                {"name": f"seed_{seed}_authority", "passed": abs(observed["learned_authority_fraction"] - expected["learned_authority_fraction"]) < 1e-12},
                {"name": f"seed_{seed}_faults", "passed": observed["fault_safe_handling_count"] == 8},
                {"name": f"seed_{seed}_unsafe", "passed": observed["unsafe_event_count"] == 0},
                {"name": f"seed_{seed}_force", "passed": observed["maximum_axial_force_n"] < 30.0},
                {"name": f"seed_{seed}_checkpoint_seed", "passed": int(checkpoint["seed"]) == seed},
            ]
        )
        reproduced.append({"seed": seed, "summary": observed})
    checks.extend(
        [
            {"name": "training_accepted", "passed": training["accepted"] is True},
            {"name": "five_models", "passed": len(reproduced) == 5},
            {"name": "sealed_closed", "passed": training["sealed_conditions_executed"] is False},
            {"name": "all_learning_authority", "passed": all(row["summary"]["learned_authority_fraction"] >= 0.8 for row in reproduced)},
        ]
    )
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_5_scratch_sac_evaluation_v4",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "sealed_conditions_executed": False,
        "checks": checks,
        "reproduced": reproduced,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_V4_EVALUATION: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']}, sealed closed)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
