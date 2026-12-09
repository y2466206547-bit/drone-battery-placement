#!/usr/bin/env python3
"""Independently reproduce Step-30.6 selected LfD-initialized SAC models."""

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


PROTOCOL = ROOT / "results/step_30_6_training_protocol.json"
TRAINING = ROOT / "results/step_30_6_training.json"
OUTPUT = ROOT / "results/step_30_6_evaluation.json"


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
        seed = int(member["seed"])
        model = ROOT / member["model_path"]
        actor, checkpoint = load_sac_actor(model)
        evaluation = evaluate_actor(actor, protocol["development_conditions"], protocol["development_faults"], calibration, float(protocol["safety_supervision"]["observation_z_threshold"]))
        observed = evaluation["summary"]
        expected = member["selected_development"]["summary"]
        init = checkpoint.get("lfd_initialization", {})
        checks.extend([
            {"name": f"seed_{seed}_hash", "passed": sha256(model) == member["model_sha256"]},
            {"name": f"seed_{seed}_success", "passed": observed["success_count"] == expected["success_count"]},
            {"name": f"seed_{seed}_authority", "passed": abs(observed["learned_authority_fraction"] - expected["learned_authority_fraction"]) < 1e-12},
            {"name": f"seed_{seed}_faults", "passed": observed["fault_safe_handling_count"] == 8},
            {"name": f"seed_{seed}_unsafe", "passed": observed["unsafe_event_count"] == 0},
            {"name": f"seed_{seed}_force", "passed": observed["maximum_axial_force_n"] < 30.0},
            {"name": f"seed_{seed}_lfd_provenance", "passed": init.get("mean_pathway_only") is True and init.get("log_std_critic_temperature_pretrained") is False},
        ])
        reproduced.append({"seed": seed, "summary": observed})
    checks.extend([
        {"name": "training_accepted", "passed": training["accepted"] is True},
        {"name": "five_models", "passed": len(reproduced) == 5},
        {"name": "ratio_gate", "passed": training["aggregate"]["sample_efficiency_ratio_vs_scratch_v4"] <= 0.75},
        {"name": "sealed_closed", "passed": training["sealed_conditions_executed"] is False},
    ])
    passed = all(row["passed"] for row in checks)
    payload = {"schema": "step_30_6_lfd_initialized_sac_evaluation_v1", "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks), "sealed_conditions_executed": False, "checks": checks, "reproduced": reproduced}
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_EVALUATION: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']}, sealed closed)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
