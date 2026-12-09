#!/usr/bin/env python3
"""Independently reproduce final LfD-rehearsal SAC models."""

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

PROTOCOL = ROOT / "results/step_30_6_rehearsal_training_protocol.json"
TRAINING = ROOT / "results/step_30_6_rehearsal_training.json"
OUTPUT = ROOT / "results/step_30_6_rehearsal_evaluation.json"


def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    p = json.loads(PROTOCOL.read_text(encoding="utf-8")); t = json.loads(TRAINING.read_text(encoding="utf-8"))
    calibration = json.loads((ROOT / p["calibration"]["path"]).read_text(encoding="utf-8"))
    checks = []; reproduced = []; torch.set_num_threads(1)
    for member in t["members"]:
        seed = int(member["seed"]); path = ROOT / member["model_path"]
        actor, checkpoint = load_sac_actor(path)
        observed = evaluate_actor(actor, p["development_conditions"], p["development_faults"], calibration, float(p["safety_supervision"]["observation_z_threshold"]))["summary"]
        expected = member["selected_development"]["summary"]
        checks.extend([
            {"name": f"seed_{seed}_hash", "passed": sha256(path) == member["model_sha256"]},
            {"name": f"seed_{seed}_success", "passed": observed["success_count"] == expected["success_count"]},
            {"name": f"seed_{seed}_authority", "passed": abs(observed["learned_authority_fraction"] - expected["learned_authority_fraction"]) < 1e-12},
            {"name": f"seed_{seed}_faults", "passed": observed["fault_safe_handling_count"] == 8},
            {"name": f"seed_{seed}_unsafe", "passed": observed["unsafe_event_count"] == 0},
            {"name": f"seed_{seed}_rehearsal", "passed": checkpoint.get("demo_rehearsal", {}).get("every_sac_updates") == 1},
        ]); reproduced.append({"seed": seed, "summary": observed})
    checks.extend([{"name": "accepted", "passed": t["accepted"] is True}, {"name": "five", "passed": len(reproduced) == 5}, {"name": "sealed", "passed": t["sealed_conditions_executed"] is False}])
    passed = all(row["passed"] for row in checks)
    out = {"schema": "step_30_6_lfd_rehearsal_sac_evaluation_v1", "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks), "sealed_conditions_executed": False, "checks": checks, "reproduced": reproduced}
    OUTPUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_REHEARSAL_EVALUATION: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']}, sealed closed)")
    return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
