#!/usr/bin/env python3
"""Independently reproduce Step-30.5 selected development evaluations."""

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

from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_evaluation import evaluate_actor  # noqa: E402


PROTOCOL = ROOT / "results/step_30_5_training_protocol.json"
TRAINING = ROOT / "results/step_30_5_training.json"
OUTPUT = ROOT / "results/step_30_5_evaluation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left: Any, right: Any, tolerance: float = 1e-9) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(left, right, rtol=0.0, atol=tolerance, equal_nan=True))
    return left == right


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 evaluation")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    calibration = json.loads(
        (ROOT / protocol["calibration"]["path"]).read_text(encoding="utf-8")
    )
    torch.set_num_threads(1)
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("training_protocol_hash", training["protocol_sha256"] == sha256(PROTOCOL))
    check("training_accepted", training["accepted"] is True)
    check("scratch_did_not_load_lfd", training["lfd_weights_loaded"] is False)
    check("sealed_not_executed", training["sealed_conditions_executed"] is False)
    check("five_members", len(training["members"]) == 5)
    check("five_unique_seeds", len({row["seed"] for row in training["members"]}) == 5)
    check("seed_sequence", [row["seed"] for row in training["members"]] == protocol["training_seeds"])
    check("sealed_file_hash_without_parsing", sha256(ROOT / protocol["shared_sealed"]["path"]) == protocol["shared_sealed"]["sha256"])
    for relative, expected in protocol["frozen_source_hashes"].items():
        check(f"frozen_source_{relative}", sha256(ROOT / relative) == expected)

    reproduced: list[dict[str, Any]] = []
    for member in training["members"]:
        model_path = ROOT / member["model_path"]
        check(f"model_hash_seed_{member['seed']}", sha256(model_path) == member["model_sha256"])
        actor, payload = load_sac_actor(model_path, "cpu")
        check(f"model_scratch_arm_seed_{member['seed']}", payload["training_arm"] == "scratch_safe_residual_sac")
        check(f"model_step_seed_{member['seed']}", payload["environment_steps"] == member["selected_environment_steps"])
        check(f"model_hidden1_shape_seed_{member['seed']}", tuple(actor.hidden_1.weight.shape) == (256, 22))
        check(f"model_hidden2_shape_seed_{member['seed']}", tuple(actor.hidden_2.weight.shape) == (256, 256))
        check(f"model_heads_seed_{member['seed']}", tuple(actor.mean_head.weight.shape) == (6, 256) and tuple(actor.log_std_head.weight.shape) == (6, 256))
        evaluation = evaluate_actor(
            actor,
            protocol["development_conditions"],
            protocol["development_faults"],
            calibration,
            float(protocol["safety_supervision"]["observation_z_threshold"]),
        )
        expected_summary = member["selected_development"]["summary"]
        for key, expected in expected_summary.items():
            check(
                f"summary_{key}_seed_{member['seed']}",
                close(evaluation["summary"][key], expected),
                {"reproduced": evaluation["summary"][key], "recorded": expected},
            )
        for index, (actual, expected) in enumerate(
            zip(evaluation["episodes"], member["selected_development"]["episodes"])
        ):
            for key in (
                "condition_id", "seed", "success", "termination_reason",
                "decision_count", "learned_decision_count", "unsafe_event",
                "shield_intervention_count", "peak_axial_force_n",
                "peak_lateral_force_n", "return",
            ):
                check(
                    f"episode_{index}_{key}_seed_{member['seed']}",
                    close(actual[key], expected[key], tolerance=1e-7),
                )
        check(
            f"faults_exact_seed_{member['seed']}",
            evaluation["faults"] == member["selected_development"]["faults"],
        )
        reproduced.append(
            {
                "seed": member["seed"],
                "selected_environment_steps": member["selected_environment_steps"],
                "steps_to_80_percent_development_success": member["steps_to_80_percent_development_success"],
                "summary": evaluation["summary"],
            }
        )

    gate = protocol["development_gates"]
    check("all_reached_80_percent", all(row["steps_to_80_percent_development_success"] is not None for row in reproduced))
    check("all_selected_success_gate", all(row["summary"]["success_count"] >= int(gate["minimum_selected_success_count_per_seed"]) for row in reproduced))
    check("all_faults_8_of_8", all(row["summary"]["fault_safe_handling_count"] == 8 for row in reproduced))
    check("zero_unsafe", all(row["summary"]["unsafe_event_count"] == 0 for row in reproduced))
    check("all_learning_authority", all(row["summary"]["learned_authority_fraction"] >= float(gate["minimum_learned_authority_fraction"]) for row in reproduced))
    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_5_scratch_sac_evaluation_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "sealed_conditions_executed": False,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "reproduced_members": reproduced,
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"STEP_30_5_SCRATCH_SAC_EVALUATION: {'PASS' if accepted else 'FAIL'} "
        f"({payload['passed_check_count']}/{payload['check_count']} checks, sealed closed)"
    )
    if not accepted:
        for row in checks:
            if not row["passed"]:
                print(f"  FAIL: {row['name']} detail={row['detail']}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
