#!/usr/bin/env python3
"""Independently reproduce all five selected Step31.4 formal checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_4_formal_protocol.json"
TRAINING = RESULTS / "step_31_4_formal_training.json"
OUTPUT = RESULTS / "step_31_4_formal_evaluation.json"
sys.path.insert(0, str(ROOT))

from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_evaluation import evaluate_actor  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4 formal evaluation already exists")
    protocol = json.loads(PROTOCOL.read_text())
    training = json.loads(TRAINING.read_text())
    calibration = json.loads((ROOT / protocol["calibration"]["path"]).read_text())
    checks: list[dict[str, object]] = []
    reproduced: list[dict[str, object]] = []
    torch.set_num_threads(1)

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", training["schema"] == "step_31_4_formal_training_v1")
    check("protocol_hash", training["protocol_sha256"] == sha256(PROTOCOL))
    check("five_runs", training["run_count"] == 5 and len(training["runs"]) == 5)
    check("one_frozen_candidate", training["candidate_count"] == 1)
    check("five_seeds", training["training_seed_count_per_candidate"] == 5)
    check("formal_executed", training["step31_4_formal_training_executed"] is True)
    check("sealed_closed", training["data_boundary"]["old_or_future_sealed_used"] is False and training["step31_5_sealed_opened"] is False)
    check("no_full_isaac", training["full_isaac_gui_video_executed"] is False)
    for row in training["runs"]:
        seed = int(row["seed"])
        prefix = f"seed_{seed}"
        model_path = ROOT / row["model_path"]
        check(f"{prefix}_candidate", row["candidate_id"] == "demo_fraction_050" and row["demonstration_fraction"] == 0.5)
        check(f"{prefix}_model_hash", sha256(model_path) == row["model_sha256"])
        actor, checkpoint = load_sac_actor(model_path)
        evaluation = evaluate_actor(
            actor,
            protocol["development_conditions"],
            protocol["development_faults"],
            calibration,
            float(protocol["safety_supervision"]["observation_z_threshold"]),
        )
        observed = evaluation["summary"]
        expected = row["selected_development"]["summary"]
        check(f"{prefix}_checkpoint_schema", checkpoint["schema"] == "step_31_2_qdr_sac_checkpoint_v1")
        check(f"{prefix}_positive_steps", int(checkpoint["environment_steps"]) == int(row["selected_environment_steps"]) > 0)
        check(f"{prefix}_success", observed["success_count"] == expected["success_count"])
        check(f"{prefix}_authority", abs(observed["learned_authority_fraction"] - expected["learned_authority_fraction"]) < 1e-12)
        check(f"{prefix}_median_decisions", observed["median_success_decisions"] == expected["median_success_decisions"])
        check(f"{prefix}_faults", observed["fault_safe_handling_count"] == expected["fault_safe_handling_count"] == 8)
        check(f"{prefix}_unsafe", observed["unsafe_event_count"] == expected["unsafe_event_count"] == 0)
        check(f"{prefix}_force", observed["maximum_axial_force_n"] == expected["maximum_axial_force_n"] and observed["maximum_axial_force_n"] < 30.0)
        qdr = checkpoint["qdr_sac"]
        check(f"{prefix}_qdr", qdr["configuration"]["demonstration_fraction"] == 0.5 and qdr["configuration"]["use_q_filter"] is True and qdr["configuration"]["use_demo_critic_replay"] is True)
        check(f"{prefix}_teacher_frozen", qdr["teacher_frozen"] is True and "teacher_actor_state_dict" in checkpoint)
        check(f"{prefix}_shield", qdr["traditional_shield_final_authority"] is True)
        check(f"{prefix}_production", qdr["unit_test_mode"] is False)
        check(f"{prefix}_train_hash", qdr["demonstration_sha256"] == protocol["critic_warmstart"]["train_sha256"])
        check(f"{prefix}_warmstart", qdr["critic_warmstart_update_count"] == row["warmstart"]["selected_update"] > 0)
        check(f"{prefix}_warmstart_unchanged", row["warmstart"]["actor_unchanged"] is True and row["warmstart"]["teacher_unchanged"] is True)
        check(f"{prefix}_full_budget", row["training_execution"]["environment_steps"] == 80_000)
        reproduced.append(
            {
                "seed": seed,
                "initializer_member_index": row["initializer_member_index"],
                "model_path": row["model_path"],
                "summary": observed,
                "selected_environment_steps": row["selected_environment_steps"],
                "paired_efficiency_from_training": row["selected_paired_efficiency"],
                "selected_eligible": row["selected_eligible"],
            }
        )
    check("all_five_reproduced", len(reproduced) == 5)
    check("training_unsafe_zero", training["aggregate_execution"]["unsafe_event_count"] == 0)

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4_formal_evaluation_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks), "checks": checks, "reproduced": reproduced,
        "old_or_future_sealed_used": False, "full_isaac_gui_video_executed": False,
        "next": "formal_training_stability_analysis_before_step31_5_sealed_gate",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4_FORMAL_EVALUATION: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']}, sealed closed)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
