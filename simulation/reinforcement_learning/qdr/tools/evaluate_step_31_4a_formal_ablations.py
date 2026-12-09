#!/usr/bin/env python3
"""Independently reproduce ten selected Step31.4-A ablation checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_4a_ablation_protocol.json"
TRAINING = RESULTS / "step_31_4a_ablation_training.json"
OUTPUT = RESULTS / "step_31_4a_ablation_evaluation.json"
sys.path.insert(0, str(ROOT))

from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402
from steps.step_30_5_sac_evaluation import evaluate_actor  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Step31.4-A evaluation already exists")
    protocol = json.loads(PROTOCOL.read_text())
    training = json.loads(TRAINING.read_text())
    calibration = json.loads((ROOT / protocol["calibration"]["path"]).read_text())
    checks: list[dict[str, object]] = []
    reproduced: list[dict[str, object]] = []
    torch.set_num_threads(1)

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("schema", training["schema"] == "step_31_4a_ablation_training_v1")
    check("protocol_hash", training["protocol_sha256"] == sha256(PROTOCOL))
    check("ten_runs", training["run_count"] == 10 and len(training["runs"]) == 10)
    check("two_ablations", training["ablation_count"] == 2)
    check("five_seeds_each", training["training_seed_count_per_ablation"] == 5)
    check("sealed_closed", training["data_boundary"]["old_or_future_sealed_used"] is False and training["step31_5_sealed_opened"] is False)
    check("no_full_isaac", training["full_isaac_gui_video_executed"] is False)
    expected = {row["candidate_id"]: row for row in protocol["candidates"]}
    for row in training["runs"]:
        arm = row["candidate_id"]
        seed = int(row["seed"])
        prefix = f"{arm}_seed_{seed}"
        model_path = ROOT / row["model_path"]
        check(f"{prefix}_model_hash", sha256(model_path) == row["model_sha256"])
        actor, checkpoint = load_sac_actor(model_path)
        result = evaluate_actor(actor, protocol["development_conditions"], protocol["development_faults"], calibration, float(protocol["safety_supervision"]["observation_z_threshold"]))
        observed = result["summary"]
        stored = row["selected_development"]["summary"]
        config = checkpoint["qdr_sac"]["configuration"]
        check(f"{prefix}_schema", checkpoint["schema"] == "step_31_2_qdr_sac_checkpoint_v1")
        check(f"{prefix}_positive_steps", int(checkpoint["environment_steps"]) == int(row["selected_environment_steps"]) > 0)
        check(f"{prefix}_success", observed["success_count"] == stored["success_count"])
        check(f"{prefix}_authority", abs(observed["learned_authority_fraction"] - stored["learned_authority_fraction"]) < 1e-12)
        check(f"{prefix}_decisions", observed["median_success_decisions"] == stored["median_success_decisions"])
        check(f"{prefix}_faults", observed["fault_safe_handling_count"] == stored["fault_safe_handling_count"] == 8)
        check(f"{prefix}_unsafe", observed["unsafe_event_count"] == stored["unsafe_event_count"] == 0)
        check(f"{prefix}_force", observed["maximum_axial_force_n"] == stored["maximum_axial_force_n"] and observed["maximum_axial_force_n"] < 30.0)
        check(f"{prefix}_fraction", config["demonstration_fraction"] == 0.5)
        check(f"{prefix}_switches", config["use_q_filter"] is expected[arm]["use_q_filter"] and config["use_demo_critic_replay"] is expected[arm]["use_demo_critic_replay"])
        check(f"{prefix}_teacher", checkpoint["qdr_sac"]["teacher_frozen"] is True and "teacher_actor_state_dict" in checkpoint)
        check(f"{prefix}_shield", checkpoint["qdr_sac"]["traditional_shield_final_authority"] is True)
        check(f"{prefix}_production", checkpoint["qdr_sac"]["unit_test_mode"] is False)
        check(f"{prefix}_train_hash", checkpoint["qdr_sac"]["demonstration_sha256"] == protocol["critic_warmstart"]["train_sha256"])
        expected_warmstart = row["warmstart"]["selected_update"] if expected[arm]["use_demo_critic_replay"] else 0
        check(f"{prefix}_warmstart_semantics", checkpoint["qdr_sac"]["critic_warmstart_update_count"] == expected_warmstart and row["warmstart"]["required_by_arm"] is expected[arm]["use_demo_critic_replay"])
        check(f"{prefix}_unchanged", row["warmstart"]["actor_unchanged"] is True and row["warmstart"]["teacher_unchanged"] is True)
        check(f"{prefix}_full_budget", row["training_execution"]["environment_steps"] == 80_000)
        reproduced.append({"candidate_id": arm, "seed": seed, "model_path": row["model_path"], "summary": observed, "selected_environment_steps": row["selected_environment_steps"], "selected_eligible": row["selected_eligible"], "paired_efficiency_from_training": row["selected_paired_efficiency"]})
    check("all_ten_reproduced", len(reproduced) == 10)
    check("training_unsafe_zero", training["aggregate_execution"]["unsafe_event_count"] == 0)

    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_31_4a_ablation_evaluation_v1", "date": "2026-08-27",
        "passed": passed, "passed_count": sum(row["passed"] for row in checks), "check_count": len(checks),
        "checks": checks, "reproduced": reproduced, "old_or_future_sealed_used": False,
        "full_isaac_gui_video_executed": False, "next": "matched_mechanism_analysis_before_one_shot_sealed",
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_31_4A_ABLATION_EVALUATION: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']}, sealed closed)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
