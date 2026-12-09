#!/usr/bin/env python3
"""Pretraining audit for the frozen Step-30.5 scratch SAC protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_5_training_protocol.json"
OUTPUT = ROOT / "results/step_30_5_training_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 protocol audit")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    sealed_path = ROOT / protocol["shared_sealed"]["path"]
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("schema", protocol["schema"] == "step_30_5_training_protocol_v1")
    check("frozen_status", protocol["status"] == "frozen_before_formal_scratch_sac_training")
    check("step_30_4_confirmed", protocol["step_30_4_user_confirmation_received"] is True)
    check("scratch_arm", protocol["arm"] == "scratch_safe_residual_sac")
    check("sac_algorithm", protocol["algorithm"]["name"] == "Soft Actor-Critic")
    check("random_actor", protocol["algorithm"]["actor_initialization"] == "random")
    check("random_critics", protocol["algorithm"]["critic_initialization"] == "random")
    check("no_lfd_weights", protocol["algorithm"]["lfd_weights_loaded"] is False)
    check("five_seeds", len(protocol["training_seeds"]) == 5)
    check("unique_seeds", len(set(protocol["training_seeds"])) == 5)
    check("seed_namespace", min(protocol["training_seeds"]) >= 300000)
    training = protocol["training"]
    check("budget_per_seed", training["environment_steps_per_seed"] == 80000)
    check("budget_total", training["environment_steps_total"] == 400000)
    check("replay_capacity", training["replay_capacity"] == 1000000)
    check("batch_size", training["batch_size"] == 256)
    check("discount", training["discount"] == 0.99)
    check("tau", training["target_smoothing_tau"] == 0.005)
    check("automatic_entropy", protocol["algorithm"]["entropy"] == "automatic_temperature_tuning")
    check("evaluation_schedule", training["evaluation_steps"] == list(range(10000, 80001, 10000)))
    check("initial_evaluation", training["initial_step_zero_evaluation"] is True)
    check("stream_per_seed", set(protocol["training_condition_streams"]) == {str(seed) for seed in protocol["training_seeds"]})
    check("streams_reserved_for_30_6", all(row["same_ordered_stream_reserved_for_step_30_6"] for row in protocol["training_condition_streams"].values()))
    stream_ranges = [
        set(range(row["seed_start"], row["seed_start"] + row["condition_count"]))
        for row in protocol["training_condition_streams"].values()
    ]
    check("training_streams_disjoint", all(stream_ranges[i].isdisjoint(stream_ranges[j]) for i in range(5) for j in range(i + 1, 5)))
    development = protocol["development_conditions"]
    faults = protocol["development_faults"]
    check("development_32", len(development) == 32)
    check("development_unique", len({row["seed"] for row in development}) == 32)
    check("faults_8", len(faults) == 8)
    check("four_fault_types_twice", sorted(row["fault_type"] for row in faults).count("stale_visual_observation") == 2 and len({row["fault_type"] for row in faults}) == 4)
    check("development_disjoint_training", all(row["seed"] not in set().union(*stream_ranges) for row in development))
    check("faults_disjoint_supported", {row["seed"] for row in faults}.isdisjoint({row["seed"] for row in development}))
    check("sealed_hash", sha256(sealed_path) == protocol["shared_sealed"]["sha256"])
    check("sealed_40", sealed["condition_count"] == 40 and len(sealed["conditions"]) == 40)
    check("sealed_status_unexecuted", sealed["status"] == "frozen_unexecuted_until_both_rl_arms_are_frozen")
    check("sealed_not_used", sealed["used_for_training_selection_reward_or_thresholds"] is False)
    sealed_seeds = {row["seed"] for row in sealed["conditions"]}
    check("sealed_unique", len(sealed_seeds) == 40)
    check("sealed_disjoint_development", sealed_seeds.isdisjoint({row["seed"] for row in development}))
    check("sealed_disjoint_faults", sealed_seeds.isdisjoint({row["seed"] for row in faults}))
    check("sealed_disjoint_training", all(seed not in set().union(*stream_ranges) for seed in sealed_seeds))
    check("sealed_not_executed_30_5", protocol["shared_sealed"]["executed_in_step_30_5"] is False)
    check("paired_opening", protocol["shared_sealed"]["paired_one_shot_required"] is True)
    check("development_selection_only", protocol["model_selection"]["uses_development_only"] is True and protocol["model_selection"]["sealed_used"] is False)
    check("all_five_reach_80_gate", protocol["development_gates"]["all_five_seeds_must_reach_80_percent"] is True)
    check("success_80_count", protocol["development_gates"]["success_count_for_80_percent"] == 26)
    check("zero_unsafe_gate", protocol["development_gates"]["unsafe_event_count"] == 0)
    check("fault_gate", protocol["development_gates"]["fault_safe_handling_per_seed"] == "8_of_8")
    check("authority_gate", protocol["development_gates"]["minimum_learned_authority_fraction"] == 0.80)
    check("shield_final", protocol["safety_supervision"]["traditional_environment_shield_final_authority"] is True)
    check("force_limit", protocol["safety_supervision"]["maximum_axial_force_n"] == 30.0)
    check("historical_data_forbidden", protocol["forbidden_historical_data_used"] is False)
    unit_path = ROOT / protocol["backend_unit_test"]["path"]
    unit = json.loads(unit_path.read_text(encoding="utf-8"))
    check("unit_hash", sha256(unit_path) == protocol["backend_unit_test"]["sha256"])
    check("unit_13_pass", unit["accepted"] is True and unit["passed_check_count"] == 13 and unit["check_count"] == 13)
    for relative, expected in protocol["frozen_source_hashes"].items():
        check(f"source_{relative}", sha256(ROOT / relative) == expected)
    check("training_output_absent", not (ROOT / "results/step_30_5_training.json").exists())
    check("model_directory_absent", not (ROOT / "results/step_30_5_scratch_sac").exists())
    check("evaluation_output_absent", not (ROOT / "results/step_30_5_evaluation.json").exists())
    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_5_training_protocol_audit_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "formal_training_started": False,
        "shared_sealed_executed": False,
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_PROTOCOL_AUDIT: {'PASS' if accepted else 'FAIL'} ({payload['passed_check_count']}/{payload['check_count']} checks, sealed unexecuted)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
