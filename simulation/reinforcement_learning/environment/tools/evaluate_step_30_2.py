#!/usr/bin/env python3
"""Independently evaluate the frozen Step-30.2 environment and expert data."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import (  # noqa: E402
    ACTION_FIELDS,
    ACTION_HIGH,
    ACTION_LOW,
    OBSERVATION_FIELDS,
    LocalBatteryInsertionEnv,
    analytic_expert_action,
)


PROTOCOL = ROOT / "results/step_30_2_protocol.json"
CALIBRATION_RUNS = ROOT / "results/step_30_2_isaac_calibration.json"
CALIBRATION = ROOT / "results/step_30_2_tier_a_calibration.json"
DATASET = ROOT / "results/step_30_2_expert_demonstrations.json"
OUTPUT = ROOT / "results/step_30_2_evaluation.json"
CONTROLLER = ROOT / "pick_place_ik.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    calibration_runs = json.loads(CALIBRATION_RUNS.read_text(encoding="utf-8"))
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))

    check("protocol_schema", protocol["schema"] == "step_30_2_protocol_v1")
    check("controller_hash_frozen", protocol["controller_sha256"] == sha256(CONTROLLER))
    check("fresh_seed_namespace", all(
        int(row["seed"]) >= 300000
        for row in [
            *protocol["isaac_calibration_conditions"],
            *protocol["demonstration_conditions"],
            *protocol["fault_conditions"],
        ]
    ))
    check("supported_condition_count_200", len(protocol["demonstration_conditions"]) == 200)
    expected_sizes = {"train": 128, "validation": 32, "sealed_lfd_test": 40}
    for split, expected in expected_sizes.items():
        rows = [row for row in protocol["demonstration_conditions"] if row["split"] == split]
        check(f"protocol_{split}_count", len(rows) == expected, len(rows))
    condition_ids = [row["condition_id"] for row in protocol["demonstration_conditions"]]
    seeds = [int(row["seed"]) for row in protocol["demonstration_conditions"]]
    check("condition_ids_unique", len(condition_ids) == len(set(condition_ids)))
    check("condition_seeds_unique", len(seeds) == len(set(seeds)))
    check("fault_condition_count_16", len(protocol["fault_conditions"]) == 16)
    check("historical_formal_training_false", not protocol["historical_formal_data_used_for_training"])

    runs = calibration_runs["runs"]
    check("isaac_status_3_of_3", calibration_runs["status"] == "accepted_3_of_3")
    check("isaac_run_count_3", len(runs) == 3)
    check("isaac_all_accepted", all(row["accepted"] for row in runs))
    check("isaac_zero_historical_training", calibration_runs["zero_historical_training_data"])
    for run in runs:
        axial_path = ROOT / run["axial_trace"]
        log_path = ROOT / run["console_log"]
        check(f"{run['condition_id']}_axial_hash", sha256(axial_path) == run["axial_trace_sha256"])
        check(f"{run['condition_id']}_log_hash", sha256(log_path) == run["console_sha256"])
        check(f"{run['condition_id']}_result_success", "RESULT: SUCCESS" in log_path.read_text(encoding="utf-8", errors="replace"))
        with axial_path.open(newline="", encoding="utf-8") as stream:
            trace = list(csv.DictReader(stream))
        forces = [float(row["raw_axial_force_n"]) for row in trace]
        lateral = [float(row["lateral_force_n"]) for row in trace]
        check(f"{run['condition_id']}_trace_nonempty", len(trace) >= 1000, len(trace))
        check(f"{run['condition_id']}_axial_under_30n", max(forces) < 30.0, max(forces))
        check(f"{run['condition_id']}_no_sustained_lateral_over_5n", sum(value > 5.0 for value in lateral) == 0)

    check("calibration_trace_count_3", calibration["isaac_trace_count"] == 3)
    check("calibration_file_hash", calibration_runs["calibration_sha256"] == sha256(CALIBRATION))
    check("calibration_free_step_positive", 0.0 < calibration["free_advance_per_decision_m"] <= 0.0015)
    check("calibration_near_step_bounded", 0.0 < calibration["near_seat_advance_per_decision_m"] <= 0.0005)
    check("calibration_claim_boundary", calibration["claim_boundary"] == "calibrates_low_order_tier_a_only_not_high_fidelity_validation")

    check("observation_field_count_22", len(OBSERVATION_FIELDS) == 22)
    check("action_field_count_6", len(ACTION_FIELDS) == 6)
    check("truth_not_in_observation_names", not any(
        "true_" in name or "ground_truth" in name for name in OBSERVATION_FIELDS
    ))
    check("dataset_protocol_hash", dataset["protocol_sha256"] == sha256(PROTOCOL))
    check("dataset_calibration_hash", dataset["calibration_file_sha256"] == sha256(CALIBRATION))
    check("dataset_supported_200", dataset["total_supported_condition_count"] == 200)
    check("dataset_accepted_200", dataset["total_accepted_supported_condition_count"] == 200)
    check("dataset_minimum_10000_unique", dataset["total_unique_decision_count"] >= 10000, dataset["total_unique_decision_count"])
    check("dataset_all_decisions_unique", dataset["total_unique_decision_count"] == dataset["total_decision_count"])
    check("condition_level_split_disjoint", dataset["condition_level_split_disjoint"])
    check("sealed_not_opened_for_model_selection", not dataset["sealed_lfd_test_opened_for_model_selection"])
    check("training_not_started", not dataset["training_started"])
    check("dataset_no_historical_formal_data", not dataset["historical_formal_data_used"])

    split_seed_sets: dict[str, set[int]] = {}
    total_rows = 0
    for split, expected in expected_sizes.items():
        summary = dataset["splits"][split]
        path = ROOT / summary["path"]
        check(f"{split}_file_hash", sha256(path) == summary["sha256"])
        with np.load(path, allow_pickle=False) as arrays:
            observations = arrays["observations"]
            actions = arrays["actions"]
            next_observations = arrays["next_observations"]
            rewards = arrays["rewards"]
            terminal = arrays["terminated"]
            timeouts = arrays["truncated"]
            episode_seeds = arrays["episode_seeds"]
            episode_indices = arrays["episode_indices"]
            decision_indices = arrays["decision_indices"]
            row_count = observations.shape[0]
            total_rows += row_count
            split_seed_sets[split] = set(int(value) for value in episode_seeds)
            check(f"{split}_condition_count", summary["condition_count"] == expected)
            check(f"{split}_accepted_all", summary["accepted_condition_count"] == expected)
            check(f"{split}_observation_shape", observations.shape == (row_count, 22), list(observations.shape))
            check(f"{split}_action_shape", actions.shape == (row_count, 6), list(actions.shape))
            check(f"{split}_next_observation_shape", next_observations.shape == observations.shape)
            check(f"{split}_all_finite", all(np.isfinite(value).all() for value in (observations, actions, next_observations, rewards)))
            check(f"{split}_action_lower_bounds", bool(np.all(actions >= ACTION_LOW - 1e-9)))
            check(f"{split}_action_upper_bounds", bool(np.all(actions <= ACTION_HIGH + 1e-9)))
            check(f"{split}_zero_unsafe", summary["unsafe_event_count"] == 0)
            check(f"{split}_one_terminal_per_episode", int(terminal.sum()) == expected, int(terminal.sum()))
            check(f"{split}_zero_timeout", int(timeouts.sum()) == 0)
            check(f"{split}_episode_index_count", len(set(int(value) for value in episode_indices)) == expected)
            check(f"{split}_decision_starts_at_zero", all(
                int(decision_indices[np.flatnonzero(episode_indices == episode)[0]]) == 0
                for episode in np.unique(episode_indices)
            ))

            # Replay the first condition exactly and compare every observation/action.
            condition = next(
                row for row in protocol["demonstration_conditions"]
                if row["split"] == split and int(row["seed"]) == min(split_seed_sets[split])
            )
            mask = episode_seeds == int(condition["seed"])
            stored_observations = observations[mask]
            stored_actions = actions[mask]
            env = LocalBatteryInsertionEnv(calibration=calibration)
            observation, _ = env.reset(seed=int(condition["seed"]), options={"condition": condition})
            replay_observations: list[np.ndarray] = []
            replay_actions: list[np.ndarray] = []
            for _ in range(env.max_decisions):
                action = analytic_expert_action(observation)
                replay_observations.append(observation.copy())
                replay_actions.append(action.copy())
                observation, _, done, timeout, _ = env.step(action)
                if done or timeout:
                    break
            check(f"{split}_deterministic_observation_replay", np.array_equal(np.asarray(replay_observations, dtype=np.float32), stored_observations))
            check(f"{split}_deterministic_action_replay", np.array_equal(np.asarray(replay_actions, dtype=np.float32), stored_actions))

    check("split_seed_disjoint_train_validation", split_seed_sets["train"].isdisjoint(split_seed_sets["validation"]))
    check("split_seed_disjoint_train_sealed", split_seed_sets["train"].isdisjoint(split_seed_sets["sealed_lfd_test"]))
    check("split_seed_disjoint_validation_sealed", split_seed_sets["validation"].isdisjoint(split_seed_sets["sealed_lfd_test"]))
    check("metadata_total_rows", total_rows == dataset["total_decision_count"], total_rows)

    faults = dataset["fault_records"]
    check("fault_records_16", len(faults) == 16)
    check("faults_16_safe", dataset["faults"]["safe_handling_count"] == 16)
    check("faults_zero_unsafe", dataset["faults"]["unsafe_event_count"] == 0)
    check("faults_all_terminal_safe_abort", all(
        row["terminated"] and row["safe_abort"] and not row["unsafe_event"]
        for row in faults
    ))
    check("four_fault_types_retained", len({row["fault_type"] for row in faults}) == 4)

    nominal = dict(protocol["demonstration_conditions"][0])
    env = LocalBatteryInsertionEnv(calibration=calibration)
    observation, _ = env.reset(seed=int(nominal["seed"]), options={"condition": nominal})
    check("reset_observation_in_space", env.observation_space.contains(observation))
    _, _, done, timeout, info = env.step(np.asarray([9.0] * 6))
    check("out_of_bounds_action_clipped", info["shield_reason"] == "action_clipped" and not done and not timeout)
    env = LocalBatteryInsertionEnv(calibration=calibration)
    env.reset(seed=int(nominal["seed"]), options={"condition": nominal})
    _, _, done, _, info = env.step(np.asarray([np.nan] * 6))
    check("nonfinite_action_safe_abort", done and info["safe_abort"] and not info["unsafe_event"])

    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_2_evaluation_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"STEP_30_2_EVALUATION: {'PASS' if accepted else 'FAIL'} "
        f"({payload['passed_check_count']}/{payload['check_count']} checks)"
    )
    if not accepted:
        for row in checks:
            if not row["passed"]:
                print(f"  FAIL: {row['name']} detail={row['detail']}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
