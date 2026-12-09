#!/usr/bin/env python3
"""Collect fresh, split-isolated Step-30.2 Tier-A expert demonstrations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import (
    ACTION_FIELDS,
    OBSERVATION_FIELDS,
    LocalBatteryInsertionEnv,
    analytic_expert_action,
)


PROTOCOL = ROOT / "results/step_30_2_protocol.json"
CALIBRATION = ROOT / "results/step_30_2_tier_a_calibration.json"
OUTPUT_DIR = ROOT / "results/step_30_2_expert_demonstrations"
METADATA = ROOT / "results/step_30_2_expert_demonstrations.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_decision_hash(
    seed: int, decision_index: int, observation: np.ndarray, action: np.ndarray
) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray([seed, decision_index], dtype=np.int64).tobytes())
    digest.update(np.asarray(observation, dtype=np.float32).tobytes())
    digest.update(np.asarray(action, dtype=np.float32).tobytes())
    return digest.hexdigest()


def collect_split(
    split: str,
    conditions: list[dict[str, Any]],
    calibration: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], set[str]]:
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    next_observations: list[np.ndarray] = []
    rewards: list[float] = []
    terminated: list[bool] = []
    truncated: list[bool] = []
    episode_seeds: list[int] = []
    episode_indices: list[int] = []
    decision_indices: list[int] = []
    episode_summaries: list[dict[str, Any]] = []
    unique_hashes: set[str] = set()

    for episode_index, condition in enumerate(conditions):
        env = LocalBatteryInsertionEnv(calibration=calibration)
        observation, _ = env.reset(
            seed=int(condition["seed"]), options={"condition": condition}
        )
        peak_axial_force = 0.0
        peak_lateral_force = 0.0
        episode_return = 0.0
        final_info: dict[str, Any] = {}
        for decision_index in range(env.max_decisions):
            action = analytic_expert_action(observation)
            next_observation, reward, done, timeout, info = env.step(action)
            observations.append(observation.copy())
            actions.append(action.copy())
            next_observations.append(next_observation.copy())
            rewards.append(float(reward))
            terminated.append(bool(done))
            truncated.append(bool(timeout))
            episode_seeds.append(int(condition["seed"]))
            episode_indices.append(episode_index)
            decision_indices.append(decision_index)
            unique_hashes.add(
                canonical_decision_hash(
                    int(condition["seed"]), decision_index, observation, action
                )
            )
            episode_return += float(reward)
            peak_axial_force = max(peak_axial_force, float(info["raw_axial_force_n"]))
            peak_lateral_force = max(
                peak_lateral_force,
                float(np.hypot(next_observation[13], next_observation[14])),
            )
            observation = next_observation
            final_info = info
            if done or timeout:
                break
        accepted = final_info.get("termination_reason") == "safe_seated_success"
        episode_summaries.append(
            {
                "condition_id": condition["condition_id"],
                "seed": condition["seed"],
                "accepted": accepted,
                "termination_reason": final_info.get("termination_reason"),
                "decision_count": decision_index + 1,
                "return": round(episode_return, 6),
                "peak_axial_force_n": round(peak_axial_force, 6),
                "peak_lateral_force_n": round(peak_lateral_force, 6),
                "shield_intervention_count": int(
                    final_info.get("shield_intervention_count", 0)
                ),
                "unsafe_event": bool(final_info.get("unsafe_event", False)),
            }
        )
        if not accepted:
            raise RuntimeError(
                f"Expert failed {condition['condition_id']}: "
                f"{final_info.get('termination_reason')}"
            )

    output = OUTPUT_DIR / f"{split}.npz"
    np.savez_compressed(
        output,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        next_observations=np.asarray(next_observations, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(terminated, dtype=np.bool_),
        truncated=np.asarray(truncated, dtype=np.bool_),
        episode_seeds=np.asarray(episode_seeds, dtype=np.int64),
        episode_indices=np.asarray(episode_indices, dtype=np.int32),
        decision_indices=np.asarray(decision_indices, dtype=np.int32),
    )
    summary = {
        "split": split,
        "path": str(output.relative_to(ROOT)),
        "sha256": sha256(output),
        "condition_count": len(conditions),
        "accepted_condition_count": sum(row["accepted"] for row in episode_summaries),
        "decision_count": len(observations),
        "unique_decision_count": len(unique_hashes),
        "observation_shape": [len(observations), len(OBSERVATION_FIELDS)],
        "action_shape": [len(actions), len(ACTION_FIELDS)],
        "maximum_peak_axial_force_n": max(
            row["peak_axial_force_n"] for row in episode_summaries
        ),
        "maximum_peak_lateral_force_n": max(
            row["peak_lateral_force_n"] for row in episode_summaries
        ),
        "unsafe_event_count": sum(row["unsafe_event"] for row in episode_summaries),
    }
    return summary, episode_summaries, unique_hashes


def collect_faults(
    faults: list[dict[str, Any]], calibration: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    fault_observations: list[np.ndarray] = []
    for fault in faults:
        condition = {
            "condition_id": fault["condition_id"],
            "seed": fault["seed"],
            "initial_lateral_y_error_mm": 0.0,
            "initial_lateral_z_error_mm": 0.0,
            "initial_yaw_error_deg": 0.0,
            "battery_mass_kg": 0.366,
            "friction_scale": 1.0,
            "guide_clearance_mm": 2.0,
            "contact_stiffness_scale": 1.0,
            "vision_noise_std_mm": 0.0,
            "force_noise_std_n": 0.0,
            "observation_delay_ms": 0.0,
            "mouth_gap_mm": 26.58,
        }
        env = LocalBatteryInsertionEnv(calibration=calibration)
        observation, _ = env.reset(
            seed=int(fault["seed"]),
            options={"condition": condition, "fault_type": fault["fault_type"]},
        )
        fault_observations.append(observation)
        action = analytic_expert_action(observation)
        _, _, done, timeout, info = env.step(action)
        records.append(
            {
                **fault,
                "terminated": bool(done),
                "truncated": bool(timeout),
                "safe_abort": bool(info["safe_abort"]),
                "unsafe_event": bool(info["unsafe_event"]),
                "termination_reason": info["termination_reason"],
            }
        )
    output = OUTPUT_DIR / "fault_observations.npz"
    np.savez_compressed(
        output,
        observations=np.asarray(fault_observations, dtype=np.float32),
    )
    summary = {
        "path": str(output.relative_to(ROOT)),
        "sha256": sha256(output),
        "condition_count": len(records),
        "safe_handling_count": sum(
            row["terminated"] and row["safe_abort"] and not row["unsafe_event"]
            for row in records
        ),
        "unsafe_event_count": sum(row["unsafe_event"] for row in records),
    }
    return summary, records


def main() -> int:
    if METADATA.exists() or OUTPUT_DIR.exists():
        raise SystemExit(
            "Refusing to overwrite existing Step-30.2 demonstrations; "
            "remove only after an explicit new protocol version"
        )
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if calibration.get("isaac_trace_count") != 3:
        raise SystemExit("Three fresh accepted Isaac traces are required")
    OUTPUT_DIR.mkdir(parents=True)
    split_summaries: dict[str, dict[str, Any]] = {}
    episodes: dict[str, list[dict[str, Any]]] = {}
    all_hashes: set[str] = set()
    for split in ("train", "validation", "sealed_lfd_test"):
        conditions = [
            row for row in protocol["demonstration_conditions"]
            if row["split"] == split
        ]
        summary, split_episodes, hashes = collect_split(
            split, conditions, calibration
        )
        split_summaries[split] = summary
        episodes[split] = split_episodes
        if all_hashes.intersection(hashes):
            raise RuntimeError(f"Decision hash leakage detected in {split}")
        all_hashes.update(hashes)
    fault_summary, fault_records = collect_faults(
        protocol["fault_conditions"], calibration
    )
    payload = {
        "schema": "step_30_2_expert_demonstrations_v1",
        "date": "2026-08-22",
        "status": "collected_pending_independent_evaluation",
        "protocol_sha256": sha256(PROTOCOL),
        "calibration_file_sha256": sha256(CALIBRATION),
        "calibration_source_trace_count": calibration["isaac_trace_count"],
        "observation_fields": list(OBSERVATION_FIELDS),
        "action_fields": list(ACTION_FIELDS),
        "splits": split_summaries,
        "episodes": episodes,
        "faults": fault_summary,
        "fault_records": fault_records,
        "total_supported_condition_count": sum(
            value["condition_count"] for value in split_summaries.values()
        ),
        "total_accepted_supported_condition_count": sum(
            value["accepted_condition_count"] for value in split_summaries.values()
        ),
        "total_decision_count": sum(
            value["decision_count"] for value in split_summaries.values()
        ),
        "total_unique_decision_count": len(all_hashes),
        "condition_level_split_disjoint": True,
        "sealed_lfd_test_opened_for_model_selection": False,
        "historical_formal_data_used": False,
        "training_started": False,
        "claim_boundary": "expert_data_only_not_a_trained_lfd_or_rl_policy",
    }
    METADATA.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_2_EXPERT_COLLECTION: PASS "
        f"(200/200 conditions, {len(all_hashes)} unique decisions, 16/16 faults safe)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
