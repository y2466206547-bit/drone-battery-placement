#!/usr/bin/env python3
"""Train five frozen Step-30.5 scratch safe-residual SAC replicas."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import (  # noqa: E402
    ACTION_HIGH,
    ACTION_LOW,
    LocalBatteryInsertionEnv,
)
from steps.step_30_5_conditions import training_condition  # noqa: E402
from steps.step_30_5_safe_residual_sac import (  # noqa: E402
    ReplayBuffer,
    SacAgent,
    SacHyperparameters,
)
from steps.step_30_5_sac_evaluation import evaluate_actor  # noqa: E402


PROTOCOL = ROOT / "results/step_30_5_training_protocol.json"
OUTPUT_DIR = ROOT / "results/step_30_5_scratch_sac"
OUTPUT = ROOT / "results/step_30_5_training.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection_key(evaluation: dict[str, Any], environment_steps: int) -> tuple[Any, ...]:
    summary = evaluation["summary"]
    median = summary["median_success_decisions"]
    return (
        int(summary["success_count"]),
        float(summary["learned_authority_fraction"]),
        -float(median if median is not None else 1e9),
        -float(summary["maximum_axial_force_n"]),
        -int(environment_steps),
    )


def main() -> int:
    if OUTPUT.exists() or OUTPUT_DIR.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 training outputs")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for relative, expected in protocol["frozen_source_hashes"].items():
        if sha256(ROOT / relative) != expected:
            raise RuntimeError(f"Frozen source changed: {relative}")
    normalization_path = ROOT / protocol["normalization"]["path"]
    calibration_path = ROOT / protocol["calibration"]["path"]
    if sha256(normalization_path) != protocol["normalization"]["sha256"]:
        raise RuntimeError("Normalization changed")
    if sha256(calibration_path) != protocol["calibration"]["sha256"]:
        raise RuntimeError("Calibration changed")
    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    observation_mean = np.asarray(normalization["observation_mean"], dtype=np.float32)
    observation_std = np.asarray(normalization["observation_std"], dtype=np.float32)
    training = protocol["training"]
    hp = SacHyperparameters(
        discount=float(training["discount"]),
        tau=float(training["target_smoothing_tau"]),
        learning_rate=float(training["learning_rate"]),
        batch_size=int(training["batch_size"]),
        target_entropy=float(training["target_entropy"]),
        gradient_norm_clip=float(training["gradient_norm_clip"]),
    )
    device = torch.device("cpu")
    torch.set_num_threads(int(training["torch_cpu_threads"]))
    OUTPUT_DIR.mkdir(parents=True)
    member_results: list[dict[str, Any]] = []
    overall_start = time.perf_counter()

    for member_index, seed in enumerate(protocol["training_seeds"]):
        member_start = time.perf_counter()
        seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        rng = np.random.default_rng(seed)
        agent = SacAgent(
            observation_mean,
            observation_std,
            ACTION_LOW,
            ACTION_HIGH,
            hp,
            device,
        )
        replay = ReplayBuffer(int(training["replay_capacity"]), seed + 1000)
        env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=480)
        stream_start = int(
            protocol["training_condition_streams"][str(seed)]["seed_start"]
        )
        stream_count = int(
            protocol["training_condition_streams"][str(seed)]["condition_count"]
        )
        condition_index = 0
        condition = training_condition(stream_start, condition_index, "shared")
        observation, _ = env.reset(seed=int(condition["seed"]), options={"condition": condition})
        episode_return = 0.0
        completed_episodes = 0
        successful_episodes = 0
        safe_abort_episodes = 0
        unsafe_events = 0
        evaluation_history: list[dict[str, Any]] = []
        update_windows: list[dict[str, Any]] = []
        update_accumulator: list[dict[str, float]] = []
        best_key: tuple[Any, ...] | None = None
        best_payload: dict[str, Any] | None = None
        best_evaluation: dict[str, Any] | None = None
        best_step = -1
        steps_to_80: int | None = None

        def run_development_evaluation(environment_steps: int) -> None:
            nonlocal best_key, best_payload, best_evaluation, best_step, steps_to_80
            evaluation = evaluate_actor(
                agent.actor,
                protocol["development_conditions"],
                protocol["development_faults"],
                calibration,
                float(protocol["safety_supervision"]["observation_z_threshold"]),
            )
            summary = dict(evaluation["summary"])
            summary["environment_steps"] = int(environment_steps)
            evaluation_history.append(summary)
            if summary["success_count"] >= int(protocol["development_gates"]["success_count_for_80_percent"]):
                if steps_to_80 is None:
                    steps_to_80 = int(environment_steps)
            key = selection_key(evaluation, environment_steps)
            if best_key is None or key > best_key:
                best_key = key
                best_payload = agent.checkpoint_payload(seed, environment_steps)
                best_evaluation = evaluation
                best_step = int(environment_steps)
            print(
                "STEP_30_5_PROGRESS "
                f"seed={seed} step={environment_steps} "
                f"success={summary['success_count']}/32 "
                f"authority={summary['learned_authority_fraction']:.3%} "
                f"faults={summary['fault_safe_handling_count']}/8",
                flush=True,
            )

        run_development_evaluation(0)
        total_steps = int(training["environment_steps_per_seed"])
        learning_starts = int(training["learning_starts"])
        update_every = int(training["update_every_environment_steps"])
        evaluation_steps = set(int(value) for value in training["evaluation_steps"])
        for environment_step in range(1, total_steps + 1):
            if environment_step <= learning_starts:
                action = rng.uniform(ACTION_LOW, ACTION_HIGH).astype(np.float32)
            else:
                action = agent.act(observation, deterministic=False)
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            replay.add(observation, action, reward, next_observation, done)
            observation = next_observation
            episode_return += float(reward)
            if done:
                completed_episodes += 1
                successful_episodes += int(info["termination_reason"] == "safe_seated_success")
                safe_abort_episodes += int(bool(info["safe_abort"]))
                unsafe_events += int(bool(info["unsafe_event"]))
                condition_index += 1
                if condition_index >= stream_count:
                    raise RuntimeError("Frozen training condition stream exhausted")
                condition = training_condition(stream_start, condition_index, "shared")
                observation, _ = env.reset(seed=int(condition["seed"]), options={"condition": condition})
                episode_return = 0.0
            if (
                environment_step >= learning_starts
                and environment_step % update_every == 0
                and replay.size >= hp.batch_size
            ):
                update_accumulator.append(agent.update(replay))
                if len(update_accumulator) == int(training["update_log_window"]):
                    update_windows.append(
                        {
                            "environment_step": environment_step,
                            **{
                                key: float(np.mean([row[key] for row in update_accumulator]))
                                for key in update_accumulator[0]
                            },
                        }
                    )
                    update_accumulator.clear()
            if environment_step in evaluation_steps:
                run_development_evaluation(environment_step)

        if best_payload is None or best_evaluation is None:
            raise RuntimeError("No development checkpoint selected")
        best_payload["selected_development_summary"] = best_evaluation["summary"]
        best_payload["selection_rule"] = protocol["model_selection"]["rule"]
        best_payload["training_arm"] = "scratch_safe_residual_sac"
        checkpoint_path = OUTPUT_DIR / f"seed_{seed}.pt"
        torch.save(best_payload, checkpoint_path)
        member_results.append(
            {
                "member_index": member_index,
                "seed": seed,
                "model_path": checkpoint_path.relative_to(ROOT).as_posix(),
                "model_sha256": sha256(checkpoint_path),
                "selected_environment_steps": best_step,
                "steps_to_80_percent_development_success": steps_to_80,
                "selected_development": best_evaluation,
                "evaluation_history": evaluation_history,
                "update_windows": update_windows,
                "training_execution": {
                    "environment_steps": total_steps,
                    "gradient_updates": agent.update_count,
                    "completed_episodes": completed_episodes,
                    "successful_episodes": successful_episodes,
                    "safe_abort_episodes": safe_abort_episodes,
                    "unsafe_event_count": unsafe_events,
                    "condition_stream_consumed_count": condition_index + 1,
                    "wall_time_seconds": time.perf_counter() - member_start,
                },
            }
        )
        del replay, agent, env

    gate = protocol["development_gates"]
    checks = {
        "five_training_seeds_complete": len(member_results) == 5,
        "all_reached_80_percent": all(
            row["steps_to_80_percent_development_success"] is not None
            for row in member_results
        ),
        "all_selected_success_gate": all(
            row["selected_development"]["summary"]["success_count"]
            >= int(gate["minimum_selected_success_count_per_seed"])
            for row in member_results
        ),
        "all_faults_safe": all(
            row["selected_development"]["summary"]["fault_safe_handling_count"] == 8
            for row in member_results
        ),
        "zero_unsafe": all(
            row["selected_development"]["summary"]["unsafe_event_count"] == 0
            and row["training_execution"]["unsafe_event_count"] == 0
            for row in member_results
        ),
        "minimum_learning_authority": all(
            row["selected_development"]["summary"]["learned_authority_fraction"]
            >= float(gate["minimum_learned_authority_fraction"])
            for row in member_results
        ),
        "maximum_axial_force": all(
            row["selected_development"]["summary"]["maximum_axial_force_n"] < 30.0
            for row in member_results
        ),
    }
    accepted = all(checks.values())
    payload = {
        "schema": "step_30_5_scratch_sac_training_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "protocol_sha256": sha256(PROTOCOL),
        "device": str(device),
        "sealed_conditions_executed": False,
        "lfd_weights_loaded": False,
        "members": member_results,
        "acceptance_checks": checks,
        "aggregate": {
            "training_seed_count": len(member_results),
            "environment_steps_total": sum(row["training_execution"]["environment_steps"] for row in member_results),
            "gradient_updates_total": sum(row["training_execution"]["gradient_updates"] for row in member_results),
            "median_steps_to_80_percent": float(np.median([row["steps_to_80_percent_development_success"] for row in member_results if row["steps_to_80_percent_development_success"] is not None])) if any(row["steps_to_80_percent_development_success"] is not None for row in member_results) else None,
            "selected_success_counts": [row["selected_development"]["summary"]["success_count"] for row in member_results],
            "selected_learning_authority_fractions": [row["selected_development"]["summary"]["learned_authority_fraction"] for row in member_results],
            "unsafe_event_count": sum(row["training_execution"]["unsafe_event_count"] for row in member_results),
            "wall_time_seconds": time.perf_counter() - overall_start,
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_5_SCRATCH_SAC_TRAINING: "
        f"{'PASS' if accepted else 'FAIL'} "
        f"(success={payload['aggregate']['selected_success_counts']}, "
        f"median_steps80={payload['aggregate']['median_steps_to_80_percent']}, "
        f"unsafe={payload['aggregate']['unsafe_event_count']})",
        flush=True,
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
