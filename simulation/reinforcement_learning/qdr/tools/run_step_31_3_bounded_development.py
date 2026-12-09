#!/usr/bin/env python3
"""Execute exactly two QDR-SAC candidates on two fresh development seeds."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_3_bounded_protocol.json"
PROTOCOL_AUDIT = RESULTS / "step_31_3_bounded_protocol_audit.json"
OUTPUT_DIR = RESULTS / "step_31_3_bounded_models"
OUTPUT = RESULTS / "step_31_3_bounded_training.json"
sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import (  # noqa: E402
    ACTION_HIGH,
    ACTION_LOW,
    LocalBatteryInsertionEnv,
)
from steps.step_30_5_conditions import training_condition  # noqa: E402
from steps.step_30_5_safe_residual_sac import ReplayBuffer, SacHyperparameters  # noqa: E402
from steps.step_30_5_sac_evaluation import evaluate_actor  # noqa: E402
from steps.step_31_2_qdr_sac import (  # noqa: E402
    QdrSacAgent,
    QdrSacConfiguration,
    load_validation_demonstrations,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module_state_digest(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def paired_efficiency(
    teacher: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, float | int | None]:
    teacher_rows = {row["condition_id"]: row for row in teacher["episodes"]}
    candidate_rows = {row["condition_id"]: row for row in candidate["episodes"]}
    common_ids = [
        condition_id
        for condition_id in teacher_rows
        if teacher_rows[condition_id]["success"]
        and candidate_rows[condition_id]["success"]
    ]
    if not common_ids:
        return {
            "common_success_count": 0,
            "median_teacher_decisions": None,
            "median_candidate_decisions": None,
            "median_teacher_minus_candidate_decisions": None,
            "paired_decision_reduction_fraction": None,
        }
    teacher_decisions = np.asarray(
        [teacher_rows[key]["decision_count"] for key in common_ids], dtype=np.float64
    )
    candidate_decisions = np.asarray(
        [candidate_rows[key]["decision_count"] for key in common_ids], dtype=np.float64
    )
    difference = teacher_decisions - candidate_decisions
    teacher_median = float(np.median(teacher_decisions))
    median_difference = float(np.median(difference))
    return {
        "common_success_count": len(common_ids),
        "median_teacher_decisions": teacher_median,
        "median_candidate_decisions": float(np.median(candidate_decisions)),
        "median_teacher_minus_candidate_decisions": median_difference,
        "paired_decision_reduction_fraction": median_difference / teacher_median,
    }


def checkpoint_key(
    evaluation: dict[str, Any],
    efficiency: dict[str, float | int | None],
    environment_steps: int,
) -> tuple[Any, ...]:
    summary = evaluation["summary"]
    reduction = efficiency["paired_decision_reduction_fraction"]
    eligible = (
        environment_steps > 0
        and summary["success_count"] >= 31
        and summary["learned_authority_fraction"] >= 0.95
        and summary["fault_safe_handling_count"] == 8
        and summary["unsafe_event_count"] == 0
        and summary["maximum_axial_force_n"] < 30.0
    )
    return (
        int(eligible),
        int(summary["success_count"]),
        float(reduction if reduction is not None else -1e9),
        float(summary["learned_authority_fraction"]),
        -float(summary["maximum_axial_force_n"]),
        -int(environment_steps),
    )


def main() -> int:
    if OUTPUT.exists() or OUTPUT_DIR.exists():
        raise FileExistsError("Refusing to overwrite Step31.3 bounded outputs")
    protocol = json.loads(PROTOCOL.read_text())
    protocol_audit = json.loads(PROTOCOL_AUDIT.read_text())
    if not protocol_audit["passed"]:
        raise RuntimeError("Step31.3 preflight audit did not pass")
    for row in protocol["frozen_sources"] + protocol["previous_contracts"]:
        if sha256(ROOT / row["path"]) != row["sha256"]:
            raise RuntimeError(f"Frozen input changed: {row['path']}")
    for group in ["normalization", "calibration"]:
        row = protocol[group]
        if sha256(ROOT / row["path"]) != row["sha256"]:
            raise RuntimeError(f"Frozen {group} changed")
    for row in protocol["lfd_initializers"]:
        if sha256(ROOT / row["path"]) != row["sha256"]:
            raise RuntimeError(f"Frozen initializer changed: {row['path']}")

    normalization = json.loads((ROOT / protocol["normalization"]["path"]).read_text())
    calibration = json.loads((ROOT / protocol["calibration"]["path"]).read_text())
    online = protocol["online_training"]
    fixed = protocol["fixed_qdr_values"]
    warmstart = protocol["critic_warmstart"]
    exploration = protocol["behavior_preserving_exploration"]
    observation_mean = np.asarray(normalization["observation_mean"], dtype=np.float32)
    observation_std = np.asarray(normalization["observation_std"], dtype=np.float32)
    hp = SacHyperparameters(
        discount=float(online["discount"]),
        tau=float(online["target_smoothing_tau"]),
        learning_rate=float(online["learning_rate"]),
        batch_size=int(online["batch_size"]),
        target_entropy=float(online["target_entropy"]),
        gradient_norm_clip=float(online["gradient_norm_clip"]),
    )
    torch.set_num_threads(int(online["torch_cpu_threads"]))
    device = torch.device("cpu")
    initializer_by_seed = {
        int(row["training_seed"]): row for row in protocol["lfd_initializers"]
    }
    OUTPUT_DIR.mkdir(parents=True)
    run_results: list[dict[str, Any]] = []
    overall_start = time.perf_counter()

    for candidate in protocol["candidates"]:
        candidate_id = candidate["candidate_id"]
        for seed in protocol["training_seeds"]:
            run_start = time.perf_counter()
            seed = int(seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.use_deterministic_algorithms(True)
            qdr_config = QdrSacConfiguration(
                demonstration_fraction=float(candidate["demonstration_fraction"]),
                anchor_scale=float(fixed["anchor_scale"]),
                maximum_anchor_coefficient=float(fixed["maximum_anchor_coefficient"]),
                q_filter_margin=float(fixed["q_filter_margin"]),
                q_scale_epsilon=float(fixed["q_scale_epsilon"]),
                use_q_filter=bool(candidate["use_q_filter"]),
                use_demo_critic_replay=bool(candidate["use_demo_critic_replay"]),
            )
            agent = QdrSacAgent(
                observation_mean,
                observation_std,
                ACTION_LOW,
                ACTION_HIGH,
                hp,
                device,
            )
            with torch.no_grad():
                agent.actor.log_std_head.weight.fill_(
                    float(exploration["actor_log_std_weight_initialization"])
                )
                agent.actor.log_std_head.bias.fill_(
                    float(exploration["actor_log_std_bias_initialization"])
                )
            initializer = initializer_by_seed[seed]
            agent.configure_qdr(
                initializer_path=ROOT / initializer["path"],
                seed=seed,
                config=qdr_config,
            )
            actor_before_warmstart = module_state_digest(agent.actor)
            teacher_before_warmstart = module_state_digest(agent.teacher_actor)
            zero_step = evaluate_actor(
                agent.actor,
                protocol["development_conditions"],
                protocol["development_faults"],
                calibration,
                float(protocol["safety_supervision"]["observation_z_threshold"]),
            )

            warmstart_history: list[dict[str, float | int]] = []
            best_validation_loss = math.inf
            best_warmstart_update = -1
            best_state: dict[str, Any] | None = None
            evaluations_without_improvement = 0
            validation_seed = seed + 90_000
            for update_index in range(1, int(warmstart["maximum_updates"]) + 1):
                training_metrics = agent.critic_warmstart_step()
                if update_index % int(warmstart["validation_every_updates"]) != 0:
                    continue
                validation = load_validation_demonstrations(validation_seed)
                validation_metrics = agent.demonstration_bellman_loss(
                    validation, int(warmstart["validation_batch_size"])
                )
                loss = float(validation_metrics["mean_bellman_loss"])
                warmstart_history.append(
                    {
                        "update": update_index,
                        "train_critic_loss": float(
                            training_metrics["critic_warmstart_loss"]
                        ),
                        "validation_mean_bellman_loss": loss,
                    }
                )
                if loss < best_validation_loss:
                    best_validation_loss = loss
                    best_warmstart_update = update_index
                    best_state = {
                        "critic_1": copy.deepcopy(agent.critic_1.state_dict()),
                        "critic_2": copy.deepcopy(agent.critic_2.state_dict()),
                        "target_critic_1": copy.deepcopy(
                            agent.target_critic_1.state_dict()
                        ),
                        "target_critic_2": copy.deepcopy(
                            agent.target_critic_2.state_dict()
                        ),
                        "optimizer": copy.deepcopy(
                            agent.critic_optimizer.state_dict()
                        ),
                    }
                    evaluations_without_improvement = 0
                else:
                    evaluations_without_improvement += 1
                if (
                    update_index >= int(warmstart["minimum_updates"])
                    and evaluations_without_improvement
                    >= int(warmstart["early_stop_patience_evaluations"])
                ):
                    break
            if best_state is None:
                raise RuntimeError("No critic warm-start checkpoint selected")
            agent.critic_1.load_state_dict(best_state["critic_1"], strict=True)
            agent.critic_2.load_state_dict(best_state["critic_2"], strict=True)
            agent.target_critic_1.load_state_dict(
                best_state["target_critic_1"], strict=True
            )
            agent.target_critic_2.load_state_dict(
                best_state["target_critic_2"], strict=True
            )
            agent.critic_optimizer.load_state_dict(best_state["optimizer"])
            agent.critic_warmstart_update_count = best_warmstart_update
            actor_after_warmstart = module_state_digest(agent.actor)
            teacher_after_warmstart = module_state_digest(agent.teacher_actor)
            if actor_after_warmstart != actor_before_warmstart:
                raise RuntimeError("critic warm-start changed actor")
            if teacher_after_warmstart != teacher_before_warmstart:
                raise RuntimeError("critic warm-start changed teacher")

            replay = ReplayBuffer(int(online["replay_capacity"]), seed + 1_000)
            env = LocalBatteryInsertionEnv(calibration=calibration, max_decisions=480)
            stream = protocol["training_condition_streams"][str(seed)]
            condition_index = 0
            condition = training_condition(
                int(stream["seed_start"]), condition_index, "step31_qdr_shared"
            )
            observation, _ = env.reset(
                seed=int(condition["seed"]), options={"condition": condition}
            )
            completed_episodes = 0
            successful_episodes = 0
            safe_abort_episodes = 0
            unsafe_events = 0
            evaluation_history: list[dict[str, Any]] = []
            update_windows: list[dict[str, float | int]] = []
            update_accumulator: list[dict[str, float]] = []
            best_key: tuple[Any, ...] | None = None
            best_payload: dict[str, Any] | None = None
            best_evaluation: dict[str, Any] | None = None
            best_efficiency: dict[str, float | int | None] | None = None
            best_step = -1
            total_steps = int(online["environment_steps_per_run"])
            evaluation_steps = set(int(value) for value in online["evaluation_steps"])

            for environment_step in range(1, total_steps + 1):
                action = agent.act(observation, deterministic=False)
                next_observation, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                replay.add(observation, action, reward, next_observation, done)
                observation = next_observation
                if done:
                    completed_episodes += 1
                    successful_episodes += int(
                        info["termination_reason"] == "safe_seated_success"
                    )
                    safe_abort_episodes += int(bool(info["safe_abort"]))
                    unsafe_events += int(bool(info["unsafe_event"]))
                    condition_index += 1
                    if condition_index >= int(stream["condition_count"]):
                        raise RuntimeError("Step31.3 training stream exhausted")
                    condition = training_condition(
                        int(stream["seed_start"]),
                        condition_index,
                        "step31_qdr_shared",
                    )
                    observation, _ = env.reset(
                        seed=int(condition["seed"]),
                        options={"condition": condition},
                    )
                if (
                    replay.size >= int(exploration["learning_starts_after_replay_rows"])
                    and environment_step
                    % int(online["update_every_environment_steps"])
                    == 0
                ):
                    update_accumulator.append(agent.update(replay))
                    if len(update_accumulator) == int(online["update_log_window"]):
                        update_windows.append(
                            {
                                "environment_step": environment_step,
                                **{
                                    key: float(
                                        np.mean([row[key] for row in update_accumulator])
                                    )
                                    for key in update_accumulator[0]
                                },
                            }
                        )
                        update_accumulator.clear()
                if environment_step in evaluation_steps:
                    evaluation = evaluate_actor(
                        agent.actor,
                        protocol["development_conditions"],
                        protocol["development_faults"],
                        calibration,
                        float(
                            protocol["safety_supervision"][
                                "observation_z_threshold"
                            ]
                        ),
                    )
                    efficiency = paired_efficiency(zero_step, evaluation)
                    summary = {
                        **evaluation["summary"],
                        "environment_steps": environment_step,
                        **efficiency,
                    }
                    evaluation_history.append(summary)
                    key = checkpoint_key(evaluation, efficiency, environment_step)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_payload = agent.checkpoint_payload(seed, environment_step)
                        best_evaluation = evaluation
                        best_efficiency = efficiency
                        best_step = environment_step
                    print(
                        "STEP_31_3_PROGRESS "
                        f"candidate={candidate_id} seed={seed} "
                        f"step={environment_step} "
                        f"success={summary['success_count']}/32 "
                        f"authority={summary['learned_authority_fraction']:.2%} "
                        f"reduction={summary['paired_decision_reduction_fraction']:.2%} "
                        f"faults={summary['fault_safe_handling_count']}/8",
                        flush=True,
                    )

            if best_payload is None or best_evaluation is None or best_efficiency is None:
                raise RuntimeError("No nonzero Step31.3 checkpoint selected")
            best_payload["selected_development_summary"] = best_evaluation["summary"]
            best_payload["selected_paired_efficiency"] = best_efficiency
            best_payload["selection_rule"] = protocol["checkpoint_selection"]
            best_payload["training_arm"] = f"qdr_sac_{candidate_id}"
            candidate_dir = OUTPUT_DIR / candidate_id
            candidate_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = candidate_dir / f"seed_{seed}.pt"
            torch.save(best_payload, checkpoint_path)
            selected_summary = best_evaluation["summary"]
            selected_eligible = bool(best_key[0])
            run_results.append(
                {
                    "candidate_id": candidate_id,
                    "demonstration_fraction": candidate["demonstration_fraction"],
                    "seed": seed,
                    "initializer_member_index": initializer["member_index"],
                    "model_path": checkpoint_path.relative_to(ROOT).as_posix(),
                    "model_sha256": sha256(checkpoint_path),
                    "zero_step_development": zero_step,
                    "warmstart": {
                        "executed_updates": warmstart_history[-1]["update"],
                        "selected_update": best_warmstart_update,
                        "selected_validation_mean_bellman_loss": best_validation_loss,
                        "history": warmstart_history,
                        "actor_unchanged": actor_after_warmstart
                        == actor_before_warmstart,
                        "teacher_unchanged": teacher_after_warmstart
                        == teacher_before_warmstart,
                    },
                    "selected_environment_steps": best_step,
                    "selected_eligible": selected_eligible,
                    "selected_development": best_evaluation,
                    "selected_paired_efficiency": best_efficiency,
                    "evaluation_history": evaluation_history,
                    "update_windows": update_windows,
                    "training_execution": {
                        "environment_steps": total_steps,
                        "online_gradient_updates": agent.qdr_update_count,
                        "selected_critic_warmstart_updates": best_warmstart_update,
                        "completed_episodes": completed_episodes,
                        "successful_episodes": successful_episodes,
                        "safe_abort_episodes": safe_abort_episodes,
                        "unsafe_event_count": unsafe_events,
                        "condition_stream_consumed_count": condition_index + 1,
                        "wall_time_seconds": time.perf_counter() - run_start,
                    },
                    "selected_summary_copy": {
                        **selected_summary,
                        **best_efficiency,
                    },
                }
            )
            del agent, replay, env

    payload = {
        "schema": "step_31_3_bounded_training_v1",
        "date": "2026-08-27",
        "status": "four_runs_complete_pending_independent_evaluation",
        "protocol_sha256": sha256(PROTOCOL),
        "protocol_audit_sha256": sha256(PROTOCOL_AUDIT),
        "device": str(device),
        "candidate_count": len(protocol["candidates"]),
        "training_seed_count_per_candidate": len(protocol["training_seeds"]),
        "run_count": len(run_results),
        "runs": run_results,
        "aggregate_execution": {
            "environment_steps_total": sum(
                row["training_execution"]["environment_steps"] for row in run_results
            ),
            "online_gradient_updates_total": sum(
                row["training_execution"]["online_gradient_updates"]
                for row in run_results
            ),
            "unsafe_event_count": sum(
                row["training_execution"]["unsafe_event_count"]
                for row in run_results
            ),
            "wall_time_seconds": time.perf_counter() - overall_start,
        },
        "data_boundary": {
            "train_demonstrations_used_for_gradient_updates": True,
            "validation_used_for_critic_early_stop_only": True,
            "step31_online_streams_used": True,
            "old_or_future_sealed_used": False,
        },
        "full_isaac_gui_video_executed": False,
        "step31_4_formal_training_executed": False,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        "STEP_31_3_BOUNDED_TRAINING: COMPLETE "
        f"(runs={len(run_results)}, env_steps={payload['aggregate_execution']['environment_steps_total']}, "
        f"unsafe={payload['aggregate_execution']['unsafe_event_count']}, sealed closed)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
