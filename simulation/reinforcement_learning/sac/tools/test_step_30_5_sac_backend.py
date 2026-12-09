#!/usr/bin/env python3
"""Deterministic unit tests for the project-local Step-30.5 SAC backend."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import ACTION_HIGH, ACTION_LOW
from steps.step_30_5_safe_residual_sac import (
    ReplayBuffer,
    SacAgent,
    SacHyperparameters,
    load_sac_actor,
)


OUTPUT = ROOT / "results/step_30_5_sac_backend_unit_tests.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 backend test result")
    torch.set_num_threads(1)
    torch.manual_seed(305000)
    rng = np.random.default_rng(305000)
    mean = np.zeros(22, dtype=np.float32)
    std = np.ones(22, dtype=np.float32)
    device = torch.device("cpu")
    agent = SacAgent(
        mean, std, ACTION_LOW, ACTION_HIGH, SacHyperparameters(), device
    )
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    observations = rng.normal(size=(64, 22)).astype(np.float32)
    with torch.no_grad():
        tensor = torch.as_tensor(observations)
        sampled, normalized, log_probability = agent.actor.sample(tensor)
        deterministic = agent.actor.deterministic(tensor)
    check("actor_sample_shape", tuple(sampled.shape) == (64, 6))
    check("actor_deterministic_shape", tuple(deterministic.shape) == (64, 6))
    check("actor_outputs_finite", bool(torch.isfinite(sampled).all() and torch.isfinite(log_probability).all()))
    check("actor_normalized_strict_bounds", bool((normalized > -1.0).all() and (normalized < 1.0).all()))
    check("actor_physical_bounds", bool((sampled >= torch.as_tensor(ACTION_LOW)).all() and (sampled <= torch.as_tensor(ACTION_HIGH)).all()))

    replay = ReplayBuffer(capacity=512, seed=305001)
    for _ in range(512):
        observation = rng.normal(size=22).astype(np.float32)
        action = rng.uniform(ACTION_LOW, ACTION_HIGH).astype(np.float32)
        next_observation = (observation + rng.normal(0.0, 0.01, size=22)).astype(np.float32)
        replay.add(observation, action, float(rng.normal()), next_observation, bool(rng.integers(0, 2)))
    check("replay_capacity", replay.size == 512 and replay.position == 0)
    batch = replay.sample(256, device)
    check("replay_batch_shapes", [tuple(value.shape) for value in batch] == [(256, 22), (256, 6), (256, 1), (256, 22), (256, 1)])
    before = {key: value.detach().clone() for key, value in agent.actor.state_dict().items()}
    metrics = agent.update(replay)
    changed = any(not torch.equal(before[key], value) for key, value in agent.actor.state_dict().items() if key not in {"observation_mean", "observation_std", "action_low", "action_high"})
    check("one_update_changes_actor", changed)
    check("update_metrics_finite", all(np.isfinite(value) for value in metrics.values()), metrics)
    check("automatic_temperature_positive", metrics["alpha"] > 0.0, metrics["alpha"])
    check("target_critics_frozen", all(not parameter.requires_grad for parameter in [*agent.target_critic_1.parameters(), *agent.target_critic_2.parameters()]))

    with tempfile.TemporaryDirectory(prefix="step30_5_sac_") as directory:
        path = Path(directory) / "checkpoint.pt"
        torch.save(agent.checkpoint_payload(305000, 512), path)
        loaded_actor, payload = load_sac_actor(path)
        with torch.no_grad():
            original_action = agent.actor.deterministic(torch.as_tensor(observations[:8]))
            loaded_action = loaded_actor.deterministic(torch.as_tensor(observations[:8]))
        check("checkpoint_roundtrip_exact", torch.equal(original_action, loaded_action))
        check("checkpoint_metadata", payload["seed"] == 305000 and payload["environment_steps"] == 512)

    accepted = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_30_5_sac_backend_unit_tests_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "device": "cpu",
        "torch_version": torch.__version__,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "backend_source_sha256": sha256(ROOT / "steps/step_30_5_safe_residual_sac.py"),
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_SAC_BACKEND_TEST: {'PASS' if accepted else 'FAIL'} ({payload['passed_check_count']}/{payload['check_count']} checks)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
