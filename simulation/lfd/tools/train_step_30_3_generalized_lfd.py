#!/usr/bin/env python3
"""Train the five-member Step-30.3 generalized behavior-cloning ensemble."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import ACTION_HIGH, ACTION_LOW  # noqa: E402
from steps.step_30_3_generalized_lfd import BoundedLfdActor  # noqa: E402


PROTOCOL = ROOT / "results/step_30_3_training_protocol.json"
OUTPUT_DIR = ROOT / "results/step_30_3_lfd_ensemble"
OUTPUT = ROOT / "results/step_30_3_training.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_action(action: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    return 2.0 * (action - low) / (high - low) - 1.0


def rare_mask(observation: np.ndarray, action: np.ndarray) -> np.ndarray:
    return np.asarray(
        (observation[:, 15] > 0.5)
        | (observation[:, 11] > 0.5)
        | (np.abs(action[:, 3] - 1.0) > 1e-7)
        | (np.abs(action[:, 4]) > 1e-7)
        | (np.abs(action[:, 5] - 1.0) > 1e-7),
        dtype=bool,
    )


@torch.no_grad()
def validation_score(
    actor: BoundedLfdActor,
    observations: torch.Tensor,
    target_normalized: torch.Tensor,
    rare: torch.Tensor,
) -> tuple[float, float, float]:
    actor.eval()
    prediction = actor.forward_normalized(observations)
    squared = torch.square(prediction - target_normalized).mean(dim=1)
    overall = float(squared.mean().item())
    rare_value = float(squared[rare].mean().item()) if bool(rare.any()) else overall
    return overall + rare_value, overall, rare_value


def cpu_state_dict(actor: BoundedLfdActor) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}


def train_member(
    member_index: int,
    seed: int,
    protocol: dict[str, Any],
    train_observation_np: np.ndarray,
    train_action_np: np.ndarray,
    train_episode_seeds: np.ndarray,
    validation_observation: torch.Tensor,
    validation_target: torch.Tensor,
    validation_rare: torch.Tensor,
    observation_mean: np.ndarray,
    observation_std: np.ndarray,
    device: torch.device,
) -> tuple[BoundedLfdActor, dict[str, Any], list[dict[str, Any]]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    unique_conditions = np.unique(train_episode_seeds)
    rng = np.random.default_rng(seed)
    bootstrap_conditions = rng.choice(
        unique_conditions, size=len(unique_conditions), replace=True
    )
    bootstrap_indices = np.concatenate(
        [np.flatnonzero(train_episode_seeds == condition) for condition in bootstrap_conditions]
    )
    bootstrap_observation_np = train_observation_np[bootstrap_indices]
    bootstrap_action_np = train_action_np[bootstrap_indices]
    bootstrap_rare_np = rare_mask(bootstrap_observation_np, bootstrap_action_np)

    train_observation = torch.as_tensor(
        bootstrap_observation_np, dtype=torch.float32, device=device
    )
    action_low = torch.as_tensor(ACTION_LOW, dtype=torch.float32, device=device)
    action_high = torch.as_tensor(ACTION_HIGH, dtype=torch.float32, device=device)
    train_target = normalized_action(
        torch.as_tensor(bootstrap_action_np, dtype=torch.float32, device=device),
        action_low,
        action_high,
    )
    train_weights = torch.as_tensor(
        np.where(
            bootstrap_rare_np,
            float(protocol["optimization"]["rare_training_weight"]),
            1.0,
        ),
        dtype=torch.float32,
        device=device,
    )
    actor = BoundedLfdActor(
        observation_mean, observation_std, ACTION_LOW, ACTION_HIGH
    ).to(device)
    optimizer = torch.optim.Adam(
        actor.parameters(),
        lr=float(protocol["optimization"]["learning_rate"]),
        weight_decay=float(protocol["optimization"]["weight_decay"]),
    )
    batch_size = int(protocol["optimization"]["batch_size"])
    maximum_epochs = int(protocol["optimization"]["maximum_epochs"])
    patience_limit = int(protocol["optimization"]["early_stopping_patience"])
    minimum_epochs = int(protocol["optimization"]["minimum_epochs"])
    best_score = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    patience = 0
    history: list[dict[str, Any]] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    for epoch in range(1, maximum_epochs + 1):
        actor.train()
        permutation = torch.randperm(
            train_observation.shape[0], generator=generator
        )
        running_loss = 0.0
        running_rows = 0
        for start in range(0, len(permutation), batch_size):
            indices_cpu = permutation[start : start + batch_size]
            indices = indices_cpu.to(device)
            prediction = actor.forward_normalized(train_observation[indices])
            row_loss = torch.square(prediction - train_target[indices]).mean(dim=1)
            weights = train_weights[indices]
            loss = (row_loss * weights).sum() / weights.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                actor.parameters(),
                float(protocol["optimization"]["gradient_norm_clip"]),
            )
            optimizer.step()
            running_loss += float(loss.item()) * len(indices_cpu)
            running_rows += len(indices_cpu)
        score, overall_mse, rare_mse = validation_score(
            actor, validation_observation, validation_target, validation_rare
        )
        history.append(
            {
                "epoch": epoch,
                "weighted_train_mse": round(running_loss / running_rows, 9),
                "validation_overall_normalized_mse": round(overall_mse, 9),
                "validation_rare_normalized_mse": round(rare_mse, 9),
                "selection_score": round(score, 9),
            }
        )
        if score < best_score - 1e-9:
            best_score = score
            best_epoch = epoch
            best_state = cpu_state_dict(actor)
            patience = 0
        else:
            patience += 1
        if epoch >= minimum_epochs and patience >= patience_limit:
            break
    if best_state is None:
        raise RuntimeError("No finite model state selected")
    actor.load_state_dict(best_state, strict=True)
    actor.eval()
    bootstrap_digest = hashlib.sha256(
        np.asarray(bootstrap_conditions, dtype=np.int64).tobytes()
    ).hexdigest()
    summary = {
        "member_index": member_index,
        "seed": seed,
        "bootstrap_draw_count": len(bootstrap_conditions),
        "bootstrap_unique_condition_count": len(np.unique(bootstrap_conditions)),
        "bootstrap_condition_sequence_sha256": bootstrap_digest,
        "bootstrap_row_count": len(bootstrap_indices),
        "bootstrap_rare_row_count": int(bootstrap_rare_np.sum()),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_selection_score": round(best_score, 9),
    }
    return actor, summary, history


@torch.no_grad()
def ensemble_metrics(
    actors: list[BoundedLfdActor],
    observations: torch.Tensor,
    actions: torch.Tensor,
    rare: torch.Tensor,
) -> dict[str, Any]:
    normalized_predictions = torch.stack(
        [actor.forward_normalized(observations) for actor in actors], dim=0
    )
    normalized_mean = normalized_predictions.mean(dim=0)
    low = torch.as_tensor(ACTION_LOW, dtype=torch.float32, device=observations.device)
    high = torch.as_tensor(ACTION_HIGH, dtype=torch.float32, device=observations.device)
    target_normalized = normalized_action(actions, low, high)
    physical_mean = low + 0.5 * (normalized_mean + 1.0) * (high - low)
    absolute_normalized_error = torch.abs(normalized_mean - target_normalized)
    physical_error = torch.abs(physical_mean - actions)
    normalized_std = normalized_predictions.std(dim=0, unbiased=False)
    per_action_mae = physical_error.mean(dim=0).cpu().numpy()
    return {
        "normalized_mae": float(absolute_normalized_error.mean().item()),
        "normalized_p95_absolute_error": float(
            torch.quantile(absolute_normalized_error.flatten(), 0.95).item()
        ),
        "rare_normalized_mae": float(absolute_normalized_error[rare].mean().item()),
        "p95_normalized_ensemble_std": float(
            torch.quantile(normalized_std.flatten(), 0.95).item()
        ),
        "maximum_normalized_ensemble_std": float(normalized_std.max().item()),
        "per_action_mae": {
            "lateral_y_residual_mm": float(per_action_mae[0] * 1000.0),
            "lateral_z_residual_mm": float(per_action_mae[1] * 1000.0),
            "yaw_residual_deg": float(np.rad2deg(per_action_mae[2])),
            "axial_speed_scale": float(per_action_mae[3]),
            "target_force_delta_n": float(per_action_mae[4]),
            "admittance_damping_scale": float(per_action_mae[5]),
        },
        "prediction_finite": bool(torch.isfinite(physical_mean).all().item()),
        "prediction_within_action_bounds": bool(
            ((physical_mean >= low) & (physical_mean <= high)).all().item()
        ),
    }


def main() -> int:
    if OUTPUT.exists() or OUTPUT_DIR.exists():
        raise FileExistsError("Refusing to overwrite Step-30.3 training outputs")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    train_path = ROOT / protocol["data"]["train_path"]
    validation_path = ROOT / protocol["data"]["validation_path"]
    if sha256(train_path) != protocol["data"]["train_sha256"]:
        raise RuntimeError("Training dataset hash changed")
    if sha256(validation_path) != protocol["data"]["validation_sha256"]:
        raise RuntimeError("Validation dataset hash changed")
    with np.load(train_path, allow_pickle=False) as data:
        train_observation_np = data["observations"].astype(np.float32)
        train_action_np = data["actions"].astype(np.float32)
        train_episode_seeds = data["episode_seeds"].astype(np.int64)
    with np.load(validation_path, allow_pickle=False) as data:
        validation_observation_np = data["observations"].astype(np.float32)
        validation_action_np = data["actions"].astype(np.float32)
    observation_mean = train_observation_np.mean(axis=0, dtype=np.float64).astype(np.float32)
    observation_std = train_observation_np.std(axis=0, dtype=np.float64).astype(np.float32)
    observation_std = np.maximum(
        observation_std,
        float(protocol["normalization"]["observation_std_floor"]),
    ).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    validation_observation = torch.as_tensor(
        validation_observation_np, dtype=torch.float32, device=device
    )
    validation_action = torch.as_tensor(
        validation_action_np, dtype=torch.float32, device=device
    )
    action_low = torch.as_tensor(ACTION_LOW, dtype=torch.float32, device=device)
    action_high = torch.as_tensor(ACTION_HIGH, dtype=torch.float32, device=device)
    validation_target = normalized_action(
        validation_action, action_low, action_high
    )
    validation_rare_np = rare_mask(
        validation_observation_np, validation_action_np
    )
    validation_rare = torch.as_tensor(
        validation_rare_np, dtype=torch.bool, device=device
    )
    OUTPUT_DIR.mkdir(parents=True)
    actors: list[BoundedLfdActor] = []
    member_summaries: list[dict[str, Any]] = []
    histories: dict[str, list[dict[str, Any]]] = {}
    model_records: list[dict[str, Any]] = []
    for member_index, seed in enumerate(protocol["model"]["member_seeds"]):
        actor, summary, history = train_member(
            member_index,
            int(seed),
            protocol,
            train_observation_np,
            train_action_np,
            train_episode_seeds,
            validation_observation,
            validation_target,
            validation_rare,
            observation_mean,
            observation_std,
            device,
        )
        actors.append(actor)
        member_summaries.append(summary)
        histories[f"member_{member_index}"] = history
        model_path = OUTPUT_DIR / f"member_{member_index}.pt"
        torch.save(
            {
                "schema": "step_30_3_lfd_actor_v1",
                "member_index": member_index,
                "seed": int(seed),
                "observation_mean": torch.as_tensor(observation_mean),
                "observation_std": torch.as_tensor(observation_std),
                "action_low": torch.as_tensor(ACTION_LOW),
                "action_high": torch.as_tensor(ACTION_HIGH),
                "state_dict": cpu_state_dict(actor),
            },
            model_path,
        )
        model_records.append(
            {
                "member_index": member_index,
                "path": str(model_path.relative_to(ROOT)),
                "sha256": sha256(model_path),
                "bytes": model_path.stat().st_size,
            }
        )
        print(
            f"member {member_index}: best_epoch={summary['best_epoch']} "
            f"score={summary['best_selection_score']:.8f}",
            flush=True,
        )
    metrics = ensemble_metrics(
        actors, validation_observation, validation_action, validation_rare
    )
    history_path = OUTPUT_DIR / "training_history.json"
    history_path.write_text(
        json.dumps(histories, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    normalization_path = OUTPUT_DIR / "normalization.json"
    normalization_path.write_text(
        json.dumps(
            {
                "observation_mean": observation_mean.tolist(),
                "observation_std": observation_std.tolist(),
                "action_low": ACTION_LOW.tolist(),
                "action_high": ACTION_HIGH.tolist(),
                "source": "train_only",
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    payload = {
        "schema": "step_30_3_training_v1",
        "date": "2026-08-22",
        "status": "trained_pending_independent_evaluation",
        "protocol_sha256": sha256(PROTOCOL),
        "device": str(device),
        "torch_version": torch.__version__,
        "opened_data_files": [
            {"path": str(train_path.relative_to(ROOT)), "sha256": sha256(train_path)},
            {"path": str(validation_path.relative_to(ROOT)), "sha256": sha256(validation_path)},
        ],
        "sealed_lfd_test_npz_opened": False,
        "historical_formal_data_opened": False,
        "train_row_count": len(train_observation_np),
        "validation_row_count": len(validation_observation_np),
        "validation_rare_row_count": int(validation_rare_np.sum()),
        "models": model_records,
        "member_training": member_summaries,
        "validation_ensemble_metrics": metrics,
        "history": {
            "path": str(history_path.relative_to(ROOT)),
            "sha256": sha256(history_path),
        },
        "normalization": {
            "path": str(normalization_path.relative_to(ROOT)),
            "sha256": sha256(normalization_path),
            "source": "train_only",
        },
        "closed_loop_executed": False,
        "reinforcement_learning_started": False,
        "claim_boundary": "offline_generalized_lfd_training_only_not_closed_loop_success",
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_3_TRAINING: COMPLETE "
        f"(validation normalized MAE={metrics['normalized_mae']:.6f}, "
        f"rare MAE={metrics['rare_normalized_mae']:.6f}, sealed unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
