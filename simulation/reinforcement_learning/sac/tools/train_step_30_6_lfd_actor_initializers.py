#!/usr/bin/env python3
"""Adapt five generalized-LfD actors to the tuned SAC normalizer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import ACTION_HIGH, ACTION_LOW  # noqa: E402
from steps.step_30_3_generalized_lfd import load_lfd_actor  # noqa: E402
from steps.step_30_5_safe_residual_sac import SquashedGaussianActor  # noqa: E402
from steps.step_30_6_lfd_sac_initialization import copy_bounded_lfd_mean, mean_state_dict  # noqa: E402
from tools.train_step_30_3_generalized_lfd import rare_mask  # noqa: E402


PROTOCOL = ROOT / "results/step_30_6_lfd_initialization_protocol.json"
OUTPUT_DIR = ROOT / "results/step_30_6_lfd_sac_initializers"
OUTPUT = ROOT / "results/step_30_6_lfd_initialization_training.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_action(value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    return 2.0 * (value - low) / (high - low) - 1.0


def predict_normalized(actor: SquashedGaussianActor, observation: torch.Tensor) -> torch.Tensor:
    mean, _ = actor.distribution_parameters(observation)
    return torch.tanh(mean)


@torch.no_grad()
def score(actor, observations, targets, rare) -> tuple[float, float, float]:
    actor.eval()
    loss = torch.square(predict_normalized(actor, observations) - targets).mean(dim=1)
    overall = float(loss.mean().item())
    rare_loss = float(loss[rare].mean().item())
    return overall + rare_loss, overall, rare_loss


def main() -> int:
    if OUTPUT.exists() or OUTPUT_DIR.exists():
        raise FileExistsError("Refusing to overwrite Step-30.6 LfD initializers")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for source in protocol["sources"]:
        if sha256(ROOT / source["path"]) != source["sha256"]:
            raise RuntimeError(f"Frozen source changed: {source['path']}")
    for key in ("train", "validation"):
        row = protocol["data"][key]
        if sha256(ROOT / row["path"]) != row["sha256"]:
            raise RuntimeError(f"Frozen data changed: {row['path']}")
    norm_row = protocol["normalization"]
    if sha256(ROOT / norm_row["path"]) != norm_row["sha256"]:
        raise RuntimeError("Frozen normalization changed")
    normalization = json.loads((ROOT / norm_row["path"]).read_text(encoding="utf-8"))
    train = np.load(ROOT / protocol["data"]["train"]["path"])
    validation = np.load(ROOT / protocol["data"]["validation"]["path"])
    train_obs_np = train["observations"].astype(np.float32)
    train_act_np = train["actions"].astype(np.float32)
    train_seeds = train["episode_seeds"].astype(np.int64)
    val_obs = torch.as_tensor(validation["observations"], dtype=torch.float32)
    low = torch.as_tensor(ACTION_LOW, dtype=torch.float32)
    high = torch.as_tensor(ACTION_HIGH, dtype=torch.float32)
    val_target = normalized_action(torch.as_tensor(validation["actions"], dtype=torch.float32), low, high)
    val_rare = torch.as_tensor(rare_mask(validation["observations"], validation["actions"]), dtype=torch.bool)
    obs_mean = np.asarray(normalization["observation_mean"], dtype=np.float32)
    obs_std = np.asarray(normalization["observation_std"], dtype=np.float32)
    opt = protocol["optimization"]
    OUTPUT_DIR.mkdir(parents=True)
    members = []
    validation_predictions = []
    torch.set_num_threads(1)
    for mapping in protocol["member_mapping"]:
        index = int(mapping["member_index"])
        seed = int(mapping["bootstrap_seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        source = load_lfd_actor(ROOT / mapping["lfd_member"]["path"])
        actor = SquashedGaussianActor(obs_mean, obs_std, ACTION_LOW, ACTION_HIGH)
        copy_bounded_lfd_mean(actor, source)
        unique = np.unique(train_seeds)
        rng = np.random.default_rng(seed)
        draw = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(train_seeds == condition) for condition in draw])
        obs = torch.as_tensor(train_obs_np[indices], dtype=torch.float32)
        target = normalized_action(torch.as_tensor(train_act_np[indices], dtype=torch.float32), low, high)
        rare_np = rare_mask(train_obs_np[indices], train_act_np[indices])
        weights = torch.as_tensor(np.where(rare_np, float(opt["rare_training_weight"]), 1.0), dtype=torch.float32)
        parameters = [
            *actor.hidden_1.parameters(), *actor.hidden_2.parameters(), *actor.mean_head.parameters()
        ]
        optimizer = torch.optim.Adam(parameters, lr=float(opt["learning_rate"]), weight_decay=float(opt["weight_decay"]))
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        best_score = float("inf")
        best_state = None
        best_epoch = -1
        patience = 0
        history = []
        for epoch in range(1, int(opt["maximum_epochs"]) + 1):
            actor.train()
            order = torch.randperm(len(obs), generator=generator)
            for start in range(0, len(order), int(opt["batch_size"])):
                batch = order[start:start + int(opt["batch_size"])]
                row_loss = torch.square(predict_normalized(actor, obs[batch]) - target[batch]).mean(dim=1)
                loss = (row_loss * weights[batch]).sum() / weights[batch].sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, float(opt["gradient_norm_clip"]))
                optimizer.step()
            selection, overall, rare_value = score(actor, val_obs, val_target, val_rare)
            history.append({"epoch": epoch, "selection_score": selection, "validation_mse": overall, "validation_rare_mse": rare_value})
            if selection < best_score - 1e-9:
                best_score = selection
                best_epoch = epoch
                best_state = mean_state_dict(actor)
                patience = 0
            else:
                patience += 1
            if epoch >= int(opt["minimum_epochs"]) and patience >= int(opt["early_stopping_patience"]):
                break
        if best_state is None:
            raise RuntimeError("No initializer selected")
        current = actor.state_dict()
        current.update(best_state)
        actor.load_state_dict(current, strict=True)
        actor.eval()
        with torch.no_grad():
            prediction = predict_normalized(actor, val_obs)
        validation_predictions.append(prediction)
        output_path = ROOT / mapping["output"]
        model_payload = {
            "schema": "step_30_6_lfd_sac_mean_initializer_v1",
            "member_index": index,
            "bootstrap_seed": seed,
            "paired_rl_seed": int(mapping["paired_rl_seed"]),
            "source_lfd_path": mapping["lfd_member"]["path"],
            "source_lfd_sha256": mapping["lfd_member"]["sha256"],
            "observation_mean": actor.observation_mean.detach().cpu(),
            "observation_std": actor.observation_std.detach().cpu(),
            "mean_state_dict": mean_state_dict(actor),
            "log_std_pretrained": False,
            "critic_pretrained": False,
            "best_epoch": best_epoch,
            "best_selection_score": best_score,
        }
        torch.save(model_payload, output_path)
        members.append({
            "member_index": index,
            "bootstrap_seed": seed,
            "paired_rl_seed": int(mapping["paired_rl_seed"]),
            "path": mapping["output"],
            "sha256": sha256(output_path),
            "bytes": output_path.stat().st_size,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "best_selection_score": best_score,
        })
        print(f"STEP_30_6_LFD_INIT_PROGRESS member={index} best_epoch={best_epoch} score={best_score:.6g}", flush=True)
    stacked = torch.stack(validation_predictions)
    ensemble = stacked.mean(dim=0)
    absolute = torch.abs(ensemble - val_target)
    rare_absolute = absolute[val_rare]
    metrics = {
        "normalized_mae": float(absolute.mean().item()),
        "normalized_p95_absolute_error": float(torch.quantile(absolute.flatten(), 0.95).item()),
        "rare_normalized_mae": float(rare_absolute.mean().item()),
        "prediction_finite": bool(torch.isfinite(stacked).all().item()),
        "prediction_bounded": bool(((stacked >= -1.0) & (stacked <= 1.0)).all().item()),
    }
    gates = protocol["acceptance"]
    checks = {
        "five_initializers": len(members) == 5,
        "normalized_mae": metrics["normalized_mae"] <= float(gates["validation_normalized_mae_max"]),
        "p95": metrics["normalized_p95_absolute_error"] <= float(gates["validation_p95_absolute_error_max"]),
        "rare_mae": metrics["rare_normalized_mae"] <= float(gates["rare_normalized_mae_max"]),
        "finite": metrics["prediction_finite"],
        "bounded": metrics["prediction_bounded"],
    }
    accepted = all(checks.values())
    output = {
        "schema": "step_30_6_lfd_initialization_training_v1",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "protocol_sha256": sha256(PROTOCOL),
        "sealed_conditions_executed": False,
        "members": members,
        "validation_ensemble_metrics": metrics,
        "acceptance_checks": checks,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_LFD_INITIALIZER_TRAINING: {'PASS' if accepted else 'FAIL'} ({metrics})")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
