#!/usr/bin/env python3
"""Independently evaluate the Step-30.3 LfD ensemble without sealed data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_2_local_insertion_env import ACTION_HIGH, ACTION_LOW  # noqa: E402
from steps.step_30_3_generalized_lfd import load_lfd_actor  # noqa: E402


PROTOCOL = ROOT / "results/step_30_3_training_protocol.json"
TRAINING = ROOT / "results/step_30_3_training.json"
OUTPUT = ROOT / "results/step_30_3_evaluation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_action(action: torch.Tensor) -> torch.Tensor:
    low = torch.as_tensor(ACTION_LOW, dtype=torch.float32)
    high = torch.as_tensor(ACTION_HIGH, dtype=torch.float32)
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


def main() -> int:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    gates = protocol["offline_acceptance_gates"]
    check("protocol_schema", protocol["schema"] == "step_30_3_training_protocol_v1")
    check("protocol_frozen_before_training", protocol["status"] == "frozen_before_training")
    check("step_30_2_user_confirmed", protocol["step_30_2_user_confirmation_received"])
    check("five_member_contract", protocol["model"]["ensemble_member_count"] == 5)
    check("architecture_contract", protocol["model"]["architecture"] == "MLP_22_256_256_6_with_ReLU_and_tanh_bounded_output")
    check("condition_bootstrap_contract", protocol["model"]["condition_level_bootstrap"])
    check("train_conditions_128", protocol["data"]["train_condition_count"] == 128)
    check("validation_conditions_32", protocol["data"]["validation_condition_count"] == 32)
    check("sealed_forbidden", not protocol["data"]["sealed_lfd_test_opened_for_training_or_selection"])
    check("historical_formal_forbidden", not protocol["data"]["historical_step_25_28_9_or_29_formal_data_used"])
    check("training_protocol_hash", training["protocol_sha256"] == sha256(PROTOCOL))
    check("training_schema", training["schema"] == "step_30_3_training_v1")
    check("training_status", training["status"] == "trained_pending_independent_evaluation")
    check("training_sealed_unopened", training["sealed_lfd_test_npz_opened"] is False)
    check("training_historical_unopened", training["historical_formal_data_opened"] is False)
    check("closed_loop_not_executed", training["closed_loop_executed"] is False)
    check("rl_not_started", training["reinforcement_learning_started"] is False)

    opened_paths = {row["path"] for row in training["opened_data_files"]}
    expected_opened = {protocol["data"]["train_path"], protocol["data"]["validation_path"]}
    check("only_train_validation_opened", opened_paths == expected_opened, sorted(opened_paths))
    check("sealed_path_not_opened", protocol["data"]["sealed_lfd_test_path_frozen_but_forbidden_to_open"] not in opened_paths)
    for row in training["opened_data_files"]:
        path = ROOT / row["path"]
        check(f"opened_hash_{path.stem}", sha256(path) == row["sha256"])

    train_path = ROOT / protocol["data"]["train_path"]
    validation_path = ROOT / protocol["data"]["validation_path"]
    check("train_protocol_hash", sha256(train_path) == protocol["data"]["train_sha256"])
    check("validation_protocol_hash", sha256(validation_path) == protocol["data"]["validation_sha256"])
    with np.load(train_path, allow_pickle=False) as arrays:
        train_observation = arrays["observations"].astype(np.float32)
        train_seeds = arrays["episode_seeds"].astype(np.int64)
    with np.load(validation_path, allow_pickle=False) as arrays:
        validation_observation_np = arrays["observations"].astype(np.float32)
        validation_action_np = arrays["actions"].astype(np.float32)
        validation_seeds = arrays["episode_seeds"].astype(np.int64)
    check("train_rows", len(train_observation) == training["train_row_count"])
    check("validation_rows", len(validation_observation_np) == training["validation_row_count"])
    check("train_validation_condition_disjoint", set(train_seeds).isdisjoint(set(validation_seeds)))
    check("train_condition_count", len(np.unique(train_seeds)) == 128)
    check("validation_condition_count", len(np.unique(validation_seeds)) == 32)

    normalization_path = ROOT / training["normalization"]["path"]
    check("normalization_hash", sha256(normalization_path) == training["normalization"]["sha256"])
    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    expected_mean = train_observation.mean(axis=0, dtype=np.float64).astype(np.float32)
    expected_std = np.maximum(
        train_observation.std(axis=0, dtype=np.float64).astype(np.float32),
        float(protocol["normalization"]["observation_std_floor"]),
    )
    check("normalization_train_only", normalization["source"] == "train_only")
    check("observation_mean_exact", np.array_equal(np.asarray(normalization["observation_mean"], dtype=np.float32), expected_mean))
    check("observation_std_exact", np.array_equal(np.asarray(normalization["observation_std"], dtype=np.float32), expected_std))
    check("action_low_exact", np.array_equal(np.asarray(normalization["action_low"], dtype=np.float32), ACTION_LOW))
    check("action_high_exact", np.array_equal(np.asarray(normalization["action_high"], dtype=np.float32), ACTION_HIGH))

    history_path = ROOT / training["history"]["path"]
    check("history_hash", sha256(history_path) == training["history"]["sha256"])
    histories = json.loads(history_path.read_text(encoding="utf-8"))
    check("history_member_count", len(histories) == 5)
    check("model_record_count", len(training["models"]) == 5)
    check("member_summary_count", len(training["member_training"]) == 5)
    check("member_seeds_exact", [row["seed"] for row in training["member_training"]] == protocol["model"]["member_seeds"])
    check("bootstrap_digests_unique", len({row["bootstrap_condition_sequence_sha256"] for row in training["member_training"]}) == 5)

    unique_train_conditions = np.unique(train_seeds)
    actors = []
    model_hashes = []
    probe = torch.as_tensor(validation_observation_np[:256], dtype=torch.float32)
    for model_record, member in zip(training["models"], training["member_training"]):
        member_index = member["member_index"]
        path = ROOT / model_record["path"]
        model_hashes.append(model_record["sha256"])
        check(f"member_{member_index}_file_hash", sha256(path) == model_record["sha256"])
        check(f"member_{member_index}_file_size", path.stat().st_size == model_record["bytes"])
        actor = load_lfd_actor(path)
        actors.append(actor)
        linears = [module for module in actor.network if isinstance(module, torch.nn.Linear)]
        check(f"member_{member_index}_linear_shapes", [(layer.in_features, layer.out_features) for layer in linears] == [(22, 256), (256, 256), (256, 6)])
        check(f"member_{member_index}_parameters_finite", all(torch.isfinite(parameter).all().item() for parameter in actor.parameters()))
        with torch.no_grad():
            prediction = actor(probe)
        check(f"member_{member_index}_probe_finite", torch.isfinite(prediction).all().item())
        check(f"member_{member_index}_probe_bounded", bool(((prediction >= torch.as_tensor(ACTION_LOW)) & (prediction <= torch.as_tensor(ACTION_HIGH))).all().item()))
        reloaded = load_lfd_actor(path)
        with torch.no_grad():
            reload_prediction = reloaded(probe)
        check(f"member_{member_index}_deterministic_reload_exact", torch.equal(prediction, reload_prediction))

        rng = np.random.default_rng(int(member["seed"]))
        bootstrap = rng.choice(unique_train_conditions, size=128, replace=True)
        digest = hashlib.sha256(np.asarray(bootstrap, dtype=np.int64).tobytes()).hexdigest()
        check(f"member_{member_index}_bootstrap_digest", digest == member["bootstrap_condition_sequence_sha256"])
        check(f"member_{member_index}_bootstrap_draws", member["bootstrap_draw_count"] == 128)
        check(f"member_{member_index}_best_epoch_valid", 1 <= member["best_epoch"] <= protocol["optimization"]["maximum_epochs"])
        check(f"member_{member_index}_history_length", len(histories[f"member_{member_index}"]) == member["epochs_run"])
        check(f"member_{member_index}_finite_history", all(
            np.isfinite(row["selection_score"])
            and np.isfinite(row["weighted_train_mse"])
            for row in histories[f"member_{member_index}"]
        ))
    check("five_model_hashes_unique", len(set(model_hashes)) == 5)

    validation_observation = torch.as_tensor(validation_observation_np, dtype=torch.float32)
    validation_action = torch.as_tensor(validation_action_np, dtype=torch.float32)
    normalized_predictions = torch.stack(
        [actor.forward_normalized(validation_observation) for actor in actors], dim=0
    )
    normalized_mean = normalized_predictions.mean(dim=0)
    low = torch.as_tensor(ACTION_LOW, dtype=torch.float32)
    high = torch.as_tensor(ACTION_HIGH, dtype=torch.float32)
    physical_mean = low + 0.5 * (normalized_mean + 1.0) * (high - low)
    target_normalized = normalized_action(validation_action)
    absolute_normalized_error = torch.abs(normalized_mean - target_normalized)
    normalized_std = normalized_predictions.std(dim=0, unbiased=False)
    rare_np = rare_mask(validation_observation_np, validation_action_np)
    rare = torch.as_tensor(rare_np, dtype=torch.bool)
    physical_mae = (
        torch.abs(physical_mean - validation_action)
        .mean(dim=0)
        .detach()
        .numpy()
    )
    metrics = {
        "normalized_mae": float(absolute_normalized_error.mean().item()),
        "normalized_p95_absolute_error": float(torch.quantile(absolute_normalized_error.flatten(), 0.95).item()),
        "rare_normalized_mae": float(absolute_normalized_error[rare].mean().item()),
        "p95_normalized_ensemble_std": float(torch.quantile(normalized_std.flatten(), 0.95).item()),
        "per_action_mae": {
            "lateral_y_residual_mm": float(physical_mae[0] * 1000.0),
            "lateral_z_residual_mm": float(physical_mae[1] * 1000.0),
            "yaw_residual_deg": float(np.rad2deg(physical_mae[2])),
            "axial_speed_scale": float(physical_mae[3]),
            "target_force_delta_n": float(physical_mae[4]),
            "admittance_damping_scale": float(physical_mae[5]),
        },
        "validation_rare_row_count": int(rare_np.sum()),
    }
    check("validation_rare_count_reproduced", metrics["validation_rare_row_count"] == training["validation_rare_row_count"])
    check("all_five_finite", torch.isfinite(normalized_predictions).all().item())
    check("ensemble_actions_bounded", bool(((physical_mean >= low) & (physical_mean <= high)).all().item()))
    check("gate_normalized_mae", metrics["normalized_mae"] <= gates["ensemble_validation_normalized_mae_max"], metrics["normalized_mae"])
    check("gate_normalized_p95", metrics["normalized_p95_absolute_error"] <= gates["ensemble_validation_normalized_p95_absolute_error_max"], metrics["normalized_p95_absolute_error"])
    check("gate_lateral_y_mae", metrics["per_action_mae"]["lateral_y_residual_mm"] <= gates["validation_lateral_y_mae_mm_max"])
    check("gate_lateral_z_mae", metrics["per_action_mae"]["lateral_z_residual_mm"] <= gates["validation_lateral_z_mae_mm_max"])
    check("gate_yaw_mae", metrics["per_action_mae"]["yaw_residual_deg"] <= gates["validation_yaw_mae_deg_max"])
    check("gate_axial_speed_mae", metrics["per_action_mae"]["axial_speed_scale"] <= gates["validation_axial_speed_scale_mae_max"])
    check("gate_target_force_mae", metrics["per_action_mae"]["target_force_delta_n"] <= gates["validation_target_force_delta_mae_n_max"])
    check("gate_damping_mae", metrics["per_action_mae"]["admittance_damping_scale"] <= gates["validation_damping_scale_mae_max"])
    check("gate_rare_mae", metrics["rare_normalized_mae"] <= gates["validation_rare_normalized_mae_max"], metrics["rare_normalized_mae"])
    check("gate_ensemble_std_p95", metrics["p95_normalized_ensemble_std"] <= gates["ensemble_validation_p95_normalized_std_max"], metrics["p95_normalized_ensemble_std"])

    training_metrics = training["validation_ensemble_metrics"]
    check("training_metric_normalized_mae_reproduced", abs(metrics["normalized_mae"] - training_metrics["normalized_mae"]) <= 1e-6)
    check("training_metric_rare_mae_reproduced", abs(metrics["rare_normalized_mae"] - training_metrics["rare_normalized_mae"]) <= 1e-6)
    check("training_metric_std_reproduced", abs(metrics["p95_normalized_ensemble_std"] - training_metrics["p95_normalized_ensemble_std"]) <= 1e-6)

    accepted = all(row["passed"] for row in checks)
    result = {
        "schema": "step_30_3_evaluation_v1",
        "date": "2026-08-22",
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "check_count": len(checks),
        "passed_check_count": sum(row["passed"] for row in checks),
        "sealed_lfd_test_npz_opened": False,
        "metrics": metrics,
        "checks": checks,
    }
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"STEP_30_3_EVALUATION: {'PASS' if accepted else 'FAIL'} "
        f"({result['passed_check_count']}/{result['check_count']} checks, "
        f"normalized MAE={metrics['normalized_mae']:.6f}, sealed unopened)"
    )
    if not accepted:
        for row in checks:
            if not row["passed"]:
                print(f"  FAIL: {row['name']} detail={row['detail']}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
