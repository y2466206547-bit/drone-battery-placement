#!/usr/bin/env python3
"""Train the Step-25.3 formal MLP-ensemble behavior-cloning shadow policy."""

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

from steps.experiments.step_25_3_behavior_cloning_shadow import (
    FAULT_IDS,
    MODEL_SCHEMA,
    build_fault_packets,
    infer_shadow,
    packet_from_sample,
    sha256,
)


RESULTS = ROOT / "results"
SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
DATASET_MANIFEST = RESULTS / "step_25_2_dataset_manifest.json"
DEFAULT_MODEL = RESULTS / "step_25_3_behavior_cloning_model.json"
DEFAULT_PREDICTIONS = RESULTS / "step_25_3_shadow_predictions.jsonl"
DEFAULT_EVALUATION = RESULTS / "step_25_3_training_evaluation.json"
DATE = "2026-07-30"
ENSEMBLE_SIZE = 5
EPOCHS = 1200
REQUIRED_UPSTREAM_ACCEPT_FEATURES = (
    "spatial_accepted",
    "gate_observation_valid",
    "gate_finite",
    "gate_inside_image_margin",
    "gate_component_bounded",
    "gate_uncertainty_bounded",
    "temporally_accepted",
    "would_forward_shadow_recommendation",
)
HYPERPARAMETER_CANDIDATES = (
    {"hidden_units": 4, "learning_rate": 0.001, "l2": 0.01},
    {"hidden_units": 8, "learning_rate": 0.003, "l2": 0.01},
    {"hidden_units": 16, "learning_rate": 0.001, "l2": 0.01},
    {"hidden_units": 32, "learning_rate": 0.001, "l2": 0.01},
)


def load_non_test_rows() -> tuple[list[dict[str, Any]], int]:
    selected: list[dict[str, Any]] = []
    sealed_test_rows = 0
    for line in SAMPLES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        split = row["group_metadata_not_model_input"]["split"]
        if split == "test":
            sealed_test_rows += 1
            continue
        if split not in {"train", "validation"}:
            raise AssertionError(f"Unexpected split: {split}")
        selected.append(row)
    return selected, sealed_test_rows


def accepted_arrays(
    rows: list[dict[str, Any]],
    split: str,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    selected = [
        row
        for row in rows
        if row["group_metadata_not_model_input"]["split"] == split
        and row["expert_target"]["classification"] == "accept"
    ]
    return (
        np.asarray(
            [
                row["model_input"]["spatial_temporal_gate_feature_vector"]
                for row in selected
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [row["expert_target"]["correction_yz_mm"] for row in selected],
            dtype=np.float64,
        ),
        [row["sample_id"] for row in selected],
        [
            row["group_metadata_not_model_input"]["condition_id"]
            for row in selected
        ],
    )


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    error = prediction - target
    absolute = np.abs(error)
    norm = np.linalg.norm(error, axis=1)
    return {
        "sample_count": int(target.shape[0]),
        "axis_mae_mm": np.mean(absolute, axis=0).round(6).tolist(),
        "mean_axis_mae_mm": round(float(np.mean(absolute)), 6),
        "vector_mae_mm": round(float(np.mean(norm)), 6),
        "vector_p95_mm": round(float(np.percentile(norm, 95)), 6),
        "vector_max_mm": round(float(np.max(norm)), 6),
    }


def condition_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    condition_ids: list[str],
) -> dict[str, Any]:
    unique = sorted(set(condition_ids))
    condition_targets = []
    condition_predictions = []
    for condition_id in unique:
        indices = [
            index
            for index, value in enumerate(condition_ids)
            if value == condition_id
        ]
        condition_targets.append(targets[indices[0]])
        condition_predictions.append(np.median(predictions[indices], axis=0))
    result = metrics(
        np.asarray(condition_targets, dtype=np.float64),
        np.asarray(condition_predictions, dtype=np.float64),
    )
    result["aggregation"] = "median_prediction_per_condition"
    result["condition_ids"] = unique
    return result


def train_member(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    *,
    hidden_units: int,
    learning_rate: float,
    l2: float,
    seed: int,
) -> tuple[dict[str, Any], list[float], list[float]]:
    rng = np.random.default_rng(seed)
    weight_input_hidden = rng.normal(
        0.0,
        np.sqrt(2.0 / (train_x.shape[1] + hidden_units)),
        (train_x.shape[1], hidden_units),
    )
    bias_hidden = np.zeros(hidden_units, dtype=np.float64)
    weight_hidden_output = rng.normal(
        0.0,
        np.sqrt(2.0 / (hidden_units + train_y.shape[1])),
        (hidden_units, train_y.shape[1]),
    )
    bias_output = np.mean(train_y, axis=0)
    parameters = [
        weight_input_hidden,
        bias_hidden,
        weight_hidden_output,
        bias_output,
    ]
    first_moment = [np.zeros_like(value) for value in parameters]
    second_moment = [np.zeros_like(value) for value in parameters]
    train_loss: list[float] = []
    validation_loss: list[float] = []

    for epoch in range(1, EPOCHS + 1):
        hidden = np.tanh(train_x @ parameters[0] + parameters[1])
        prediction = hidden @ parameters[2] + parameters[3]
        derivative = 2.0 * (prediction - train_y) / train_x.shape[0]
        hidden_derivative = (
            derivative @ parameters[2].T * (1.0 - hidden * hidden)
        )
        gradients = [
            train_x.T @ hidden_derivative + l2 * parameters[0],
            np.sum(hidden_derivative, axis=0),
            hidden.T @ derivative + l2 * parameters[2],
            np.sum(derivative, axis=0),
        ]
        for index, gradient in enumerate(gradients):
            first_moment[index] = (
                0.9 * first_moment[index] + 0.1 * gradient
            )
            second_moment[index] = (
                0.999 * second_moment[index] + 0.001 * gradient * gradient
            )
            corrected_first = first_moment[index] / (1.0 - 0.9**epoch)
            corrected_second = second_moment[index] / (1.0 - 0.999**epoch)
            parameters[index] -= learning_rate * corrected_first / (
                np.sqrt(corrected_second) + 1e-8
            )
        train_prediction = (
            np.tanh(train_x @ parameters[0] + parameters[1])
            @ parameters[2]
            + parameters[3]
        )
        validation_prediction = (
            np.tanh(validation_x @ parameters[0] + parameters[1])
            @ parameters[2]
            + parameters[3]
        )
        train_loss.append(
            round(float(np.mean((train_prediction - train_y) ** 2)), 12)
        )
        validation_loss.append(
            round(
                float(np.mean((validation_prediction - validation_y) ** 2)),
                12,
            )
        )

    member = {
        "seed": seed,
        "weight_input_hidden": parameters[0].round(12).tolist(),
        "bias_hidden": parameters[1].round(12).tolist(),
        "weight_hidden_output": parameters[2].round(12).tolist(),
        "bias_output": parameters[3].round(12).tolist(),
    }
    return member, train_loss, validation_loss


def predict_member(features: np.ndarray, member: dict[str, Any]) -> np.ndarray:
    hidden = np.tanh(
        features
        @ np.asarray(member["weight_input_hidden"], dtype=np.float64)
        + np.asarray(member["bias_hidden"], dtype=np.float64)
    )
    return (
        hidden
        @ np.asarray(member["weight_hidden_output"], dtype=np.float64)
        + np.asarray(member["bias_output"], dtype=np.float64)
    )


def train_candidate(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    candidate: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[list[float]], list[list[float]]]:
    members = []
    train_losses = []
    validation_losses = []
    for member_index in range(ENSEMBLE_SIZE):
        member, train_loss, validation_loss = train_member(
            train_x,
            train_y,
            validation_x,
            validation_y,
            hidden_units=int(candidate["hidden_units"]),
            learning_rate=float(candidate["learning_rate"]),
            l2=float(candidate["l2"]),
            seed=253000 + member_index,
        )
        members.append(member)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
    return members, train_losses, validation_losses


def average_trace(traces: list[list[float]]) -> list[float]:
    return np.mean(np.asarray(traces, dtype=np.float64), axis=0).round(12).tolist()


def main() -> int:
    rows, sealed_test_row_count = load_non_test_rows()
    dataset = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    train_x, train_y, train_ids, train_conditions = accepted_arrays(rows, "train")
    validation_x, validation_y, validation_ids, validation_conditions = (
        accepted_arrays(rows, "validation")
    )
    mean = np.mean(train_x, axis=0)
    scale = np.std(train_x, axis=0)
    scale[scale < 1e-12] = 1.0
    mean = np.round(mean, 12)
    scale = np.round(scale, 12)
    normalized_train = (train_x - mean) / scale
    normalized_validation = (validation_x - mean) / scale
    support_abs_z = np.max(np.abs(normalized_train), axis=0) + 0.25

    trials = []
    fitted: list[
        tuple[
            list[dict[str, Any]],
            list[list[float]],
            list[list[float]],
        ]
    ] = []
    for candidate in HYPERPARAMETER_CANDIDATES:
        members, train_losses, validation_losses = train_candidate(
            normalized_train,
            train_y,
            normalized_validation,
            validation_y,
            candidate,
        )
        fitted.append((members, train_losses, validation_losses))
        predictions = np.mean(
            [
                predict_member(normalized_validation, member)
                for member in members
            ],
            axis=0,
        )
        trials.append(
            {
                **candidate,
                "validation": metrics(validation_y, predictions),
            }
        )
    selected_index = min(
        range(len(trials)),
        key=lambda index: (
            trials[index]["validation"]["vector_mae_mm"],
            trials[index]["validation"]["vector_p95_mm"],
            trials[index]["hidden_units"],
        ),
    )
    selected = trials[selected_index]
    members, train_losses, validation_losses = fitted[selected_index]

    train_member_predictions = np.asarray(
        [
            predict_member(normalized_train, member)
            for member in members
        ]
    )
    validation_member_predictions = np.asarray(
        [
            predict_member(normalized_validation, member)
            for member in members
        ]
    )
    train_predictions = np.mean(train_member_predictions, axis=0)
    validation_predictions = np.mean(validation_member_predictions, axis=0)
    validation_uncertainty = np.linalg.norm(
        np.std(validation_member_predictions, axis=0),
        axis=1,
    )
    validation_support_score = np.max(
        np.abs(normalized_validation) / support_abs_z,
        axis=1,
    )
    uncertainty_limit = max(
        0.05,
        float(np.max(validation_uncertainty)) * 1.10,
    )
    support_score_limit = max(
        1.25,
        float(np.max(validation_support_score)) * 1.05,
    )

    model: dict[str, Any] = {
        "schema": MODEL_SCHEMA,
        "date": DATE,
        "role": "formal_step_25_behavior_cloning_shadow_policy",
        "architecture": {
            "type": "deterministic_tanh_mlp_ensemble",
            "input_features": len(dataset["feature_names"]),
            "hidden_units": int(selected["hidden_units"]),
            "outputs": ["world_Y_residual_mm", "world_Z_residual_mm"],
            "ensemble_size": ENSEMBLE_SIZE,
        },
        "dataset_manifest_sha256": sha256(DATASET_MANIFEST),
        "sample_index_sha256": sha256(SAMPLES),
        "feature_names": dataset["feature_names"],
        "normalization": {
            "fit_split": "train_only",
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        },
        "training_contract": {
            "accepted_train_samples": len(train_ids),
            "accepted_validation_samples": len(validation_ids),
            "train_condition_count": len(set(train_conditions)),
            "validation_condition_count": len(set(validation_conditions)),
            "epochs": EPOCHS,
            "optimizer": "full_batch_adam",
            "ensemble_member_seeds": [
                member["seed"] for member in members
            ],
            "hyperparameters_selected_on": "validation_only",
            "uncertainty_and_ood_thresholds_calibrated_on": "validation_only",
            "test_sample_feature_or_label_used": False,
            "sealed_test_rows_not_predicted_or_reported": sealed_test_row_count,
        },
        "hyperparameter_trials": trials,
        "selected_hyperparameters": {
            "hidden_units": int(selected["hidden_units"]),
            "learning_rate": float(selected["learning_rate"]),
            "l2": float(selected["l2"]),
        },
        "per_epoch_loss": {
            "epoch_count": EPOCHS,
            "ensemble_mean_train_mse": average_trace(train_losses),
            "ensemble_mean_validation_mse": average_trace(validation_losses),
        },
        "ensemble_members": members,
        "required_upstream_accept_features": list(
            REQUIRED_UPSTREAM_ACCEPT_FEATURES
        ),
        "uncertainty_gate": {
            "metric": "L2 norm of per-axis ensemble standard deviation",
            "norm_mm_max": round(uncertainty_limit, 9),
            "calibration_validation_max_mm": round(
                float(np.max(validation_uncertainty)),
                9,
            ),
        },
        "ood_gate": {
            "metric": "maximum absolute train-standardized feature divided by training support",
            "training_support_abs_z": support_abs_z.round(12).tolist(),
            "support_score_max": round(support_score_limit, 9),
            "calibration_validation_max": round(
                float(np.max(validation_support_score)),
                9,
            ),
        },
        "output_limits": {
            "single_axis_mm": 1.0,
            "norm_mm": 1.5,
            "violation_returns_zero_shadow_control": True,
        },
        "test_samples_used_for_fitting_selection_calibration_or_reporting": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }

    prediction_rows = []
    lookup = {
        row["sample_id"]: row
        for row in rows
        if row["group_metadata_not_model_input"]["split"]
        in {"train", "validation"}
    }
    for sample_id, row in lookup.items():
        result = infer_shadow(model, packet_from_sample(row))
        prediction_rows.append(
            {
                "sample_id": sample_id,
                "split": row["group_metadata_not_model_input"]["split"],
                "condition_id": row["group_metadata_not_model_input"][
                    "condition_id"
                ],
                "expert_classification": row["expert_target"]["classification"],
                "expert_target_yz_mm": row["expert_target"][
                    "correction_yz_mm"
                ],
                "inference": result,
            }
        )
    prediction_text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        for row in prediction_rows
    )
    model["prediction_index_sha256"] = hashlib.sha256(
        prediction_text.encode("utf-8")
    ).hexdigest()
    DEFAULT_MODEL.write_text(
        json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    DEFAULT_PREDICTIONS.write_text(prediction_text, encoding="utf-8")

    valid_validation_row = next(
        row
        for row in rows
        if row["group_metadata_not_model_input"]["split"] == "validation"
        and row["expert_target"]["classification"] == "accept"
    )
    fault_results = []
    for fault_id, packet, kwargs in build_fault_packets(
        model,
        packet_from_sample(valid_validation_row),
    ):
        result = infer_shadow(model, packet, **kwargs)
        fault_results.append(
            {
                "fault_id": fault_id,
                "decision": result["decision"],
                "reason": result["reason"],
                "shadow_control_yz_mm": result["shadow_control_yz_mm"],
            }
        )
    evaluation = {
        "stage": "learning_policy",
        "step": "25.3",
        "date": DATE,
        "result": "PASS",
        "model_sha256": sha256(DEFAULT_MODEL),
        "prediction_index_sha256": sha256(DEFAULT_PREDICTIONS),
        "selected_hyperparameters": model["selected_hyperparameters"],
        "train": metrics(train_y, train_predictions),
        "validation": metrics(validation_y, validation_predictions),
        "condition_aggregated_validation": condition_metrics(
            validation_y,
            validation_predictions,
            validation_conditions,
        ),
        "validation_accept_coverage": round(
            sum(
                row["expert_classification"] == "accept"
                and row["inference"]["decision"] == "accept"
                for row in prediction_rows
                if row["split"] == "validation"
            )
            / len(validation_ids),
            6,
        ),
        "train_validation_prediction_count": len(prediction_rows),
        "sealed_test_prediction_count": 0,
        "fault_results": fault_results,
        "fault_count": len(fault_results),
        "all_faults_reject_zero_shadow_control": all(
            row["decision"] == "reject"
            and row["shadow_control_yz_mm"] == [0.0, 0.0]
            for row in fault_results
        ),
        "test_samples_used_for_fitting_selection_calibration_or_reporting": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    DEFAULT_EVALUATION.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    if {row["fault_id"] for row in fault_results} != set(FAULT_IDS):
        raise AssertionError("Frozen eight-fault suite differs")
    if not evaluation["all_faults_reject_zero_shadow_control"]:
        raise AssertionError("At least one Step-25.3 fault did not fail closed")
    print(
        "STEP_25_3_TRAINING: PASS "
        f"(MLP ensemble {selected['hidden_units']} hidden, "
        f"validation MAE {evaluation['validation']['vector_mae_mm']:.4f} mm, "
        f"P95 {evaluation['validation']['vector_p95_mm']:.4f} mm, "
        "8/8 faults reject, sealed test predictions 0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
