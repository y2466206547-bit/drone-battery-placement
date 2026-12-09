#!/usr/bin/env python3
"""Step-25.3 formal behavior-cloning shadow inference and fail-closed gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


MODEL_SCHEMA = "step_25_3_mlp_ensemble_behavior_cloning_v1"
INFERENCE_SCHEMA = "step_25_3_shadow_inference_v1"
FAULT_IDS = (
    "missing_rgb",
    "missing_depth",
    "corrupt_shape_or_dtype",
    "nonfinite_feature",
    "out_of_order_or_replayed_sequence",
    "future_timestamp",
    "output_limit_violation",
    "ood_feature_vector",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != MODEL_SCHEMA:
        raise ValueError(f"Unexpected model schema: {value.get('schema')!r}")
    return value


def packet_from_sample(row: dict[str, Any]) -> dict[str, Any]:
    model_input = row["model_input"]
    return {
        "feature_vector": model_input["spatial_temporal_gate_feature_vector"],
        "sequence_id": model_input["sequence_id"],
        "observation_age_ms": model_input["observation_age_ms"],
        "rgb_available_and_hash_valid": True,
        "depth_available_and_hash_valid": True,
        "asset_shape_and_dtype_valid": True,
    }


def _member_prediction(
    normalized: np.ndarray,
    member: dict[str, Any],
) -> np.ndarray:
    weight_input_hidden = np.asarray(
        member["weight_input_hidden"],
        dtype=np.float64,
    )
    bias_hidden = np.asarray(member["bias_hidden"], dtype=np.float64)
    weight_hidden_output = np.asarray(
        member["weight_hidden_output"],
        dtype=np.float64,
    )
    bias_output = np.asarray(member["bias_output"], dtype=np.float64)
    hidden = np.tanh(normalized @ weight_input_hidden + bias_hidden)
    return hidden @ weight_hidden_output + bias_output


def ensemble_prediction(
    model: dict[str, Any],
    feature_vector: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    mean = np.asarray(model["normalization"]["mean"], dtype=np.float64)
    scale = np.asarray(model["normalization"]["scale"], dtype=np.float64)
    support_abs_z = np.asarray(
        model["ood_gate"]["training_support_abs_z"],
        dtype=np.float64,
    )
    normalized = (feature_vector - mean) / scale
    predictions = np.asarray(
        [
            _member_prediction(normalized, member)
            for member in model["ensemble_members"]
        ],
        dtype=np.float64,
    )
    prediction_mean = np.mean(predictions, axis=0)
    prediction_std = np.std(predictions, axis=0)
    uncertainty_norm = float(np.linalg.norm(prediction_std))
    support_score = float(
        np.max(np.abs(normalized) / np.maximum(support_abs_z, 1e-12))
    )
    return prediction_mean, prediction_std, uncertainty_norm, support_score


def reject_result(
    reason: str,
    *,
    candidate_prediction: np.ndarray | None = None,
    prediction_std: np.ndarray | None = None,
    uncertainty_norm: float | None = None,
    ood_support_score: float | None = None,
) -> dict[str, Any]:
    return {
        "schema": INFERENCE_SCHEMA,
        "decision": "reject",
        "reason": reason,
        "candidate_prediction_yz_mm": (
            None
            if candidate_prediction is None
            else np.asarray(candidate_prediction, dtype=np.float64)
            .round(9)
            .tolist()
        ),
        "ensemble_std_yz_mm": (
            None
            if prediction_std is None
            else np.asarray(prediction_std, dtype=np.float64).round(9).tolist()
        ),
        "uncertainty_norm_mm": (
            None if uncertainty_norm is None else round(uncertainty_norm, 9)
        ),
        "ood_support_score": (
            None if ood_support_score is None else round(ood_support_score, 9)
        ),
        "shadow_control_yz_mm": [0.0, 0.0],
        "learned_output_controls_robot": False,
    }


def infer_shadow(
    model: dict[str, Any],
    packet: dict[str, Any],
    *,
    last_sequence_id: int | None = None,
    forced_raw_prediction_yz_mm: list[float] | None = None,
) -> dict[str, Any]:
    """Predict a local residual while keeping the robot command identically zero."""

    if not packet.get("rgb_available_and_hash_valid", False):
        return reject_result("missing_or_hash_invalid_rgb")
    if not packet.get("depth_available_and_hash_valid", False):
        return reject_result("missing_or_hash_invalid_depth")
    if not packet.get("asset_shape_and_dtype_valid", False):
        return reject_result("corrupt_shape_or_dtype")

    feature_vector = np.asarray(packet.get("feature_vector", []), dtype=np.float64)
    if feature_vector.shape != (len(model["feature_names"]),):
        return reject_result("feature_shape_mismatch")
    if not np.all(np.isfinite(feature_vector)):
        return reject_result("nonfinite_feature")

    sequence_id = int(packet.get("sequence_id", -1))
    if last_sequence_id is not None and sequence_id <= last_sequence_id:
        return reject_result("out_of_order_or_replayed_sequence")
    observation_age_ms = float(packet.get("observation_age_ms", np.nan))
    if not np.isfinite(observation_age_ms):
        return reject_result("nonfinite_observation_age")
    if observation_age_ms < 0.0:
        return reject_result("future_timestamp")

    feature_index = {
        name: index for index, name in enumerate(model["feature_names"])
    }
    for name in model["required_upstream_accept_features"]:
        if feature_vector[feature_index[name]] < 0.5:
            return reject_result(f"upstream_gate_reject:{name}")

    (
        prediction_mean,
        prediction_std,
        uncertainty_norm,
        support_score,
    ) = ensemble_prediction(model, feature_vector)
    if forced_raw_prediction_yz_mm is not None:
        prediction_mean = np.asarray(
            forced_raw_prediction_yz_mm,
            dtype=np.float64,
        )
    if support_score > model["ood_gate"]["support_score_max"]:
        return reject_result(
            "ood_support",
            candidate_prediction=prediction_mean,
            prediction_std=prediction_std,
            uncertainty_norm=uncertainty_norm,
            ood_support_score=support_score,
        )
    if uncertainty_norm > model["uncertainty_gate"]["norm_mm_max"]:
        return reject_result(
            "uncertainty_exceeds_limit",
            candidate_prediction=prediction_mean,
            prediction_std=prediction_std,
            uncertainty_norm=uncertainty_norm,
            ood_support_score=support_score,
        )
    if not np.all(np.isfinite(prediction_mean)):
        return reject_result("nonfinite_prediction")

    single_axis_limit = float(model["output_limits"]["single_axis_mm"])
    norm_limit = float(model["output_limits"]["norm_mm"])
    if np.max(np.abs(prediction_mean)) > single_axis_limit:
        return reject_result(
            "single_axis_output_limit",
            candidate_prediction=prediction_mean,
            prediction_std=prediction_std,
            uncertainty_norm=uncertainty_norm,
            ood_support_score=support_score,
        )
    if np.linalg.norm(prediction_mean) > norm_limit:
        return reject_result(
            "output_norm_limit",
            candidate_prediction=prediction_mean,
            prediction_std=prediction_std,
            uncertainty_norm=uncertainty_norm,
            ood_support_score=support_score,
        )

    return {
        "schema": INFERENCE_SCHEMA,
        "decision": "accept",
        "reason": "all_behavior_cloning_shadow_gates_pass",
        "candidate_prediction_yz_mm": prediction_mean.round(9).tolist(),
        "ensemble_std_yz_mm": prediction_std.round(9).tolist(),
        "uncertainty_norm_mm": round(uncertainty_norm, 9),
        "ood_support_score": round(support_score, 9),
        "shadow_control_yz_mm": [0.0, 0.0],
        "learned_output_controls_robot": False,
    }


def build_fault_packets(
    model: dict[str, Any],
    valid_packet: dict[str, Any],
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Create the eight frozen offline faults without touching sealed test data."""

    feature = np.asarray(valid_packet["feature_vector"], dtype=np.float64)
    mean = np.asarray(model["normalization"]["mean"], dtype=np.float64)
    scale = np.asarray(model["normalization"]["scale"], dtype=np.float64)
    cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    packet = dict(valid_packet)
    packet["rgb_available_and_hash_valid"] = False
    cases.append(("missing_rgb", packet, {}))

    packet = dict(valid_packet)
    packet["depth_available_and_hash_valid"] = False
    cases.append(("missing_depth", packet, {}))

    packet = dict(valid_packet)
    packet["asset_shape_and_dtype_valid"] = False
    cases.append(("corrupt_shape_or_dtype", packet, {}))

    packet = dict(valid_packet)
    nonfinite = feature.copy()
    nonfinite[0] = np.nan
    packet["feature_vector"] = nonfinite.tolist()
    cases.append(("nonfinite_feature", packet, {}))

    cases.append(
        (
            "out_of_order_or_replayed_sequence",
            dict(valid_packet),
            {"last_sequence_id": int(valid_packet["sequence_id"])},
        )
    )

    packet = dict(valid_packet)
    packet["observation_age_ms"] = -1.0
    cases.append(("future_timestamp", packet, {}))

    cases.append(
        (
            "output_limit_violation",
            dict(valid_packet),
            {"forced_raw_prediction_yz_mm": [1.2, 1.2]},
        )
    )

    packet = dict(valid_packet)
    packet["feature_vector"] = (mean + 50.0 * scale).tolist()
    cases.append(("ood_feature_vector", packet, {}))
    return cases
