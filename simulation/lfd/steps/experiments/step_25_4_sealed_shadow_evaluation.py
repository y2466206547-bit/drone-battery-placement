#!/usr/bin/env python3
"""Frozen Step-25.4 sealed-test metrics and acceptance contract."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


EVALUATION_SCHEMA = "step_25_4_sealed_shadow_evaluation_v1"
PREDICTION_SCHEMA = "step_25_4_sealed_shadow_prediction_v1"
TEST_VECTOR_MAE_MAX_MM = 0.20
TEST_VECTOR_P95_MAX_MM = 0.40
ZERO_BASELINE_RELATIVE_MAE_IMPROVEMENT_MIN = 0.50


def vector_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    error = predictions - targets
    norm = np.linalg.norm(error, axis=1)
    return {
        "sample_count": int(targets.shape[0]),
        "axis_mae_mm": np.mean(np.abs(error), axis=0).round(6).tolist(),
        "vector_mae_mm": round(float(np.mean(norm)), 6),
        "vector_p95_mm": round(float(np.percentile(norm, 95)), 6),
        "vector_max_mm": round(float(np.max(norm)), 6),
    }


def condition_aggregated_metrics(
    condition_ids: list[str],
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    grouped_targets: dict[str, list[np.ndarray]] = defaultdict(list)
    grouped_predictions: dict[str, list[np.ndarray]] = defaultdict(list)
    for condition_id, target, prediction in zip(
        condition_ids,
        targets,
        predictions,
        strict=True,
    ):
        grouped_targets[condition_id].append(target)
        grouped_predictions[condition_id].append(prediction)
    ordered = sorted(grouped_targets)
    aggregate_target = np.asarray(
        [np.median(grouped_targets[key], axis=0) for key in ordered],
        dtype=np.float64,
    )
    aggregate_prediction = np.asarray(
        [np.median(grouped_predictions[key], axis=0) for key in ordered],
        dtype=np.float64,
    )
    result = vector_metrics(aggregate_target, aggregate_prediction)
    result.update(
        {
            "aggregation": "median_target_and_prediction_per_condition",
            "condition_ids": ordered,
        }
    )
    return result


def ridge_prediction(model: dict[str, Any], feature_vector: list[float]) -> np.ndarray:
    feature = np.asarray(feature_vector, dtype=np.float64)
    mean = np.asarray(model["normalization_mean"], dtype=np.float64)
    scale = np.asarray(model["normalization_scale"], dtype=np.float64)
    weights = np.asarray(
        model["weights_intercept_then_features"],
        dtype=np.float64,
    )
    design = np.concatenate(([1.0], (feature - mean) / scale))
    return design @ weights


def relative_improvement(reference_mae: float, candidate_mae: float) -> float:
    return round((reference_mae - candidate_mae) / reference_mae, 6)
