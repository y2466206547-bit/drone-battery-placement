#!/usr/bin/env python3
"""Frozen contract for the single Step-25.5 confirmatory opening."""

from __future__ import annotations

from steps.experiments.step_25_4_sealed_shadow_evaluation import (
    TEST_VECTOR_MAE_MAX_MM,
    TEST_VECTOR_P95_MAX_MM,
    ZERO_BASELINE_RELATIVE_MAE_IMPROVEMENT_MIN,
    condition_aggregated_metrics,
    relative_improvement,
    ridge_prediction,
    vector_metrics,
)


EVALUATION_SCHEMA = "step_25_5_confirmatory_evaluation_v1"
PREDICTION_SCHEMA = "step_25_5_confirmatory_prediction_v1"
EXPECTED_CONDITIONS = 4
EXPECTED_ROWS_PER_CONDITION = 18
EXPECTED_ROWS = EXPECTED_CONDITIONS * EXPECTED_ROWS_PER_CONDITION


__all__ = [
    "EVALUATION_SCHEMA",
    "PREDICTION_SCHEMA",
    "EXPECTED_CONDITIONS",
    "EXPECTED_ROWS_PER_CONDITION",
    "EXPECTED_ROWS",
    "TEST_VECTOR_MAE_MAX_MM",
    "TEST_VECTOR_P95_MAX_MM",
    "ZERO_BASELINE_RELATIVE_MAE_IMPROVEMENT_MIN",
    "condition_aggregated_metrics",
    "relative_improvement",
    "ridge_prediction",
    "vector_metrics",
]
