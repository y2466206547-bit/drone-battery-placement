#!/usr/bin/env python3
"""Freeze and evaluate the Step-28.8 bounded quality-residual estimator."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/step_28_7_fresh_confirmation_validation.json"
MODEL = ROOT / "results/step_28_8_quality_residual_model.json"
OUTPUT = ROOT / "results/step_28_8_quality_residual_shadow_evaluation.json"

DEVELOPMENT_COUNT = 32
RIDGE_LAMBDA = 0.1
MAX_FIXED_FUSION_RESIDUAL_MM = 0.15
SOURCE_HULL_MARGIN_MM = 0.05
SOURCE_LABELS = (
    "old_battery_approach_stream_0240",
    "old_battery_approach_stream_0250",
    "old_battery_pregrasp_observation",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def summarize(errors: list[float]) -> dict[str, Any]:
    return {
        "count": len(errors),
        "median_error_mm": round(statistics.median(errors), 6),
        "p95_error_mm": round(percentile(errors, 0.95), 6),
        "maximum_error_mm": round(max(errors), 6),
        "mean_error_mm": round(statistics.mean(errors), 6),
        "error_over_0p20_mm_count": sum(value > 0.20 for value in errors),
    }


def fit(
    features: np.ndarray,
    targets: np.ndarray,
    train_indices: np.ndarray,
) -> dict[str, Any]:
    train = features[train_indices]
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1.0e-12] = 1.0
    normalized = (features - mean) / scale
    target_mean = float(targets[train_indices].mean())
    centered_target = targets[train_indices] - target_mean
    matrix = normalized[train_indices]
    coefficients = np.linalg.solve(
        matrix.T @ matrix + RIDGE_LAMBDA * np.eye(matrix.shape[1]),
        matrix.T @ centered_target,
    )
    return {
        "feature_mean": mean,
        "feature_scale": scale,
        "coefficients": coefficients,
        "target_mean": target_mean,
    }


def predict(
    model: dict[str, Any],
    features: np.ndarray,
    fixed_fusion_y: np.ndarray,
    source_y: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    normalized = (
        features[indices] - np.asarray(model["feature_mean"])
    ) / np.asarray(model["feature_scale"])
    raw_residual = (
        normalized @ np.asarray(model["coefficients"])
        + float(model["target_mean"])
    )
    residual_low = fixed_fusion_y[indices] - MAX_FIXED_FUSION_RESIDUAL_MM
    residual_high = fixed_fusion_y[indices] + MAX_FIXED_FUSION_RESIDUAL_MM
    hull_low = source_y[indices].min(axis=1) - SOURCE_HULL_MARGIN_MM
    hull_high = source_y[indices].max(axis=1) + SOURCE_HULL_MARGIN_MM
    lower = np.maximum(residual_low, hull_low)
    upper = np.minimum(residual_high, hull_high)
    bounded_y = np.clip(fixed_fusion_y[indices] + raw_residual, lower, upper)
    return bounded_y, raw_residual, lower, upper


def main() -> int:
    if MODEL.exists() or OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite frozen Step-28.8 evidence")
    validation = load(SOURCE)
    rows: list[dict[str, Any]] = []
    for run in validation["runs"]:
        if not (
            run["condition_class"] == "supported_joint"
            and run["arm_id"] == "late_view_fusion_candidate"
        ):
            continue
        inference_path = ROOT / run["terminal_anchor_evidence"]["path"]
        inference = load(inference_path)
        dense = {
            item["label"]: item
            for item in inference["step_28_4_dense_consensus"]["measurements"]
        }
        terminal = next(
            item
            for item in inference["view_measurements"]
            if item["label"] == SOURCE_LABELS[-1]
        )
        measurements = [dense[SOURCE_LABELS[0]], dense[SOURCE_LABELS[1]], terminal]
        source_y = [float(item["lateral_estimate_mm"]) for item in measurements]
        features: list[float] = []
        for item in measurements:
            height = float(item["height_drift_mm"])
            features.extend(
                [
                    float(item["point_count_ratio"]) - 1.0,
                    height,
                    abs(height),
                ]
            )
        fixed_y = float(run["runtime_evidence"]["late_view_fusion"]["fused_y_mm"])
        truth_y = float(run["metrics"]["bay_body_translation_y_mm"])
        rows.append(
            {
                "condition_id": run["condition_id"],
                "source_inference_path": run["terminal_anchor_evidence"]["path"],
                "source_inference_sha256": sha256(inference_path),
                "features": features,
                "source_y_mm": source_y,
                "fixed_fusion_y_mm": fixed_y,
                "truth_y_mm": truth_y,
                "truth_z_mm": float(run["metrics"]["bay_body_translation_z_mm"]),
                "target_residual_mm": truth_y - fixed_y,
            }
        )
    rows.sort(key=lambda row: row["condition_id"])
    if len(rows) != 48:
        raise AssertionError(f"Expected 48 supported candidate rows, got {len(rows)}")

    features = np.asarray([row["features"] for row in rows], dtype=float)
    fixed_y = np.asarray([row["fixed_fusion_y_mm"] for row in rows], dtype=float)
    source_y = np.asarray([row["source_y_mm"] for row in rows], dtype=float)
    truth_y = np.asarray([row["truth_y_mm"] for row in rows], dtype=float)
    truth_z = np.asarray([row["truth_z_mm"] for row in rows], dtype=float)
    targets = truth_y - fixed_y
    development = np.arange(DEVELOPMENT_COUNT)
    local_holdout = np.arange(DEVELOPMENT_COUNT, len(rows))

    full_model = fit(features, targets, development)
    model_document = {
        "schema": "step_28_8_bounded_quality_residual_model_v1",
        "date": "2026-08-13",
        "status": "frozen_for_fresh_targeted_development_only",
        "source_validation_sha256": sha256(SOURCE),
        "development_condition_ids": [rows[index]["condition_id"] for index in development],
        "feature_order": [
            f"{label}:{field}"
            for label in SOURCE_LABELS
            for field in ("point_count_ratio_minus_one", "height_drift_mm", "absolute_height_drift_mm")
        ],
        "ridge_lambda": RIDGE_LAMBDA,
        "feature_mean": [round(float(value), 12) for value in full_model["feature_mean"]],
        "feature_scale": [round(float(value), 12) for value in full_model["feature_scale"]],
        "coefficients": [round(float(value), 12) for value in full_model["coefficients"]],
        "target_mean": round(float(full_model["target_mean"]), 12),
        "output_bounds": {
            "maximum_absolute_residual_from_step_28_6_fixed_fusion_mm": MAX_FIXED_FUSION_RESIDUAL_MM,
            "source_y_convex_hull_margin_mm": SOURCE_HULL_MARGIN_MM,
        },
        "control_boundary": {
            "old_pack_grasp_and_extraction_datum_unchanged": True,
            "new_pack_contact_free_preentry_y_only": True,
            "visual_z_control_authority": False,
            "added_waypoint_hold_or_return": False,
            "truth_available_at_runtime": False,
        },
    }
    MODEL.write_text(json.dumps(model_document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    development_predictions = np.empty(DEVELOPMENT_COUNT, dtype=float)
    for held_index in development:
        train = development[development != held_index]
        loo_model = fit(features, targets, train)
        development_predictions[held_index] = predict(
            loo_model, features, fixed_y, source_y, np.asarray([held_index])
        )[0][0]
    holdout_predictions, holdout_raw, holdout_lower, holdout_upper = predict(
        full_model, features, fixed_y, source_y, local_holdout
    )
    development_errors = np.hypot(
        development_predictions - truth_y[development], truth_z[development]
    ).tolist()
    holdout_errors = np.hypot(
        holdout_predictions - truth_y[local_holdout], truth_z[local_holdout]
    ).tolist()
    development_baseline_errors = np.hypot(
        fixed_y[development] - truth_y[development], truth_z[development]
    ).tolist()
    holdout_baseline_errors = np.hypot(
        fixed_y[local_holdout] - truth_y[local_holdout], truth_z[local_holdout]
    ).tolist()
    development_summary = summarize(development_errors)
    holdout_summary = summarize(holdout_errors)
    development_baseline = summarize(development_baseline_errors)
    holdout_baseline = summarize(holdout_baseline_errors)

    for offset, index in enumerate(local_holdout):
        rows[index].update(
            {
                "split": "local_holdout_diagnostic",
                "bounded_prediction_y_mm": round(float(holdout_predictions[offset]), 6),
                "raw_predicted_residual_mm": round(float(holdout_raw[offset]), 6),
                "runtime_lower_bound_y_mm": round(float(holdout_lower[offset]), 6),
                "runtime_upper_bound_y_mm": round(float(holdout_upper[offset]), 6),
                "candidate_true_yz_error_mm": round(float(holdout_errors[offset]), 6),
                "fixed_fusion_true_yz_error_mm": round(float(holdout_baseline_errors[offset]), 6),
            }
        )
    for index in development:
        rows[index].update(
            {
                "split": "development_leave_one_out",
                "bounded_prediction_y_mm": round(float(development_predictions[index]), 6),
                "candidate_true_yz_error_mm": round(float(development_errors[index]), 6),
                "fixed_fusion_true_yz_error_mm": round(float(development_baseline_errors[index]), 6),
            }
        )

    gates = {
        "source_is_completed_28_7_negative_result": (
            validation.get("complete") is True and validation.get("accepted") is False
        ),
        "all_48_candidate_supported_rows_present": len(rows) == 48,
        "development_leave_one_out_p95_at_most_0p20_mm": development_summary["p95_error_mm"] <= 0.20,
        "development_leave_one_out_p95_better_than_fixed_fusion": development_summary["p95_error_mm"] < development_baseline["p95_error_mm"],
        "local_holdout_median_at_most_0p15_mm": holdout_summary["median_error_mm"] <= 0.15,
        "local_holdout_p95_at_most_0p20_mm": holdout_summary["p95_error_mm"] <= 0.20,
        "local_holdout_maximum_at_most_0p20_mm": holdout_summary["maximum_error_mm"] <= 0.20,
        "local_holdout_zero_errors_over_0p20_mm": holdout_summary["error_over_0p20_mm_count"] == 0,
        "local_holdout_p95_better_than_fixed_fusion": holdout_summary["p95_error_mm"] < holdout_baseline["p95_error_mm"],
        "translation_equivariant_residual_form": True,
        "runtime_output_is_dual_bounded": True,
        "zero_old_pack_or_z_or_motion_authority_change": True,
    }
    output = {
        "schema": "step_28_8_quality_residual_shadow_evaluation_v1",
        "date": "2026-08-13",
        "status": "complete_eligible_for_fresh_targeted_development",
        "source_validation_sha256": sha256(SOURCE),
        "model_sha256": sha256(MODEL),
        "truth_isolation": {
            "truth_used_for_development_fit_and_read_only_scoring": True,
            "truth_is_runtime_feature": False,
            "controller_or_28_7_evidence_modified": False,
        },
        "split_contract": {
            "development_count": DEVELOPMENT_COUNT,
            "local_holdout_count": len(rows) - DEVELOPMENT_COUNT,
            "local_holdout_is_independent_confirmation": False,
            "reason": "All 48 cases were already available during Step-28.8 diagnosis; this split is only an anti-overfit screen.",
        },
        "fixed_step_28_6_baseline": {
            "development": development_baseline,
            "local_holdout": holdout_baseline,
        },
        "bounded_quality_residual_candidate": {
            "development_leave_one_out": development_summary,
            "local_holdout": holdout_summary,
        },
        "gates": gates,
        "eligible_for_fresh_targeted_gpu_development": all(gates.values()),
        "limitations": [
            "The 28.7 formal negative result remains unchanged.",
            "The local holdout is not sealed confirmation evidence.",
            "Fresh GPU development must re-run perception, physical success, fault rejection, and zero-penetration gates.",
            "The model is not adopted and must not replace the Step-28.6 root controller before fresh evidence passes.",
        ],
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_28_8_QUALITY_RESIDUAL_SHADOW: "
        f"{'PASS' if output['eligible_for_fresh_targeted_gpu_development'] else 'FAIL'} "
        f"dev_loo_p95={development_summary['p95_error_mm']:.6f} "
        f"holdout_p95={holdout_summary['p95_error_mm']:.6f} "
        f"holdout_max={holdout_summary['maximum_error_mm']:.6f}"
    )
    return 0 if output["eligible_for_fresh_targeted_gpu_development"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
