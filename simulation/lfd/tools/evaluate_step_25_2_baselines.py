#!/usr/bin/env python3
"""Independently recompute and audit the Step-25.2 baseline results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
DATASET_MANIFEST = RESULTS / "step_25_2_dataset_manifest.json"
MODEL = RESULTS / "step_25_2_ridge_baseline_model.json"
BASELINE_EVALUATION = RESULTS / "step_25_2_baseline_evaluation.json"
PREDICTIONS = RESULTS / "step_25_2_baseline_predictions.jsonl"
DEFAULT_OUTPUT = RESULTS / "step_25_2_baseline_independent_evaluation.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain a JSON object")
    return value


def load_samples() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def arrays(
    rows: list[dict[str, Any]],
    split: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    selected = [
        row
        for row in rows
        if row["group_metadata_not_model_input"]["split"] == split
        and row["expert_target"]["classification"] == "accept"
    ]
    return (
        np.asarray(
            [
                row["model_input"][
                    "spatial_temporal_gate_feature_vector"
                ]
                for row in selected
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [row["expert_target"]["correction_yz_mm"] for row in selected],
            dtype=np.float64,
        ),
        [row["sample_id"] for row in selected],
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


def condition_aggregated_metrics(
    rows: list[dict[str, Any]],
    split: str,
    prediction: np.ndarray,
) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if row["group_metadata_not_model_input"]["split"] == split
        and row["expert_target"]["classification"] == "accept"
    ]
    condition_ids = sorted(
        {
            row["group_metadata_not_model_input"]["condition_id"]
            for row in selected
        }
    )
    targets: list[list[float]] = []
    predictions: list[np.ndarray] = []
    for condition_id in condition_ids:
        indices = [
            index
            for index, row in enumerate(selected)
            if row["group_metadata_not_model_input"]["condition_id"]
            == condition_id
        ]
        targets.append(
            selected[indices[0]]["expert_target"]["correction_yz_mm"]
        )
        predictions.append(np.median(prediction[indices], axis=0))
    result = metrics(
        np.asarray(targets, dtype=np.float64),
        np.asarray(predictions, dtype=np.float64),
    )
    result["aggregation"] = "median_prediction_per_condition"
    result["condition_ids"] = condition_ids
    return result


def ridge_fit(
    features: np.ndarray,
    target: np.ndarray,
    regularization: float,
) -> np.ndarray:
    design = np.column_stack([np.ones(features.shape[0]), features])
    penalty = np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    return np.linalg.solve(
        design.T @ design + regularization * penalty,
        design.T @ target,
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checks: list[str] = []

    def require(condition: bool, name: str) -> None:
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    rows = load_samples()
    dataset = load_json(DATASET_MANIFEST)
    model = load_json(MODEL)
    reported = load_json(BASELINE_EVALUATION)
    prediction_rows = [
        json.loads(line)
        for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(len(rows) == 360, "sample_count_360")
    require(
        model["schema"] == "step_25_2_ridge_baseline_v1",
        "model_schema",
    )
    require(
        model["role"] == "simple_supervised_baseline_not_formal_lfd_policy",
        "baseline_role",
    )
    require(
        model["dataset_manifest_sha256"] == sha256(DATASET_MANIFEST),
        "dataset_manifest_hash",
    )
    require(
        model["sample_index_sha256"] == sha256(SAMPLES),
        "sample_index_hash",
    )
    require(
        model["prediction_index_sha256"] == sha256(PREDICTIONS)
        and reported["prediction_index_sha256"] == sha256(PREDICTIONS),
        "prediction_index_hash",
    )
    require(
        model["feature_names"] == dataset["feature_names"],
        "feature_names_match",
    )
    require(
        model["normalization_fit_split"] == "train_only",
        "normalization_train_only",
    )
    require(
        model["regularization_selected_on"] == "validation_only",
        "selection_validation_only",
    )
    require(
        not model["test_samples_used_for_fitting_or_selection"],
        "test_not_used_by_model",
    )
    require(
        not model["learned_output_controls_robot"],
        "baseline_no_robot_control",
    )
    require(reported["result"] == "PASS", "reported_baseline_pass")
    require(
        not reported["test_samples_used_for_fitting_or_selection"],
        "reported_test_not_used",
    )
    require(
        not reported["formal_lfd_model_trained"],
        "formal_lfd_not_trained",
    )
    require(
        reported["baseline_fit_scope"] == "accepted_samples_only",
        "baseline_uses_only_accepted_samples",
    )
    require(
        not reported["learned_output_controls_robot"],
        "reported_no_robot_control",
    )
    require(not reported["video_created"], "no_video")
    require(
        len(prediction_rows)
        == sum(reported["dataset_sample_counts"].values()),
        "prediction_row_count",
    )
    require(
        len({row["sample_id"] for row in prediction_rows})
        == len(prediction_rows),
        "prediction_sample_ids_unique",
    )
    require(
        all(not row["learned_output_controls_robot"] for row in prediction_rows),
        "all_predictions_shadow_only",
    )
    mean = np.asarray(model["normalization_mean"], dtype=np.float64)
    scale = np.asarray(model["normalization_scale"], dtype=np.float64)
    weights = np.asarray(
        model["weights_intercept_then_features"],
        dtype=np.float64,
    )
    require(mean.shape == (len(dataset["feature_names"]),), "mean_shape")
    require(scale.shape == mean.shape, "scale_shape")
    require(weights.shape == (len(mean) + 1, 2), "weight_shape")
    require(np.all(np.isfinite(mean)), "mean_finite")
    require(np.all(np.isfinite(scale)) and np.all(scale > 0), "scale_valid")
    require(np.all(np.isfinite(weights)), "weights_finite")
    train_features, train_target, _ = arrays(rows, "train")
    validation_features, validation_target, _ = arrays(rows, "validation")
    normalized_train = (train_features - mean) / scale
    normalized_validation = (validation_features - mean) / scale
    for trial in reported["ridge_validation_trials"]:
        trial_weights = ridge_fit(
            normalized_train,
            train_target,
            float(trial["regularization"]),
        )
        trial_prediction = (
            np.column_stack(
                [
                    np.ones(normalized_validation.shape[0]),
                    normalized_validation,
                ]
            )
            @ trial_weights
        )
        require(
            metrics(validation_target, trial_prediction)
            == trial["validation"],
            f"validation_trial_{trial['regularization']}_recomputed",
        )
    recomputed: dict[str, dict[str, Any]] = {}
    all_ridge_predictions: list[np.ndarray] = []
    for split in ("train", "validation", "test"):
        expected_count = int(reported["dataset_sample_counts"][split])
        features, target, ids = arrays(rows, split)
        require(
            features.shape == (expected_count, len(mean)),
            f"{split}_feature_shape",
        )
        require(target.shape == (expected_count, 2), f"{split}_target_shape")
        normalized = (features - mean) / scale
        prediction = (
            np.column_stack([np.ones(expected_count), normalized]) @ weights
        )
        all_ridge_predictions.append(prediction)
        indexed = [
            row for row in prediction_rows if row["split"] == split
        ]
        require(
            [row["sample_id"] for row in indexed] == ids,
            f"{split}_prediction_ids",
        )
        require(
            np.allclose(
                np.asarray(
                    [row["expert_target_yz_mm"] for row in indexed],
                    dtype=np.float64,
                ),
                target,
                atol=6e-9,
                rtol=0.0,
            ),
            f"{split}_prediction_targets",
        )
        require(
            np.allclose(
                np.asarray(
                    [row["ridge_prediction_yz_mm"] for row in indexed],
                    dtype=np.float64,
                ),
                prediction,
                atol=6e-9,
                rtol=0.0,
            ),
            f"{split}_prediction_values",
        )
        zero_result = metrics(target, np.zeros_like(target))
        ridge_result = metrics(target, prediction)
        require(
            zero_result == reported["zero_baseline"][split],
            f"{split}_zero_metrics_recomputed",
        )
        require(
            ridge_result == reported["ridge_baseline"][split],
            f"{split}_ridge_metrics_recomputed",
        )
        require(
            condition_aggregated_metrics(
                rows,
                split,
                np.zeros_like(target),
            )
            == reported["condition_aggregated"]["zero_baseline"][split],
            f"{split}_zero_condition_metrics_recomputed",
        )
        require(
            condition_aggregated_metrics(rows, split, prediction)
            == reported["condition_aggregated"]["ridge_baseline"][split],
            f"{split}_ridge_condition_metrics_recomputed",
        )
        recomputed[split] = {
            "zero": zero_result,
            "ridge": ridge_result,
        }
        if split == "train":
            require(
                hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
                == model["train_sample_ids_sha256"],
                "train_ids_hash",
            )
        elif split == "validation":
            require(
                hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
                == model["validation_sample_ids_sha256"],
                "validation_ids_hash",
            )
        else:
            require(
                hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
                == reported["test_sample_ids_sha256"],
                "test_ids_hash",
            )
    selected_trial = min(
        reported["ridge_validation_trials"],
        key=lambda row: (
            row["validation"]["vector_mae_mm"],
            row["regularization"],
        ),
    )
    require(
        float(selected_trial["regularization"])
        == float(model["regularization"]),
        "regularization_is_validation_minimum",
    )
    combined_prediction = np.vstack(all_ridge_predictions)
    limit_audit = reported["ridge_raw_output_limit_audit"]
    require(
        int(
            sum(
                np.any(np.abs(prediction) > 1.0)
                or np.linalg.norm(prediction) > 1.5
                for prediction in combined_prediction
            )
        )
        == limit_audit["violation_count"],
        "ridge_output_limit_violations_recomputed",
    )
    require(
        round(float(np.max(np.abs(combined_prediction))), 6)
        == limit_audit["maximum_axis_abs_mm"],
        "ridge_maximum_axis_recomputed",
    )
    require(
        round(
            float(
                np.max(np.linalg.norm(combined_prediction, axis=1))
            ),
            6,
        )
        == limit_audit["maximum_norm_mm"],
        "ridge_maximum_norm_recomputed",
    )
    payload = {
        "stage": "learning_data",
        "step": "25.2",
        "date": "2026-07-30",
        "result": "PASS",
        "check_count": len(checks),
        "checks": checks,
        "recomputed": recomputed,
        "test_excluded_from_fitting_and_selection": True,
        "formal_lfd_model_trained": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    write_json(args.output, payload)
    print(
        "STEP_25_2_BASELINE_EVALUATION: PASS "
        f"({len(checks)} checks, accepted train/validation/test "
        f"{reported['dataset_sample_counts']['train']}/"
        f"{reported['dataset_sample_counts']['validation']}/"
        f"{reported['dataset_sample_counts']['test']}, "
        "test excluded from fitting and selection)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
