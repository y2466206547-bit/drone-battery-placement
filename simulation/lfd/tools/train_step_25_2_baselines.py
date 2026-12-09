#!/usr/bin/env python3
"""Train and evaluate Step-25.2 zero and ridge-regression baselines."""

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
DEFAULT_MODEL = RESULTS / "step_25_2_ridge_baseline_model.json"
DEFAULT_EVALUATION = RESULTS / "step_25_2_baseline_evaluation.json"
DEFAULT_PREDICTIONS = RESULTS / "step_25_2_baseline_predictions.jsonl"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_samples() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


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
    features = np.asarray(
        [
            row["model_input"]["spatial_temporal_gate_feature_vector"]
            for row in selected
        ],
        dtype=np.float64,
    )
    targets = np.asarray(
        [row["expert_target"]["correction_yz_mm"] for row in selected],
        dtype=np.float64,
    )
    return features, targets, [row["sample_id"] for row in selected]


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
    target_rows: list[list[float]] = []
    prediction_rows: list[np.ndarray] = []
    for condition_id in condition_ids:
        indices = [
            index
            for index, row in enumerate(selected)
            if row["group_metadata_not_model_input"]["condition_id"]
            == condition_id
        ]
        target_rows.append(
            selected[indices[0]]["expert_target"]["correction_yz_mm"]
        )
        prediction_rows.append(np.median(prediction[indices], axis=0))
    result = metrics(
        np.asarray(target_rows, dtype=np.float64),
        np.asarray(prediction_rows, dtype=np.float64),
    )
    result["aggregation"] = "median_prediction_per_condition"
    result["condition_ids"] = condition_ids
    return result


def ridge_fit(
    train_x: np.ndarray,
    train_y: np.ndarray,
    regularization: float,
) -> np.ndarray:
    design = np.column_stack([np.ones(train_x.shape[0]), train_x])
    penalty = np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    return np.linalg.solve(
        design.T @ design + regularization * penalty,
        design.T @ train_y,
    )


def ridge_predict(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(features.shape[0]), features]) @ weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--evaluation-output",
        type=Path,
        default=DEFAULT_EVALUATION,
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=DEFAULT_PREDICTIONS,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_samples()
    dataset = json.loads(DATASET_MANIFEST.read_text(encoding="utf-8"))
    train_x, train_y, train_ids = arrays(rows, "train")
    validation_x, validation_y, validation_ids = arrays(rows, "validation")
    test_x, test_y, test_ids = arrays(rows, "test")
    mean = np.mean(train_x, axis=0)
    scale = np.std(train_x, axis=0)
    scale[scale < 1e-12] = 1.0
    mean = np.round(mean, 12)
    scale = np.round(scale, 12)
    normalized_train = (train_x - mean) / scale
    normalized_validation = (validation_x - mean) / scale
    normalized_test = (test_x - mean) / scale
    candidates = [1e-6, 1e-4, 1e-2, 1.0, 100.0]
    trials: list[dict[str, Any]] = []
    fitted: dict[float, np.ndarray] = {}
    for regularization in candidates:
        weights = ridge_fit(
            normalized_train,
            train_y,
            regularization,
        )
        fitted[regularization] = weights
        validation_metrics = metrics(
            validation_y,
            ridge_predict(normalized_validation, weights),
        )
        trials.append(
            {
                "regularization": regularization,
                "validation": validation_metrics,
            }
        )
    selected = min(
        trials,
        key=lambda row: (
            row["validation"]["vector_mae_mm"],
            row["regularization"],
        ),
    )
    selected_regularization = float(selected["regularization"])
    weights = np.round(fitted[selected_regularization], 12)
    zero_predictions = {
        "train": np.zeros_like(train_y),
        "validation": np.zeros_like(validation_y),
        "test": np.zeros_like(test_y),
    }
    ridge_predictions = {
        "train": ridge_predict(normalized_train, weights),
        "validation": ridge_predict(normalized_validation, weights),
        "test": ridge_predict(normalized_test, weights),
    }
    prediction_rows: list[dict[str, Any]] = []
    for split, ids, target, zero_prediction, ridge_prediction in (
        (
            "train",
            train_ids,
            train_y,
            zero_predictions["train"],
            ridge_predictions["train"],
        ),
        (
            "validation",
            validation_ids,
            validation_y,
            zero_predictions["validation"],
            ridge_predictions["validation"],
        ),
        (
            "test",
            test_ids,
            test_y,
            zero_predictions["test"],
            ridge_predictions["test"],
        ),
    ):
        for index, identifier in enumerate(ids):
            prediction_rows.append(
                {
                    "sample_id": identifier,
                    "split": split,
                    "expert_target_yz_mm": target[index].round(8).tolist(),
                    "zero_prediction_yz_mm": zero_prediction[
                        index
                    ].round(8).tolist(),
                    "ridge_prediction_yz_mm": ridge_prediction[
                        index
                    ].round(8).tolist(),
                    "learned_output_controls_robot": False,
                }
            )
    args.predictions_output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in prediction_rows
        ),
        encoding="utf-8",
    )
    model = {
        "schema": "step_25_2_ridge_baseline_v1",
        "date": "2026-07-30",
        "role": "simple_supervised_baseline_not_formal_lfd_policy",
        "dataset_manifest_sha256": sha256(DATASET_MANIFEST),
        "sample_index_sha256": sha256(SAMPLES),
        "prediction_index_sha256": sha256(args.predictions_output),
        "feature_names": dataset["feature_names"],
        "normalization_fit_split": "train_only",
        "normalization_mean": mean.round(12).tolist(),
        "normalization_scale": scale.round(12).tolist(),
        "regularization_selected_on": "validation_only",
        "regularization": selected_regularization,
        "weights_intercept_then_features": weights.round(12).tolist(),
        "train_sample_ids_sha256": hashlib.sha256(
            "\n".join(train_ids).encode("utf-8")
        ).hexdigest(),
        "validation_sample_ids_sha256": hashlib.sha256(
            "\n".join(validation_ids).encode("utf-8")
        ).hexdigest(),
        "test_samples_used_for_fitting_or_selection": False,
        "learned_output_controls_robot": False,
    }
    write_json(args.model_output, model)
    evaluation = {
        "stage": "learning_data",
        "step": "25.2",
        "date": "2026-07-30",
        "result": "PASS",
        "dataset_sample_counts": {
            "train": int(train_y.shape[0]),
            "validation": int(validation_y.shape[0]),
            "test": int(test_y.shape[0]),
        },
        "prediction_index_path": args.predictions_output.relative_to(
            ROOT
        ).as_posix(),
        "prediction_index_sha256": sha256(args.predictions_output),
        "baseline_fit_scope": "accepted_samples_only",
        "zero_baseline": {
            "train": metrics(train_y, zero_predictions["train"]),
            "validation": metrics(
                validation_y,
                zero_predictions["validation"],
            ),
            "test": metrics(test_y, zero_predictions["test"]),
        },
        "ridge_validation_trials": trials,
        "ridge_baseline": {
            "selected_regularization": selected_regularization,
            "train": metrics(train_y, ridge_predictions["train"]),
            "validation": metrics(
                validation_y,
                ridge_predictions["validation"],
            ),
            "test": metrics(test_y, ridge_predictions["test"]),
        },
        "condition_aggregated": {
            "zero_baseline": {
                "train": condition_aggregated_metrics(
                    rows,
                    "train",
                    zero_predictions["train"],
                ),
                "validation": condition_aggregated_metrics(
                    rows,
                    "validation",
                    zero_predictions["validation"],
                ),
                "test": condition_aggregated_metrics(
                    rows,
                    "test",
                    zero_predictions["test"],
                ),
            },
            "ridge_baseline": {
                "train": condition_aggregated_metrics(
                    rows,
                    "train",
                    ridge_predictions["train"],
                ),
                "validation": condition_aggregated_metrics(
                    rows,
                    "validation",
                    ridge_predictions["validation"],
                ),
                "test": condition_aggregated_metrics(
                    rows,
                    "test",
                    ridge_predictions["test"],
                ),
            },
        },
        "ridge_raw_output_limit_audit": {
            "single_axis_limit_mm": 1.0,
            "norm_limit_mm": 1.5,
            "violation_count": int(
                sum(
                    np.any(np.abs(prediction) > 1.0)
                    or np.linalg.norm(prediction) > 1.5
                    for prediction in np.vstack(
                        [
                            ridge_predictions["train"],
                            ridge_predictions["validation"],
                            ridge_predictions["test"],
                        ]
                    )
                )
            ),
            "maximum_axis_abs_mm": round(
                float(
                    np.max(
                        np.abs(
                            np.vstack(
                                [
                                    ridge_predictions["train"],
                                    ridge_predictions["validation"],
                                    ridge_predictions["test"],
                                ]
                            )
                        )
                    )
                ),
                6,
            ),
            "maximum_norm_mm": round(
                float(
                    np.max(
                        np.linalg.norm(
                            np.vstack(
                                [
                                    ridge_predictions["train"],
                                    ridge_predictions["validation"],
                                    ridge_predictions["test"],
                                ]
                            ),
                            axis=1,
                        )
                    )
                ),
                6,
            ),
        },
        "prediction_limits_not_applied_to_baseline_metrics": True,
        "test_sample_ids_sha256": hashlib.sha256(
            "\n".join(test_ids).encode("utf-8")
        ).hexdigest(),
        "test_samples_used_for_fitting_or_selection": False,
        "formal_lfd_model_trained": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    write_json(args.evaluation_output, evaluation)
    print(
        "STEP_25_2_BASELINES: PASS "
        f"(zero test vector MAE "
        f"{evaluation['zero_baseline']['test']['vector_mae_mm']:.4f} mm, "
        f"ridge test vector MAE "
        f"{evaluation['ridge_baseline']['test']['vector_mae_mm']:.4f} mm, "
        f"lambda={selected_regularization:g}, test excluded from fitting)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
