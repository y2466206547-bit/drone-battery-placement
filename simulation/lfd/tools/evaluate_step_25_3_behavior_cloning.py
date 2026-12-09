#!/usr/bin/env python3
"""Independently audit Step-25.3 behavior cloning, gates, and sealed-test boundary."""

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
MODEL = RESULTS / "step_25_3_behavior_cloning_model.json"
PREDICTIONS = RESULTS / "step_25_3_shadow_predictions.jsonl"
TRAINING_EVALUATION = RESULTS / "step_25_3_training_evaluation.json"
OUTPUT = RESULTS / "step_25_3_independent_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain a JSON object")
    return value


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    error = prediction - target
    norm = np.linalg.norm(error, axis=1)
    return {
        "sample_count": int(target.shape[0]),
        "vector_mae_mm": round(float(np.mean(norm)), 6),
        "vector_p95_mm": round(float(np.percentile(norm, 95)), 6),
        "vector_max_mm": round(float(np.max(norm)), 6),
    }


def main() -> int:
    checks: list[str] = []

    def require(condition: bool, name: str) -> None:
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    model = load_json(MODEL)
    dataset = load_json(DATASET_MANIFEST)
    reported = load_json(TRAINING_EVALUATION)
    prediction_rows = [
        json.loads(line)
        for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    non_test_rows: dict[str, dict[str, Any]] = {}
    sealed_test_count = 0
    for line in SAMPLES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        split = row["group_metadata_not_model_input"]["split"]
        if split == "test":
            sealed_test_count += 1
            continue
        non_test_rows[row["sample_id"]] = row

    require(model["schema"] == MODEL_SCHEMA, "formal_model_schema")
    require(
        model["role"] == "formal_step_25_behavior_cloning_shadow_policy",
        "formal_behavior_cloning_role",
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
        model["prediction_index_sha256"] == sha256(PREDICTIONS),
        "prediction_index_hash",
    )
    require(
        model["feature_names"] == dataset["feature_names"],
        "feature_names_match",
    )
    require(
        model["architecture"]["type"] == "deterministic_tanh_mlp_ensemble"
        and model["architecture"]["ensemble_size"] == 5,
        "mlp_ensemble_architecture",
    )
    require(
        model["normalization"]["fit_split"] == "train_only",
        "normalization_train_only",
    )
    require(
        model["training_contract"]["hyperparameters_selected_on"]
        == "validation_only"
        and model["training_contract"][
            "uncertainty_and_ood_thresholds_calibrated_on"
        ]
        == "validation_only",
        "selection_and_calibration_validation_only",
    )
    require(
        not model[
            "test_samples_used_for_fitting_selection_calibration_or_reporting"
        ],
        "model_sealed_test_boundary",
    )
    require(
        model["per_epoch_loss"]["epoch_count"] == 1200
        and len(model["per_epoch_loss"]["ensemble_mean_train_mse"]) == 1200
        and len(model["per_epoch_loss"]["ensemble_mean_validation_mse"])
        == 1200,
        "complete_per_epoch_loss",
    )
    require(
        len(model["hyperparameter_trials"]) == 4,
        "four_validation_hyperparameter_trials",
    )
    require(
        len(model["ensemble_members"]) == 5
        and len(
            {
                member["seed"]
                for member in model["ensemble_members"]
            }
        )
        == 5,
        "five_unique_ensemble_members",
    )
    require(
        model["output_limits"]
        == {
            "single_axis_mm": 1.0,
            "norm_mm": 1.5,
            "violation_returns_zero_shadow_control": True,
        },
        "frozen_output_limits",
    )
    require(
        not model["learned_output_controls_robot"]
        and not model["video_created"],
        "model_shadow_only_no_video",
    )
    require(
        sealed_test_count == 72
        and all(row["split"] != "test" for row in prediction_rows)
        and reported["sealed_test_prediction_count"] == 0,
        "sealed_test_has_zero_predictions",
    )
    require(
        len(prediction_rows) == 288
        and len({row["sample_id"] for row in prediction_rows}) == 288,
        "train_validation_prediction_index_complete",
    )
    require(
        set(row["sample_id"] for row in prediction_rows)
        == set(non_test_rows),
        "prediction_ids_match_non_test_rows",
    )

    accepted_targets: dict[str, list[np.ndarray]] = {
        "train": [],
        "validation": [],
    }
    accepted_predictions: dict[str, list[np.ndarray]] = {
        "train": [],
        "validation": [],
    }
    for prediction_row in prediction_rows:
        source = non_test_rows[prediction_row["sample_id"]]
        recomputed = infer_shadow(model, packet_from_sample(source))
        require(
            recomputed == prediction_row["inference"],
            f"prediction_recomputed_{prediction_row['sample_id']}",
        )
        require(
            recomputed["shadow_control_yz_mm"] == [0.0, 0.0]
            and not recomputed["learned_output_controls_robot"],
            f"zero_control_{prediction_row['sample_id']}",
        )
        expert_classification = source["expert_target"]["classification"]
        if expert_classification == "accept":
            require(
                recomputed["decision"] == "accept",
                f"accepted_sample_covered_{prediction_row['sample_id']}",
            )
            split = source["group_metadata_not_model_input"]["split"]
            accepted_targets[split].append(
                np.asarray(
                    source["expert_target"]["correction_yz_mm"],
                    dtype=np.float64,
                )
            )
            accepted_predictions[split].append(
                np.asarray(
                    recomputed["candidate_prediction_yz_mm"],
                    dtype=np.float64,
                )
            )
        else:
            require(
                recomputed["decision"] == "reject",
                f"upstream_reject_preserved_{prediction_row['sample_id']}",
            )

    recomputed_metrics = {}
    for split in ("train", "validation"):
        recomputed_metrics[split] = metrics(
            np.asarray(accepted_targets[split], dtype=np.float64),
            np.asarray(accepted_predictions[split], dtype=np.float64),
        )
        require(
            recomputed_metrics[split]["vector_mae_mm"]
            == reported[split]["vector_mae_mm"]
            and recomputed_metrics[split]["vector_p95_mm"]
            == reported[split]["vector_p95_mm"],
            f"{split}_metrics_recomputed",
        )

    valid_validation_row = next(
        row
        for row in non_test_rows.values()
        if row["group_metadata_not_model_input"]["split"] == "validation"
        and row["expert_target"]["classification"] == "accept"
    )
    fault_results = []
    for fault_id, packet, kwargs in build_fault_packets(
        model,
        packet_from_sample(valid_validation_row),
    ):
        inference = infer_shadow(model, packet, **kwargs)
        require(
            inference["decision"] == "reject"
            and inference["shadow_control_yz_mm"] == [0.0, 0.0],
            f"fault_reject_zero_{fault_id}",
        )
        fault_results.append(
            {
                "fault_id": fault_id,
                "reason": inference["reason"],
                "shadow_control_yz_mm": inference["shadow_control_yz_mm"],
            }
        )
    require(
        {row["fault_id"] for row in fault_results} == set(FAULT_IDS),
        "frozen_eight_fault_ids",
    )
    require(
        reported["result"] == "PASS"
        and reported["all_faults_reject_zero_shadow_control"],
        "reported_training_evaluation_pass",
    )
    require(
        reported[
            "test_samples_used_for_fitting_selection_calibration_or_reporting"
        ]
        is False
        and not reported["learned_output_controls_robot"]
        and not reported["video_created"],
        "reported_research_boundary",
    )

    output = {
        "stage": "learning_policy",
        "step": "25.3",
        "date": "2026-07-30",
        "result": "PASS",
        "check_count": len(checks),
        "checks": checks,
        "model_sha256": sha256(MODEL),
        "prediction_index_sha256": sha256(PREDICTIONS),
        "training_evaluation_sha256": sha256(TRAINING_EVALUATION),
        "recomputed_metrics": recomputed_metrics,
        "accepted_sample_coverage": {
            "train": len(accepted_targets["train"]),
            "validation": len(accepted_targets["validation"]),
        },
        "rejected_sample_count": sum(
            row["expert_classification"] == "reject"
            for row in prediction_rows
        ),
        "fault_results": fault_results,
        "fault_count": len(fault_results),
        "sealed_test_row_count": sealed_test_count,
        "sealed_test_prediction_count": 0,
        "test_samples_used_for_fitting_selection_calibration_or_reporting": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    OUTPUT.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_25_3_INDEPENDENT_EVALUATION: PASS "
        f"({len(checks)} checks, validation MAE "
        f"{recomputed_metrics['validation']['vector_mae_mm']:.4f} mm, "
        f"P95 {recomputed_metrics['validation']['vector_p95_mm']:.4f} mm, "
        "8/8 faults reject, sealed test predictions 0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
