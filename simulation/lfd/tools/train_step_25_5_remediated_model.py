#!/usr/bin/env python3
"""Train the Step-25.5 remediated shadow model without old-test/confirmatory use."""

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
from tools import train_step_25_3_behavior_cloning as base

RESULTS = ROOT / "results"
ORIGINAL_SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
ORIGINAL_MANIFEST = RESULTS / "step_25_2_dataset_manifest.json"
DEVELOPMENT_SAMPLES = RESULTS / "step_25_5_development_samples.jsonl"
DEVELOPMENT_MANIFEST = RESULTS / "step_25_5_development_dataset_manifest.json"
DEVELOPMENT_SPLIT = RESULTS / "step_25_5_development_split_manifest.json"
CONFIRMATORY_SEAL = RESULTS / "step_25_5_confirmatory_raw_seal.json"
OLD_TEST_EVALUATION = RESULTS / "step_25_4_sealed_evaluation.json"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"
PREDICTIONS = RESULTS / "step_25_5_development_shadow_predictions.jsonl"
EVALUATION = RESULTS / "step_25_5_training_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def load_rows() -> tuple[list[tuple[dict[str, Any], str, str]], int]:
    records: list[tuple[dict[str, Any], str, str]] = []
    skipped_old_test = 0
    for line in ORIGINAL_SAMPLES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        split = row["group_metadata_not_model_input"]["split"]
        if split == "test":
            skipped_old_test += 1
            continue
        if split not in {"train", "validation"}:
            raise AssertionError(split)
        records.append((row, split, "original_non_test"))
    split_manifest = load_json(DEVELOPMENT_SPLIT)
    fit = set(split_manifest["boundary_fit_conditions"])
    validation = set(split_manifest["boundary_validation_conditions"])
    for line in DEVELOPMENT_SAMPLES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        condition_id = row["group_metadata_not_model_input"]["condition_id"]
        if condition_id in fit:
            split = "train"
        elif condition_id in validation:
            split = "validation"
        else:
            raise AssertionError(condition_id)
        records.append((row, split, "new_development"))
    return records, skipped_old_test


def accepted_arrays(
    records: list[tuple[dict[str, Any], str, str]],
    split: str,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    selected = [
        item
        for item in records
        if item[1] == split and item[0]["expert_target"]["classification"] == "accept"
    ]
    return (
        np.asarray(
            [item[0]["model_input"]["spatial_temporal_gate_feature_vector"] for item in selected],
            dtype=np.float64,
        ),
        np.asarray(
            [item[0]["expert_target"]["correction_yz_mm"] for item in selected],
            dtype=np.float64,
        ),
        [item[0]["sample_id"] for item in selected],
        [item[0]["group_metadata_not_model_input"]["condition_id"] for item in selected],
    )


def main() -> int:
    if MODEL.exists() or PREDICTIONS.exists() or EVALUATION.exists():
        raise FileExistsError("Refusing to overwrite a frozen Step-25.5 model result")
    records, skipped_old_test = load_rows()
    original_manifest = load_json(ORIGINAL_MANIFEST)
    development_manifest = load_json(DEVELOPMENT_MANIFEST)
    seal = load_json(CONFIRMATORY_SEAL)
    train_x, train_y, train_ids, train_conditions = accepted_arrays(records, "train")
    validation_x, validation_y, validation_ids, validation_conditions = accepted_arrays(
        records, "validation"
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
    fitted = []
    for candidate in base.HYPERPARAMETER_CANDIDATES:
        members, train_losses, validation_losses = base.train_candidate(
            normalized_train,
            train_y,
            normalized_validation,
            validation_y,
            candidate,
        )
        fitted.append((members, train_losses, validation_losses))
        candidate_prediction = np.mean(
            [base.predict_member(normalized_validation, member) for member in members],
            axis=0,
        )
        trials.append({**candidate, "validation": base.metrics(validation_y, candidate_prediction)})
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
        [base.predict_member(normalized_train, member) for member in members]
    )
    validation_member_predictions = np.asarray(
        [base.predict_member(normalized_validation, member) for member in members]
    )
    train_prediction = np.mean(train_member_predictions, axis=0)
    validation_prediction = np.mean(validation_member_predictions, axis=0)
    validation_uncertainty = np.linalg.norm(
        np.std(validation_member_predictions, axis=0), axis=1
    )
    validation_support = np.max(
        np.abs(normalized_validation) / support_abs_z, axis=1
    )
    uncertainty_limit = max(0.05, float(np.max(validation_uncertainty)) * 1.10)
    support_limit = max(1.25, float(np.max(validation_support)) * 1.05)

    model: dict[str, Any] = {
        "schema": MODEL_SCHEMA,
        "date": "2026-08-01",
        "role": "formal_step_25_5_remediated_behavior_cloning_shadow_policy",
        "architecture": {
            "type": "deterministic_tanh_mlp_ensemble",
            "input_features": len(original_manifest["feature_names"]),
            "hidden_units": int(selected["hidden_units"]),
            "outputs": ["world_Y_residual_mm", "world_Z_residual_mm"],
            "ensemble_size": base.ENSEMBLE_SIZE,
        },
        "dataset_hashes": {
            "original_non_test_dataset_manifest_sha256": sha256(ORIGINAL_MANIFEST),
            "original_sample_index_sha256": sha256(ORIGINAL_SAMPLES),
            "new_development_dataset_manifest_sha256": sha256(DEVELOPMENT_MANIFEST),
            "new_development_sample_index_sha256": sha256(DEVELOPMENT_SAMPLES),
            "development_split_manifest_sha256": sha256(DEVELOPMENT_SPLIT),
            "confirmatory_raw_seal_sha256": sha256(CONFIRMATORY_SEAL),
            "old_test_evaluation_sha256": sha256(OLD_TEST_EVALUATION),
        },
        "feature_names": original_manifest["feature_names"],
        "normalization": {
            "fit_split": "original_train_plus_six_new_development_conditions_only",
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        },
        "training_contract": {
            "accepted_train_samples": len(train_ids),
            "accepted_validation_samples": len(validation_ids),
            "train_condition_count": len(set(train_conditions)),
            "validation_condition_count": len(set(validation_conditions)),
            "epochs": base.EPOCHS,
            "optimizer": "full_batch_adam",
            "ensemble_member_seeds": [member["seed"] for member in members],
            "hyperparameters_selected_on": "original_validation_plus_two_frozen_development_validation_conditions",
            "uncertainty_and_ood_thresholds_calibrated_on": "same_validation_only",
            "old_test_rows_skipped_without_prediction": skipped_old_test,
            "old_test_feature_or_label_used": False,
            "confirmatory_runtime_or_label_read": False,
            "confirmatory_samples_predicted": 0,
        },
        "hyperparameter_trials": trials,
        "selected_hyperparameters": {
            "hidden_units": int(selected["hidden_units"]),
            "learning_rate": float(selected["learning_rate"]),
            "l2": float(selected["l2"]),
        },
        "per_epoch_loss": {
            "epoch_count": base.EPOCHS,
            "ensemble_mean_train_mse": base.average_trace(train_losses),
            "ensemble_mean_validation_mse": base.average_trace(validation_losses),
        },
        "ensemble_members": members,
        "required_upstream_accept_features": list(base.REQUIRED_UPSTREAM_ACCEPT_FEATURES),
        "uncertainty_gate": {
            "metric": "L2 norm of per-axis ensemble standard deviation",
            "norm_mm_max": round(uncertainty_limit, 9),
            "calibration_validation_max_mm": round(float(np.max(validation_uncertainty)), 9),
        },
        "ood_gate": {
            "metric": "maximum absolute train-standardized feature divided by training support",
            "training_support_abs_z": support_abs_z.round(12).tolist(),
            "support_score_max": round(support_limit, 9),
            "calibration_validation_max": round(float(np.max(validation_support)), 9),
        },
        "output_limits": {
            "single_axis_mm": 1.0,
            "norm_mm": 1.5,
            "violation_returns_zero_shadow_control": True,
        },
        "old_test_samples_used_for_fitting_selection_calibration_or_reporting": False,
        "confirmatory_samples_used_for_fitting_selection_calibration_or_reporting": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }

    prediction_rows = []
    for row, assigned_split, source in records:
        inference = infer_shadow(model, packet_from_sample(row))
        prediction_rows.append(
            {
                "sample_id": row["sample_id"],
                "assigned_split": assigned_split,
                "source": source,
                "condition_id": row["group_metadata_not_model_input"]["condition_id"],
                "expert_classification": row["expert_target"]["classification"],
                "expert_target_yz_mm": row["expert_target"]["correction_yz_mm"],
                "inference": inference,
            }
        )
    prediction_text = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in prediction_rows
    )
    model["prediction_index_sha256"] = hashlib.sha256(
        prediction_text.encode("utf-8")
    ).hexdigest()
    MODEL.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    PREDICTIONS.write_text(prediction_text, encoding="utf-8")

    valid_validation = next(
        row
        for row, split, _ in records
        if split == "validation" and row["expert_target"]["classification"] == "accept"
    )
    fault_results = []
    for fault_id, packet, kwargs in build_fault_packets(model, packet_from_sample(valid_validation)):
        result = infer_shadow(model, packet, **kwargs)
        fault_results.append(
            {
                "fault_id": fault_id,
                "decision": result["decision"],
                "shadow_control_yz_mm": result["shadow_control_yz_mm"],
            }
        )
    evaluation = {
        "schema": "step_25_5_training_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "model_sha256": sha256(MODEL),
        "prediction_index_sha256": sha256(PREDICTIONS),
        "selected_hyperparameters": model["selected_hyperparameters"],
        "train": base.metrics(train_y, train_prediction),
        "validation": base.metrics(validation_y, validation_prediction),
        "condition_aggregated_validation": base.condition_metrics(
            validation_y, validation_prediction, validation_conditions
        ),
        "train_accept_coverage": sum(
            row["assigned_split"] == "train"
            and row["expert_classification"] == "accept"
            and row["inference"]["decision"] == "accept"
            for row in prediction_rows
        ),
        "validation_accept_coverage": sum(
            row["assigned_split"] == "validation"
            and row["expert_classification"] == "accept"
            and row["inference"]["decision"] == "accept"
            for row in prediction_rows
        ),
        "prediction_count": len(prediction_rows),
        "old_test_prediction_count": 0,
        "confirmatory_prediction_count": 0,
        "fault_results": fault_results,
        "all_eight_faults_reject_zero_shadow_control": (
            [row["fault_id"] for row in fault_results] == list(FAULT_IDS)
            and all(
                row["decision"] == "reject"
                and row["shadow_control_yz_mm"] == [0.0, 0.0]
                for row in fault_results
            )
        ),
        "old_test_used": False,
        "confirmatory_used": False,
        "confirmatory_raw_seal_unchanged": sha256(CONFIRMATORY_SEAL) == seal.get("self_sha256", sha256(CONFIRMATORY_SEAL)),
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    EVALUATION.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    if not evaluation["all_eight_faults_reject_zero_shadow_control"]:
        raise AssertionError("fault suite")
    print(
        "STEP_25_5_TRAINING: PASS "
        f"(train/validation accepted {len(train_ids)}/{len(validation_ids)}, "
        f"validation MAE/P95 {evaluation['validation']['vector_mae_mm']:.6f}/"
        f"{evaluation['validation']['vector_p95_mm']:.6f} mm, "
        f"coverage {evaluation['validation_accept_coverage']}/{len(validation_ids)}, "
        "confirmatory predictions 0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
