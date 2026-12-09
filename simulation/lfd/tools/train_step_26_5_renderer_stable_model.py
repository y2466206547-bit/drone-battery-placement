#!/usr/bin/env python3
"""Train the frozen Step-26.5 33-feature renderer-stable model."""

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
    sha256,
)
from steps.experiments.step_26_5_gui_consistency_protocol import REMOVED_FEATURE
from tools import train_step_25_3_behavior_cloning as base
from tools import train_step_25_5_remediated_model as prior
from tools.build_step_25_2_dataset import FEATURE_NAMES

RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_26_5_gui_consistency_protocol.json"
MODEL = RESULTS / "step_26_5_renderer_stable_behavior_cloning_model.json"
PREDICTIONS = RESULTS / "step_26_5_development_shadow_predictions.jsonl"
EVALUATION = RESULTS / "step_26_5_training_evaluation.json"
REMOVED_FEATURES = (REMOVED_FEATURE,)
EXPECTED_PROTOCOL_STATUS = "frozen_before_remediation_training_and_new_confirmation"
PROTOCOL_REMEDIATION_SECTION = "frozen_remediation"
MODEL_ROLE = "step_26_5_renderer_stable_limited_behavior_cloning_policy"
FEATURE_REMEDIATION_REASON = "renderer-sensitive non-geometric component ranking score"
KEEP_INDICES = tuple(i for i, name in enumerate(FEATURE_NAMES) if name not in REMOVED_FEATURES)
KEPT_FEATURE_NAMES = [FEATURE_NAMES[i] for i in KEEP_INDICES]


def selected_vector(row: dict[str, Any]) -> list[float]:
    full = row["model_input"]["spatial_temporal_gate_feature_vector"]
    if len(full) != len(FEATURE_NAMES):
        raise AssertionError("unexpected source feature count")
    return [float(full[i]) for i in KEEP_INDICES]


def packet_for(row: dict[str, Any]) -> dict[str, Any]:
    model_input = row["model_input"]
    return {
        "feature_vector": selected_vector(row),
        "sequence_id": model_input["sequence_id"],
        "observation_age_ms": model_input["observation_age_ms"],
        "rgb_available_and_hash_valid": True,
        "depth_available_and_hash_valid": True,
        "asset_shape_and_dtype_valid": True,
    }


def arrays(
    records: list[tuple[dict[str, Any], str, str]], split: str
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    selected = [
        item
        for item in records
        if item[1] == split and item[0]["expert_target"]["classification"] == "accept"
    ]
    return (
        np.asarray([selected_vector(item[0]) for item in selected], dtype=np.float64),
        np.asarray([item[0]["expert_target"]["correction_yz_mm"] for item in selected], dtype=np.float64),
        [item[0]["sample_id"] for item in selected],
        [item[0]["group_metadata_not_model_input"]["condition_id"] for item in selected],
    )


def main() -> int:
    for path in (MODEL, PREDICTIONS, EVALUATION):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen Step-26.5 output: {path}")
    protocol = prior.load_json(PROTOCOL)
    if protocol.get("status") != EXPECTED_PROTOCOL_STATUS:
        raise AssertionError("Step-26.5 protocol is not frozen")
    if protocol[PROTOCOL_REMEDIATION_SECTION]["removed_features"] != list(REMOVED_FEATURES):
        raise AssertionError("remediation differs from freeze")
    if len(KEPT_FEATURE_NAMES) != len(FEATURE_NAMES) - len(REMOVED_FEATURES):
        raise AssertionError("feature allowlist")
    if any(name in KEPT_FEATURE_NAMES for name in REMOVED_FEATURES):
        raise AssertionError("removed feature retained")

    records, skipped_old_test = prior.load_rows()
    train_x, train_y, train_ids, train_conditions = arrays(records, "train")
    validation_x, validation_y, validation_ids, validation_conditions = arrays(records, "validation")
    mean = np.round(np.mean(train_x, axis=0), 12)
    scale = np.round(np.std(train_x, axis=0), 12)
    scale[scale < 1e-12] = 1.0
    normalized_train = (train_x - mean) / scale
    normalized_validation = (validation_x - mean) / scale
    support_abs_z = np.max(np.abs(normalized_train), axis=0) + 0.25

    trials: list[dict[str, Any]] = []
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
        prediction = np.mean(
            [base.predict_member(normalized_validation, member) for member in members],
            axis=0,
        )
        trials.append({**candidate, "validation": base.metrics(validation_y, prediction)})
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
        "role": MODEL_ROLE,
        "architecture": {
            "type": "deterministic_tanh_mlp_ensemble",
            "input_features": len(KEPT_FEATURE_NAMES),
            "hidden_units": int(selected["hidden_units"]),
            "outputs": ["world_Y_residual_mm", "world_Z_residual_mm"],
            "ensemble_size": base.ENSEMBLE_SIZE,
        },
        "dataset_hashes": {
            "step_26_5_protocol_sha256": sha256(PROTOCOL),
            "original_non_test_dataset_manifest_sha256": sha256(prior.ORIGINAL_MANIFEST),
            "original_sample_index_sha256": sha256(prior.ORIGINAL_SAMPLES),
            "new_development_dataset_manifest_sha256": sha256(prior.DEVELOPMENT_MANIFEST),
            "new_development_sample_index_sha256": sha256(prior.DEVELOPMENT_SAMPLES),
            "development_split_manifest_sha256": sha256(prior.DEVELOPMENT_SPLIT),
        },
        "feature_names": KEPT_FEATURE_NAMES,
        "feature_remediation": {
            "source_feature_count": len(FEATURE_NAMES),
            "removed_features": list(REMOVED_FEATURES),
            "reason": FEATURE_REMEDIATION_REASON,
            "score_clipped": False,
            "renderer_specific_override": False,
        },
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
            "old_confirmatory_feature_or_label_used": False,
            "gui_diagnostic_feature_or_label_used": False,
            "new_gui_confirmation_opened": False,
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
            "metric": "maximum absolute train-standardized retained feature divided by training support",
            "training_support_abs_z": support_abs_z.round(12).tolist(),
            "support_score_max": round(support_limit, 9),
            "calibration_validation_max": round(float(np.max(validation_support)), 9),
        },
        "output_limits": {
            "single_axis_mm": 1.0,
            "norm_mm": 1.5,
            "violation_returns_zero_shadow_control": True,
        },
        "old_test_or_confirmatory_samples_used": False,
        "gui_diagnostic_or_new_confirmation_samples_used": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }

    prediction_rows = []
    accepted_decisions = {"train": 0, "validation": 0}
    rejected_decisions = 0
    for row, assigned_split, source in records:
        inference = infer_shadow(model, packet_for(row))
        if row["expert_target"]["classification"] == "accept":
            if inference["decision"] == "accept":
                accepted_decisions[assigned_split] += 1
        elif inference["decision"] == "reject":
            rejected_decisions += 1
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
    prediction_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prediction_rows)
    model["prediction_index_sha256"] = hashlib.sha256(prediction_text.encode("utf-8")).hexdigest()
    MODEL.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    PREDICTIONS.write_text(prediction_text, encoding="utf-8")

    valid_validation = next(
        row for row, split, _ in records
        if split == "validation" and row["expert_target"]["classification"] == "accept"
    )
    fault_results = []
    for fault_id, packet, kwargs in build_fault_packets(model, packet_for(valid_validation)):
        result = infer_shadow(model, packet, **kwargs)
        fault_results.append(
            {"fault_id": fault_id, "decision": result["decision"], "shadow_control_yz_mm": result["shadow_control_yz_mm"]}
        )
    evaluation = {
        "schema": "step_26_5_training_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "model_sha256": sha256(MODEL),
        "prediction_index_sha256": sha256(PREDICTIONS),
        "removed_features": list(REMOVED_FEATURES),
        "retained_feature_count": len(KEPT_FEATURE_NAMES),
        "selected_hyperparameters": model["selected_hyperparameters"],
        "train": base.metrics(train_y, train_prediction),
        "validation": base.metrics(validation_y, validation_prediction),
        "condition_aggregated_validation": base.condition_metrics(validation_y, validation_prediction, validation_conditions),
        "accepted_coverage": accepted_decisions,
        "preserved_rejections": rejected_decisions,
        "fault_results": fault_results,
        "all_eight_faults_reject_zero_shadow_control": (
            [row["fault_id"] for row in fault_results] == list(FAULT_IDS)
            and all(row["decision"] == "reject" and row["shadow_control_yz_mm"] == [0.0, 0.0] for row in fault_results)
        ),
        "old_test_prediction_count": 0,
        "old_confirmatory_prediction_count": 0,
        "gui_diagnostic_prediction_count": 0,
        "new_gui_confirmation_opened": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    if accepted_decisions != {"train": len(train_ids), "validation": len(validation_ids)}:
        raise AssertionError(f"accepted coverage: {accepted_decisions}")
    if rejected_decisions != 130:
        raise AssertionError(f"preserved rejections: {rejected_decisions}")
    if not evaluation["all_eight_faults_reject_zero_shadow_control"]:
        raise AssertionError("fault suite")
    EVALUATION.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_26_5_TRAINING: PASS "
        f"({len(KEPT_FEATURE_NAMES)} features, validation MAE/P95 {evaluation['validation']['vector_mae_mm']:.6f}/"
        f"{evaluation['validation']['vector_p95_mm']:.6f} mm, coverage 225/225 + 77/77, faults 8/8)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
