#!/usr/bin/env python3
"""Independently audit the frozen Step-25.5 model before confirmation."""

from __future__ import annotations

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
    build_fault_packets,
    infer_shadow,
    load_model,
    packet_from_sample,
    sha256,
)
from tools import train_step_25_3_behavior_cloning as base

RESULTS = ROOT / "results"
ORIGINAL_SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
DEVELOPMENT_SAMPLES = RESULTS / "step_25_5_development_samples.jsonl"
DEVELOPMENT_SPLIT = RESULTS / "step_25_5_development_split_manifest.json"
CONFIRMATORY_SEAL = RESULTS / "step_25_5_confirmatory_raw_seal.json"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"
PREDICTIONS = RESULTS / "step_25_5_development_shadow_predictions.jsonl"
TRAINING = RESULTS / "step_25_5_training_evaluation.json"
OUTPUT = RESULTS / "step_25_5_model_independent_evaluation.json"
CONFIRMATORY_SAMPLES = RESULTS / "step_25_5_confirmatory_samples.jsonl"
CONFIRMATORY_EVALUATION = RESULTS / "step_25_5_confirmatory_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    model = load_model(MODEL)
    reported = load_json(TRAINING)
    split = load_json(DEVELOPMENT_SPLIT)
    predictions = [
        json.loads(line)
        for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    source: dict[str, dict[str, Any]] = {}
    old_test_count = 0
    for line in ORIGINAL_SAMPLES.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["group_metadata_not_model_input"]["split"] == "test":
            old_test_count += 1
            continue
        source[row["sample_id"]] = row
    for line in DEVELOPMENT_SAMPLES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            source[row["sample_id"]] = row
    require(model["role"] == "formal_step_25_5_remediated_behavior_cloning_shadow_policy", "role")
    require(model["architecture"]["ensemble_size"] == 5, "ensemble_size")
    require(model["architecture"]["hidden_units"] == 8, "selected_hidden_units")
    require(model["training_contract"]["accepted_train_samples"] == 225, "train_count")
    require(model["training_contract"]["accepted_validation_samples"] == 77, "validation_count")
    require(model["training_contract"]["old_test_rows_skipped_without_prediction"] == 72, "old_test_skipped")
    require(not model["training_contract"]["old_test_feature_or_label_used"], "old_test_unused")
    require(not model["training_contract"]["confirmatory_runtime_or_label_read"], "confirmatory_unread")
    require(model["training_contract"]["confirmatory_samples_predicted"] == 0, "confirmatory_unpredicted")
    require(not model["old_test_samples_used_for_fitting_selection_calibration_or_reporting"], "old_test_boundary")
    require(not model["confirmatory_samples_used_for_fitting_selection_calibration_or_reporting"], "confirmatory_boundary")
    require(model["dataset_hashes"]["development_split_manifest_sha256"] == sha256(DEVELOPMENT_SPLIT), "split_hash")
    require(model["dataset_hashes"]["confirmatory_raw_seal_sha256"] == sha256(CONFIRMATORY_SEAL), "seal_hash")
    require(len(model["hyperparameter_trials"]) == 4, "four_trials")
    require(len(model["ensemble_members"]) == 5, "five_members")
    require(len(model["per_epoch_loss"]["ensemble_mean_train_mse"]) == 1200, "train_trace")
    require(len(model["per_epoch_loss"]["ensemble_mean_validation_mse"]) == 1200, "validation_trace")
    require(model["output_limits"]["single_axis_mm"] == 1.0, "axis_limit")
    require(model["output_limits"]["norm_mm"] == 1.5, "norm_limit")
    require(not model["learned_output_controls_robot"], "zero_control_model")
    require(len(predictions) == len(source) == 432, "prediction_count")
    require(len({row["sample_id"] for row in predictions}) == 432, "unique_predictions")
    require(set(source) == {row["sample_id"] for row in predictions}, "matching_ids")
    require(sha256(PREDICTIONS) == reported["prediction_index_sha256"], "prediction_hash")
    require(sha256(MODEL) == reported["model_sha256"], "model_hash")

    targets: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    candidate: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    condition_ids: dict[str, list[str]] = {"train": [], "validation": []}
    coverage = {"train": 0, "validation": 0}
    rejected = 0
    for prediction in predictions:
        row = source[prediction["sample_id"]]
        recomputed = infer_shadow(model, packet_from_sample(row))
        require(recomputed == prediction["inference"], f"inference_{prediction['sample_id']}")
        require(
            recomputed["shadow_control_yz_mm"] == [0.0, 0.0]
            and not recomputed["learned_output_controls_robot"],
            f"zero_control_{prediction['sample_id']}",
        )
        assigned = prediction["assigned_split"]
        if row["expert_target"]["classification"] == "accept":
            require(recomputed["decision"] == "accept", f"coverage_{prediction['sample_id']}")
            coverage[assigned] += 1
            targets[assigned].append(np.asarray(row["expert_target"]["correction_yz_mm"], dtype=np.float64))
            candidate[assigned].append(np.asarray(recomputed["candidate_prediction_yz_mm"], dtype=np.float64))
            condition_ids[assigned].append(row["group_metadata_not_model_input"]["condition_id"])
        else:
            require(recomputed["decision"] == "reject", f"reject_{prediction['sample_id']}")
            rejected += 1
    recomputed_metrics = {
        name: base.metrics(
            np.asarray(targets[name], dtype=np.float64),
            np.asarray(candidate[name], dtype=np.float64),
        )
        for name in ("train", "validation")
    }
    require(recomputed_metrics["train"] == reported["train"], "train_metrics")
    require(recomputed_metrics["validation"] == reported["validation"], "validation_metrics")
    require(coverage == {"train": 225, "validation": 77}, "full_coverage")
    require(rejected == 130, "rejected_count")
    require(old_test_count == 72 and reported["old_test_prediction_count"] == 0, "old_test_zero_predictions")
    require(reported["confirmatory_prediction_count"] == 0, "confirmatory_zero_predictions")
    confirmation_now_opened = CONFIRMATORY_SAMPLES.exists()
    if confirmation_now_opened:
        confirmation = load_json(CONFIRMATORY_EVALUATION)
        require(
            confirmation.get("result") == "PASS"
            and confirmation["confirmatory_opening"]["opening_count"] == 1
            and confirmation["confirmatory_opening"]["model_sha256_before_open"]
            == sha256(MODEL)
            == confirmation["confirmatory_opening"]["model_sha256_after_evaluation"]
            and not confirmation["confirmatory_opening"][
                "post_confirmation_training_selection_calibration_or_threshold_tuning"
            ],
            "formal_confirmation_preserves_frozen_model",
        )
    else:
        require(True, "confirmatory_index_absent")

    valid = next(
        row for row in source.values() if row["expert_target"]["classification"] == "accept"
    )
    faults = []
    for fault_id, packet, kwargs in build_fault_packets(model, packet_from_sample(valid)):
        result = infer_shadow(model, packet, **kwargs)
        require(result["decision"] == "reject", f"fault_decision_{fault_id}")
        require(result["shadow_control_yz_mm"] == [0.0, 0.0], f"fault_zero_{fault_id}")
        faults.append(fault_id)
    require(faults == list(FAULT_IDS), "eight_faults")
    require(
        sha256(ROOT / "pick_place_ik.py")
        == sha256(ROOT / "steps/stage_07_eye_in_hand_visual_preentry.py")
        == sha256(ROOT / "steps/experiments/step_24_4_precontact_damped_ik_candidate.py")
        == "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92",
        "controller_triple",
    )
    result: dict[str, Any] = {
        "schema": "step_25_5_model_independent_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "metrics": recomputed_metrics,
        "coverage": coverage,
        "preserved_rejections": rejected,
        "offline_faults_rejected": len(faults),
        "old_test_prediction_count": 0,
        "confirmatory_prediction_count": 0,
        "confirmatory_opened": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    if confirmation_now_opened:
        historical = load_json(OUTPUT)
        require(
            historical.get("result") == "PASS"
            and historical.get("check_count") == 1346
            and historical.get("confirmatory_opened") is False,
            "historical_preconfirmation_audit_preserved",
        )
    else:
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_25_5_MODEL_INDEPENDENT_EVALUATION: PASS "
        f"({len(checks)} current checks, coverage 225/225 + 77/77, faults 8/8, "
        + (
            "historical 1346-check pre-confirmation audit preserved; confirmation opened once)"
            if confirmation_now_opened
            else "confirmation unopened)"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
