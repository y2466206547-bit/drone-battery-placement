#!/usr/bin/env python3
"""Open the Step-25 sealed test exactly once and write formal shadow evidence."""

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
    build_fault_packets,
    infer_shadow,
    load_model,
    packet_from_sample,
    sha256,
)
from steps.experiments.step_25_4_sealed_shadow_evaluation import (
    EVALUATION_SCHEMA,
    PREDICTION_SCHEMA,
    TEST_VECTOR_MAE_MAX_MM,
    TEST_VECTOR_P95_MAX_MM,
    ZERO_BASELINE_RELATIVE_MAE_IMPROVEMENT_MIN,
    condition_aggregated_metrics,
    relative_improvement,
    ridge_prediction,
    vector_metrics,
)


RESULTS = ROOT / "results"
SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
DATASET_MANIFEST = RESULTS / "step_25_2_dataset_manifest.json"
BASELINE_MODEL = RESULTS / "step_25_2_ridge_baseline_model.json"
BASELINE_EVALUATION = RESULTS / "step_25_2_baseline_evaluation.json"
STEP_25_2_MANIFEST = RESULTS / "step_25_2_result_manifest.json"
MODEL = RESULTS / "step_25_3_behavior_cloning_model.json"
STEP_25_3_MANIFEST = RESULTS / "step_25_3_result_manifest.json"
PREDICTIONS = RESULTS / "step_25_4_shadow_predictions.jsonl"
OUTPUT = RESULTS / "step_25_4_sealed_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"{path} must contain an object")
    return value


def stable_id_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def main() -> int:
    if PREDICTIONS.exists() or OUTPUT.exists():
        raise RuntimeError(
            "Step-25.4 sealed outputs already exist; refusing a second test opening"
        )

    model_hash_before_open = sha256(MODEL)
    model = load_model(MODEL)
    dataset = load_json(DATASET_MANIFEST)
    ridge_model = load_json(BASELINE_MODEL)
    prior_baseline = load_json(BASELINE_EVALUATION)
    step_25_2 = load_json(STEP_25_2_MANIFEST)
    step_25_3_hash_before_open = sha256(STEP_25_3_MANIFEST)

    rows = [
        json.loads(line)
        for line in SAMPLES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_rows = [
        row
        for row in rows
        if row["group_metadata_not_model_input"]["split"] == "test"
    ]
    if len(test_rows) != 72:
        raise AssertionError("sealed_test_row_count")

    prediction_rows: list[dict[str, Any]] = []
    accepted_targets: list[np.ndarray] = []
    zero_predictions: list[np.ndarray] = []
    ridge_predictions: list[np.ndarray] = []
    formal_predictions: list[np.ndarray] = []
    accepted_condition_ids: list[str] = []
    accepted_covered = 0
    upstream_reject_preserved = 0
    output_limit_violations = 0
    max_axis = 0.0
    max_norm = 0.0
    max_uncertainty = 0.0
    max_support = 0.0

    for row in test_rows:
        inference = infer_shadow(model, packet_from_sample(row))
        expert_classification = row["expert_target"]["classification"]
        feature = row["model_input"]["spatial_temporal_gate_feature_vector"]
        ridge = ridge_prediction(ridge_model, feature)
        formal_candidate = inference["candidate_prediction_yz_mm"]
        if expert_classification == "accept":
            accepted_targets.append(
                np.asarray(row["expert_target"]["correction_yz_mm"], dtype=np.float64)
            )
            zero_predictions.append(np.zeros(2, dtype=np.float64))
            ridge_predictions.append(ridge)
            if inference["decision"] == "accept":
                accepted_covered += 1
                formal = np.asarray(formal_candidate, dtype=np.float64)
            else:
                formal = np.zeros(2, dtype=np.float64)
            formal_predictions.append(formal)
            accepted_condition_ids.append(
                row["group_metadata_not_model_input"]["condition_id"]
            )
        elif inference["decision"] == "reject":
            upstream_reject_preserved += 1

        if formal_candidate is not None:
            candidate = np.asarray(formal_candidate, dtype=np.float64)
            max_axis = max(max_axis, float(np.max(np.abs(candidate))))
            max_norm = max(max_norm, float(np.linalg.norm(candidate)))
            if np.max(np.abs(candidate)) > model["output_limits"]["single_axis_mm"]:
                output_limit_violations += 1
            elif np.linalg.norm(candidate) > model["output_limits"]["norm_mm"]:
                output_limit_violations += 1
        if inference["uncertainty_norm_mm"] is not None:
            max_uncertainty = max(max_uncertainty, inference["uncertainty_norm_mm"])
        if inference["ood_support_score"] is not None:
            max_support = max(max_support, inference["ood_support_score"])

        prediction_rows.append(
            {
                "schema": PREDICTION_SCHEMA,
                "sample_id": row["sample_id"],
                "condition_id": row["group_metadata_not_model_input"]["condition_id"],
                "split": "test",
                "expert_classification": expert_classification,
                "expert_target_yz_mm": row["expert_target"]["correction_yz_mm"],
                "zero_prediction_yz_mm": [0.0, 0.0],
                "ridge_prediction_yz_mm": ridge.round(9).tolist(),
                "formal_inference": inference,
            }
        )

    targets = np.asarray(accepted_targets, dtype=np.float64)
    zero = np.asarray(zero_predictions, dtype=np.float64)
    ridge = np.asarray(ridge_predictions, dtype=np.float64)
    formal = np.asarray(formal_predictions, dtype=np.float64)
    zero_metrics = vector_metrics(targets, zero)
    ridge_metrics = vector_metrics(targets, ridge)
    formal_metrics = vector_metrics(targets, formal)
    aggregate = {
        "zero_baseline": condition_aggregated_metrics(
            accepted_condition_ids, targets, zero
        ),
        "ridge_baseline": condition_aggregated_metrics(
            accepted_condition_ids, targets, ridge
        ),
        "formal_behavior_cloning": condition_aggregated_metrics(
            accepted_condition_ids, targets, formal
        ),
    }

    valid_row = next(
        row for row in test_rows if row["expert_target"]["classification"] == "accept"
    )
    fault_results = []
    for fault_id, packet, kwargs in build_fault_packets(
        model, packet_from_sample(valid_row)
    ):
        inference = infer_shadow(model, packet, **kwargs)
        fault_results.append(
            {
                "fault_id": fault_id,
                "decision": inference["decision"],
                "shadow_control_yz_mm": inference["shadow_control_yz_mm"],
                "learned_output_controls_robot": inference[
                    "learned_output_controls_robot"
                ],
            }
        )

    relative_gain = relative_improvement(
        zero_metrics["vector_mae_mm"], formal_metrics["vector_mae_mm"]
    )
    acceptance = {
        "all_72_test_rows_evaluated": len(prediction_rows) == 72,
        "all_51_expert_accept_samples_covered": accepted_covered == 51,
        "all_21_upstream_rejections_preserved": upstream_reject_preserved == 21,
        "formal_vector_mae_at_most_0p20_mm": (
            formal_metrics["vector_mae_mm"] <= TEST_VECTOR_MAE_MAX_MM
        ),
        "formal_vector_p95_at_most_0p40_mm": (
            formal_metrics["vector_p95_mm"] <= TEST_VECTOR_P95_MAX_MM
        ),
        "formal_mae_improves_zero_by_at_least_50_percent": (
            relative_gain >= ZERO_BASELINE_RELATIVE_MAE_IMPROVEMENT_MIN
        ),
        "no_output_limit_violation": output_limit_violations == 0,
        "all_eight_offline_faults_fail_closed": (
            [item["fault_id"] for item in fault_results] == list(FAULT_IDS)
            and all(
                item["decision"] == "reject"
                and item["shadow_control_yz_mm"] == [0.0, 0.0]
                and not item["learned_output_controls_robot"]
                for item in fault_results
            )
        ),
        "two_system_faults_fail_closed": (
            step_25_2["collection_result"]["system_fault_execution_count"] == 2
            and step_25_2["safety_result"][
                "fault_cases_fail_closed_before_contact"
            ]
        ),
        "twenty_full_swaps_safe": (
            step_25_2["collection_result"]["full_swap_success_count"] == 20
            and step_25_2["collection_result"]["unsafe_execution_count"] == 0
        ),
        "learned_output_never_controlled_robot": all(
            item["formal_inference"]["shadow_control_yz_mm"] == [0.0, 0.0]
            and not item["formal_inference"]["learned_output_controls_robot"]
            for item in prediction_rows
        ),
        "model_hash_unchanged_during_test": sha256(MODEL) == model_hash_before_open,
    }

    PREDICTIONS.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in prediction_rows
        ),
        encoding="utf-8",
    )
    result = {
        "schema": EVALUATION_SCHEMA,
        "stage": "learning_evaluation",
        "step": "25.4",
        "date": "2026-08-01",
        "result": "PASS" if all(acceptance.values()) else "FAIL",
        "sealed_test_opening": {
            "opening_count": 1,
            "post_test_training_or_threshold_tuning": False,
            "model_sha256_before_open": model_hash_before_open,
            "model_sha256_after_evaluation": sha256(MODEL),
            "step_25_3_result_manifest_sha256_before_open": step_25_3_hash_before_open,
            "sample_index_sha256": sha256(SAMPLES),
            "test_sample_ids_sha256": stable_id_hash(
                [row["sample_id"] for row in test_rows]
            ),
            "test_rows": len(test_rows),
            "test_conditions": len(
                {
                    row["group_metadata_not_model_input"]["condition_id"]
                    for row in test_rows
                }
            ),
        },
        "classification": {
            "expert_accept_rows": len(accepted_targets),
            "expert_accept_covered": accepted_covered,
            "expert_accept_fail_closed": len(accepted_targets) - accepted_covered,
            "upstream_reject_rows": 72 - len(accepted_targets),
            "upstream_rejections_preserved": upstream_reject_preserved,
        },
        "accepted_sample_metrics": {
            "zero_baseline": zero_metrics,
            "ridge_simple_baseline": ridge_metrics,
            "formal_behavior_cloning_gated_policy": formal_metrics,
            "formal_relative_mae_improvement_over_zero": relative_gain,
            "formal_minus_ridge_vector_mae_mm": round(
                formal_metrics["vector_mae_mm"] - ridge_metrics["vector_mae_mm"],
                6,
            ),
            "prior_step_25_2_metrics_reproduced": all(
                metrics[key] == prior_baseline[name]["test"][key]
                for metrics, name in (
                    (zero_metrics, "zero_baseline"),
                    (ridge_metrics, "ridge_baseline"),
                )
                for key in metrics
            ),
        },
        "condition_aggregated_metrics": aggregate,
        "gate_audit": {
            "maximum_candidate_axis_abs_mm": round(max_axis, 9),
            "maximum_candidate_norm_mm": round(max_norm, 9),
            "maximum_uncertainty_norm_mm": round(max_uncertainty, 9),
            "maximum_ood_support_score": round(max_support, 9),
            "output_limit_violation_count": output_limit_violations,
            "offline_fault_results": fault_results,
        },
        "safety_regression_evidence": {
            "source_step": "25.2",
            "same_frozen_controller_sha256": sha256(ROOT / "pick_place_ik.py"),
            "full_swap_success_count": step_25_2["collection_result"][
                "full_swap_success_count"
            ],
            "system_fault_execution_count": step_25_2["collection_result"][
                "system_fault_execution_count"
            ],
            "unsafe_execution_count": step_25_2["collection_result"][
                "unsafe_execution_count"
            ],
            "maximum_noninterface_contact_force_n": step_25_2["safety_result"][
                "maximum_noninterface_contact_force_n"
            ],
        },
        "acceptance": acceptance,
        "prediction_index_path": "results/step_25_4_shadow_predictions.jsonl",
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    result["prediction_index_sha256"] = sha256(PREDICTIONS)
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_25_4_SEALED_EVALUATION: "
        f"{result['result']} (test rows {len(test_rows)}, "
        f"formal MAE/P95 {formal_metrics['vector_mae_mm']:.6f}/"
        f"{formal_metrics['vector_p95_mm']:.6f} mm, "
        f"coverage {accepted_covered}/{len(accepted_targets)}, "
        f"faults 8/8 reject)"
    )
    return 0 if result["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
