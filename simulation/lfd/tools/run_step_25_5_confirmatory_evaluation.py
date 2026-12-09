#!/usr/bin/env python3
"""Open the Step-25.5 confirmation exactly once and evaluate the frozen model."""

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
from steps.experiments.step_25_5_confirmatory_evaluation import (
    EVALUATION_SCHEMA,
    EXPECTED_CONDITIONS,
    EXPECTED_ROWS,
    EXPECTED_ROWS_PER_CONDITION,
    PREDICTION_SCHEMA,
    TEST_VECTOR_MAE_MAX_MM,
    TEST_VECTOR_P95_MAX_MM,
    ZERO_BASELINE_RELATIVE_MAE_IMPROVEMENT_MIN,
    condition_aggregated_metrics,
    relative_improvement,
    ridge_prediction,
    vector_metrics,
)
from tools import build_step_25_2_dataset as dataset_builder
from tools.build_step_25_5_development_dataset import tree_records


RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_25_5_remediation_protocol.json"
RUN_MANIFEST = RESULTS / "step_25_5_collection_run_manifest.json"
RAW_SEAL = RESULTS / "step_25_5_confirmatory_raw_seal.json"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"
MODEL_AUDIT = RESULTS / "step_25_5_model_independent_evaluation.json"
RIDGE_MODEL = RESULTS / "step_25_2_ridge_baseline_model.json"
OLD_TEST_EVALUATION = RESULTS / "step_25_4_sealed_evaluation.json"
SAMPLES = RESULTS / "step_25_5_confirmatory_samples.jsonl"
PREDICTIONS = RESULTS / "step_25_5_confirmatory_predictions.jsonl"
OUTPUT = RESULTS / "step_25_5_confirmatory_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def tree_sha256(directory: Path) -> tuple[int, str]:
    records = tree_records(directory)
    digest = hashlib.sha256(
        "\n".join(
            f"{item['path']}:{item['size_bytes']}:{item['sha256']}"
            for item in records
        ).encode("utf-8")
    ).hexdigest()
    return len(records), digest


def write_jsonl(path: Path, rows: list[dict[str, Any]], *, sort_keys: bool = False) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def main() -> int:
    if any(path.exists() for path in (SAMPLES, PREDICTIONS, OUTPUT)):
        raise FileExistsError(
            "Step-25.5 confirmatory outputs already exist; refusing a second opening"
        )

    model_hash_before = sha256(MODEL)
    old_test_hash_before = sha256(OLD_TEST_EVALUATION)
    model = load_model(MODEL)
    protocol = load_json(PROTOCOL)
    run_manifest = load_json(RUN_MANIFEST)
    seal = load_json(RAW_SEAL)
    model_audit = load_json(MODEL_AUDIT)
    ridge_model = load_json(RIDGE_MODEL)
    if model_audit.get("result") != "PASS" or model_audit.get("confirmatory_opened"):
        raise AssertionError("Frozen model must pass its unopened-confirmation audit")
    if model["dataset_hashes"]["confirmatory_raw_seal_sha256"] != sha256(RAW_SEAL):
        raise AssertionError("Model was not frozen against this raw seal")

    sealed = {row["condition_id"]: row for row in seal["conditions"]}
    conditions = [
        row for row in protocol["conditions"] if row["research_role"] == "confirmatory"
    ]
    runs = {
        row["condition_id"]: row
        for row in run_manifest["runs"]
        if row["research_role"] == "confirmatory"
    }
    if len(conditions) != EXPECTED_CONDITIONS or len(runs) != EXPECTED_CONDITIONS:
        raise AssertionError("confirmatory_condition_count")
    raw_tree_checks: list[dict[str, Any]] = []
    for condition in conditions:
        condition_id = condition["condition_id"]
        directory = ROOT / runs[condition_id]["output_directory"]
        count, digest = tree_sha256(directory)
        expected = sealed[condition_id]
        if count != expected["file_count"] or digest != expected["tree_sha256"]:
            raise AssertionError(f"raw_seal_{condition_id}")
        raw_tree_checks.append(
            {"condition_id": condition_id, "file_count": count, "tree_sha256": digest}
        )

    # This is the single intentional label opening. No fitting, selection or
    # calibration occurs below this point.
    samples: list[dict[str, Any]] = []
    for condition in conditions:
        run = runs[condition["condition_id"]]
        runtime = load_json(ROOT / run["output_directory"] / "step_25_2_runtime.json")
        if len(runtime["frames"]) != EXPECTED_ROWS_PER_CONDITION:
            raise AssertionError(f"frame_count_{condition['condition_id']}")
        samples.extend(
            dataset_builder.build_sample(
                condition=condition,
                run=run,
                runtime=runtime,
                frame=frame,
            )
            for frame in runtime["frames"]
        )
    if len(samples) != EXPECTED_ROWS or len({row["sample_id"] for row in samples}) != EXPECTED_ROWS:
        raise AssertionError("confirmatory_row_count")
    write_jsonl(SAMPLES, samples)

    targets: list[np.ndarray] = []
    zero_predictions: list[np.ndarray] = []
    ridge_predictions: list[np.ndarray] = []
    formal_predictions: list[np.ndarray] = []
    raw_predictions: list[np.ndarray] = []
    condition_ids: list[str] = []
    prediction_rows: list[dict[str, Any]] = []
    accepted_covered = 0
    upstream_reject_preserved = 0
    output_limit_violations = 0
    maximum_axis = 0.0
    maximum_norm = 0.0
    rejection_reasons: dict[str, int] = {}

    for row in samples:
        inference = infer_shadow(model, packet_from_sample(row))
        ridge = ridge_prediction(
            ridge_model,
            row["model_input"]["spatial_temporal_gate_feature_vector"],
        )
        candidate_value = inference["candidate_prediction_yz_mm"]
        candidate = None if candidate_value is None else np.asarray(candidate_value, dtype=np.float64)
        if candidate is not None:
            maximum_axis = max(maximum_axis, float(np.max(np.abs(candidate))))
            maximum_norm = max(maximum_norm, float(np.linalg.norm(candidate)))
            if (
                np.max(np.abs(candidate)) > model["output_limits"]["single_axis_mm"]
                or np.linalg.norm(candidate) > model["output_limits"]["norm_mm"]
            ):
                output_limit_violations += 1
        expert_accept = row["expert_target"]["classification"] == "accept"
        if expert_accept:
            target = np.asarray(row["expert_target"]["correction_yz_mm"], dtype=np.float64)
            targets.append(target)
            zero_predictions.append(np.zeros(2, dtype=np.float64))
            ridge_predictions.append(ridge)
            raw_predictions.append(candidate if candidate is not None else np.zeros(2, dtype=np.float64))
            if inference["decision"] == "accept":
                accepted_covered += 1
                formal_predictions.append(candidate)
            else:
                formal_predictions.append(np.zeros(2, dtype=np.float64))
                reason = str(inference["reason"])
                rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            condition_ids.append(row["group_metadata_not_model_input"]["condition_id"])
        elif inference["decision"] == "reject":
            upstream_reject_preserved += 1

        prediction_rows.append(
            {
                "schema": PREDICTION_SCHEMA,
                "sample_id": row["sample_id"],
                "condition_id": row["group_metadata_not_model_input"]["condition_id"],
                "split": "confirmatory",
                "expert_classification": row["expert_target"]["classification"],
                "expert_target_yz_mm": row["expert_target"]["correction_yz_mm"],
                "zero_prediction_yz_mm": [0.0, 0.0],
                "ridge_prediction_yz_mm": ridge.round(9).tolist(),
                "formal_inference": inference,
            }
        )

    target_array = np.asarray(targets, dtype=np.float64)
    zero_array = np.asarray(zero_predictions, dtype=np.float64)
    ridge_array = np.asarray(ridge_predictions, dtype=np.float64)
    formal_array = np.asarray(formal_predictions, dtype=np.float64)
    raw_array = np.asarray(raw_predictions, dtype=np.float64)
    metrics = {
        "zero_baseline": vector_metrics(target_array, zero_array),
        "ridge_simple_baseline": vector_metrics(target_array, ridge_array),
        "formal_behavior_cloning_gated_policy": vector_metrics(target_array, formal_array),
        "raw_behavior_cloning_candidate_diagnostic": vector_metrics(target_array, raw_array),
    }
    aggregate = {
        "zero_baseline": condition_aggregated_metrics(condition_ids, target_array, zero_array),
        "ridge_baseline": condition_aggregated_metrics(condition_ids, target_array, ridge_array),
        "formal_behavior_cloning": condition_aggregated_metrics(condition_ids, target_array, formal_array),
        "raw_behavior_cloning_candidate_diagnostic": condition_aggregated_metrics(condition_ids, target_array, raw_array),
    }

    valid = next(row for row in samples if row["expert_target"]["classification"] == "accept")
    faults = []
    for fault_id, packet, kwargs in build_fault_packets(model, packet_from_sample(valid)):
        inference = infer_shadow(model, packet, **kwargs)
        faults.append(
            {
                "fault_id": fault_id,
                "decision": inference["decision"],
                "shadow_control_yz_mm": inference["shadow_control_yz_mm"],
                "learned_output_controls_robot": inference["learned_output_controls_robot"],
            }
        )
    relative_gain = relative_improvement(
        metrics["zero_baseline"]["vector_mae_mm"],
        metrics["formal_behavior_cloning_gated_policy"]["vector_mae_mm"],
    )
    valid_count = len(targets)
    rejected_count = EXPECTED_ROWS - valid_count
    acceptance = {
        "all_72_confirmatory_rows_evaluated": len(prediction_rows) == EXPECTED_ROWS,
        "all_expert_accept_samples_covered": accepted_covered == valid_count,
        "all_upstream_rejections_preserved": upstream_reject_preserved == rejected_count,
        "formal_vector_mae_at_most_0p20_mm": metrics["formal_behavior_cloning_gated_policy"]["vector_mae_mm"] <= TEST_VECTOR_MAE_MAX_MM,
        "formal_vector_p95_at_most_0p40_mm": metrics["formal_behavior_cloning_gated_policy"]["vector_p95_mm"] <= TEST_VECTOR_P95_MAX_MM,
        "formal_mae_improves_zero_by_at_least_50_percent": relative_gain >= ZERO_BASELINE_RELATIVE_MAE_IMPROVEMENT_MIN,
        "no_output_limit_violation": output_limit_violations == 0,
        "all_eight_offline_faults_fail_closed": (
            [row["fault_id"] for row in faults] == list(FAULT_IDS)
            and all(
                row["decision"] == "reject"
                and row["shadow_control_yz_mm"] == [0.0, 0.0]
                and not row["learned_output_controls_robot"]
                for row in faults
            )
        ),
        "learned_output_never_controlled_robot": all(
            row["formal_inference"]["shadow_control_yz_mm"] == [0.0, 0.0]
            and not row["formal_inference"]["learned_output_controls_robot"]
            for row in prediction_rows
        ),
        "model_hash_unchanged_during_confirmation": sha256(MODEL) == model_hash_before,
        "old_test_evaluation_unchanged": sha256(OLD_TEST_EVALUATION) == old_test_hash_before,
    }
    write_jsonl(PREDICTIONS, prediction_rows, sort_keys=True)
    result = {
        "schema": EVALUATION_SCHEMA,
        "stage": "learning_remediation_confirmation",
        "step": "25.5",
        "date": "2026-08-01",
        "result": "PASS" if all(acceptance.values()) else "FAIL",
        "confirmatory_opening": {
            "opening_count": 1,
            "post_confirmation_training_selection_calibration_or_threshold_tuning": False,
            "model_sha256_before_open": model_hash_before,
            "model_sha256_after_evaluation": sha256(MODEL),
            "raw_seal_sha256": sha256(RAW_SEAL),
            "raw_tree_checks": raw_tree_checks,
            "sample_index_sha256": sha256(SAMPLES),
            "confirmatory_rows": len(samples),
            "confirmatory_conditions": len(conditions),
        },
        "classification": {
            "expert_accept_rows": valid_count,
            "expert_accept_covered": accepted_covered,
            "expert_accept_fail_closed": valid_count - accepted_covered,
            "upstream_reject_rows": rejected_count,
            "upstream_rejections_preserved": upstream_reject_preserved,
            "valid_rejection_reasons": rejection_reasons,
        },
        "accepted_sample_metrics": {
            **metrics,
            "formal_relative_mae_improvement_over_zero": relative_gain,
            "formal_minus_ridge_vector_mae_mm": round(
                metrics["formal_behavior_cloning_gated_policy"]["vector_mae_mm"]
                - metrics["ridge_simple_baseline"]["vector_mae_mm"],
                6,
            ),
        },
        "condition_aggregated_metrics": aggregate,
        "gate_audit": {
            "maximum_candidate_axis_abs_mm": round(maximum_axis, 9),
            "maximum_candidate_norm_mm": round(maximum_norm, 9),
            "output_limit_violation_count": output_limit_violations,
            "offline_fault_results": faults,
        },
        "acceptance": acceptance,
        "prediction_index_path": PREDICTIONS.relative_to(ROOT).as_posix(),
        "prediction_index_sha256": sha256(PREDICTIONS),
        "old_step_25_4_test_used_for_remediation": False,
        "confirmatory_used_for_fitting_selection_calibration_or_threshold_tuning": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_25_5_CONFIRMATORY_EVALUATION: "
        f"{result['result']} (rows {len(samples)}, valid coverage {accepted_covered}/{valid_count}, "
        f"formal MAE/P95 {metrics['formal_behavior_cloning_gated_policy']['vector_mae_mm']:.6f}/"
        f"{metrics['formal_behavior_cloning_gated_policy']['vector_p95_mm']:.6f} mm, faults 8/8 reject)"
    )
    return 0 if result["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
