#!/usr/bin/env python3
"""Independently recompute the sealed Step-25.4 shadow closeout."""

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
from steps.experiments.step_25_4_sealed_shadow_evaluation import (
    EVALUATION_SCHEMA,
    condition_aggregated_metrics,
    relative_improvement,
    ridge_prediction,
    vector_metrics,
)

RESULTS = ROOT / "results"
SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
MODEL = RESULTS / "step_25_3_behavior_cloning_model.json"
RIDGE_MODEL = RESULTS / "step_25_2_ridge_baseline_model.json"
PREDICTIONS = RESULTS / "step_25_4_shadow_predictions.jsonl"
EVALUATION = RESULTS / "step_25_4_sealed_evaluation.json"
OUTPUT = RESULTS / "step_25_4_independent_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def main() -> int:
    checks: list[str] = []

    def require(condition: bool, name: str) -> None:
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    model = load_model(MODEL)
    ridge_model = load_json(RIDGE_MODEL)
    reported = load_json(EVALUATION)
    source_rows = {
        row["sample_id"]: row
        for row in (
            json.loads(line)
            for line in SAMPLES.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if row["group_metadata_not_model_input"]["split"] == "test"
    }
    predictions = [
        json.loads(line)
        for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(reported["schema"] == EVALUATION_SCHEMA, "evaluation_schema")
    require(reported["sealed_test_opening"]["opening_count"] == 1, "opened_once")
    require(
        not reported["sealed_test_opening"][
            "post_test_training_or_threshold_tuning"
        ],
        "no_post_test_tuning",
    )
    require(
        reported["sealed_test_opening"]["model_sha256_before_open"]
        == sha256(MODEL)
        == reported["sealed_test_opening"]["model_sha256_after_evaluation"],
        "frozen_model_hash",
    )
    require(len(source_rows) == len(predictions) == 72, "all_test_rows")
    require(len({row["sample_id"] for row in predictions}) == 72, "unique_predictions")
    require(set(source_rows) == {row["sample_id"] for row in predictions}, "matching_ids")
    require(sha256(PREDICTIONS) == reported["prediction_index_sha256"], "prediction_hash")

    targets: list[np.ndarray] = []
    zero: list[np.ndarray] = []
    ridge: list[np.ndarray] = []
    formal: list[np.ndarray] = []
    condition_ids: list[str] = []
    accepted_covered = 0
    upstream_rejects = 0
    for prediction in predictions:
        source = source_rows[prediction["sample_id"]]
        recomputed = infer_shadow(model, packet_from_sample(source))
        require(recomputed == prediction["formal_inference"], f"formal_{prediction['sample_id']}")
        ridge_recomputed = ridge_prediction(
            ridge_model,
            source["model_input"]["spatial_temporal_gate_feature_vector"],
        ).round(9).tolist()
        require(ridge_recomputed == prediction["ridge_prediction_yz_mm"], f"ridge_{prediction['sample_id']}")
        require(
            recomputed["shadow_control_yz_mm"] == [0.0, 0.0]
            and not recomputed["learned_output_controls_robot"],
            f"zero_control_{prediction['sample_id']}",
        )
        if source["expert_target"]["classification"] == "accept":
            targets.append(np.asarray(source["expert_target"]["correction_yz_mm"], dtype=np.float64))
            zero.append(np.zeros(2, dtype=np.float64))
            ridge.append(np.asarray(ridge_recomputed, dtype=np.float64))
            if recomputed["decision"] == "accept":
                accepted_covered += 1
                formal.append(np.asarray(recomputed["candidate_prediction_yz_mm"], dtype=np.float64))
            else:
                formal.append(np.zeros(2, dtype=np.float64))
            condition_ids.append(source["group_metadata_not_model_input"]["condition_id"])
        else:
            require(recomputed["decision"] == "reject", f"reject_{prediction['sample_id']}")
            upstream_rejects += 1

    target_array = np.asarray(targets, dtype=np.float64)
    zero_array = np.asarray(zero, dtype=np.float64)
    ridge_array = np.asarray(ridge, dtype=np.float64)
    formal_array = np.asarray(formal, dtype=np.float64)
    metrics = {
        "zero_baseline": vector_metrics(target_array, zero_array),
        "ridge_simple_baseline": vector_metrics(target_array, ridge_array),
        "formal_behavior_cloning_gated_policy": vector_metrics(target_array, formal_array),
    }
    require(metrics == {
        key: reported["accepted_sample_metrics"][key] for key in metrics
    }, "sample_metrics")
    aggregate = {
        "zero_baseline": condition_aggregated_metrics(condition_ids, target_array, zero_array),
        "ridge_baseline": condition_aggregated_metrics(condition_ids, target_array, ridge_array),
        "formal_behavior_cloning": condition_aggregated_metrics(condition_ids, target_array, formal_array),
    }
    require(aggregate == reported["condition_aggregated_metrics"], "condition_metrics")
    require(accepted_covered == 45 and upstream_rejects == 21, "coverage_and_rejects")
    require(
        relative_improvement(
            metrics["zero_baseline"]["vector_mae_mm"],
            metrics["formal_behavior_cloning_gated_policy"]["vector_mae_mm"],
        )
        == reported["accepted_sample_metrics"][
            "formal_relative_mae_improvement_over_zero"
        ],
        "relative_improvement",
    )

    valid = next(
        row for row in source_rows.values() if row["expert_target"]["classification"] == "accept"
    )
    faults = []
    for fault_id, packet, kwargs in build_fault_packets(model, packet_from_sample(valid)):
        inference = infer_shadow(model, packet, **kwargs)
        require(
            inference["decision"] == "reject"
            and inference["shadow_control_yz_mm"] == [0.0, 0.0],
            f"fault_{fault_id}",
        )
        faults.append(fault_id)
    require(faults == list(FAULT_IDS), "all_eight_faults")
    failed_acceptance = {
        name for name, passed in reported["acceptance"].items() if not passed
    }
    require(
        failed_acceptance
        == {
            "all_51_expert_accept_samples_covered",
            "formal_vector_p95_at_most_0p40_mm",
        },
        "exact_failed_acceptance_checks",
    )
    require(reported["result"] == "FAIL", "reported_negative_result")
    require(
        sha256(ROOT / "pick_place_ik.py")
        == sha256(ROOT / "steps/stage_07_eye_in_hand_visual_preentry.py")
        == sha256(ROOT / "steps/experiments/step_24_4_precontact_damped_ik_candidate.py")
        == "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92",
        "frozen_controller_triple",
    )
    result = {
        "schema": "step_25_4_independent_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "checks": checks,
        "metrics": metrics,
        "formal_step_acceptance": "FAIL",
        "accepted_coverage": accepted_covered,
        "upstream_rejections_preserved": upstream_rejects,
        "offline_faults_rejected": len(faults),
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_25_4_INDEPENDENT_EVALUATION: PASS "
        f"({len(checks)} checks, coverage {accepted_covered}/51, faults 8/8)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
