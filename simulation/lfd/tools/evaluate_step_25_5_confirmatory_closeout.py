#!/usr/bin/env python3
"""Independently recompute the once-opened Step-25.5 confirmation."""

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
RIDGE_MODEL = RESULTS / "step_25_2_ridge_baseline_model.json"
SAMPLES = RESULTS / "step_25_5_confirmatory_samples.jsonl"
PREDICTIONS = RESULTS / "step_25_5_confirmatory_predictions.jsonl"
EVALUATION = RESULTS / "step_25_5_confirmatory_evaluation.json"
OLD_TEST = RESULTS / "step_25_4_sealed_evaluation.json"
OUTPUT = RESULTS / "step_25_5_confirmatory_independent_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    reported = load_json(EVALUATION)
    protocol = load_json(PROTOCOL)
    run_manifest = load_json(RUN_MANIFEST)
    seal = load_json(RAW_SEAL)
    model = load_model(MODEL)
    ridge_model = load_json(RIDGE_MODEL)
    samples = load_jsonl(SAMPLES)
    predictions = load_jsonl(PREDICTIONS)

    require(reported["schema"] == EVALUATION_SCHEMA, "schema")
    require(reported["result"] == "PASS", "reported_pass")
    require(reported["confirmatory_opening"]["opening_count"] == 1, "opened_once")
    require(
        not reported["confirmatory_opening"][
            "post_confirmation_training_selection_calibration_or_threshold_tuning"
        ],
        "no_post_confirmation_tuning",
    )
    require(
        reported["confirmatory_opening"]["model_sha256_before_open"]
        == sha256(MODEL)
        == reported["confirmatory_opening"]["model_sha256_after_evaluation"],
        "frozen_model_hash",
    )
    require(model["role"] == "formal_step_25_5_remediated_behavior_cloning_shadow_policy", "model_role")
    require(sha256(SAMPLES) == reported["confirmatory_opening"]["sample_index_sha256"], "sample_hash")
    require(sha256(PREDICTIONS) == reported["prediction_index_sha256"], "prediction_hash")
    require(len(samples) == len(predictions) == EXPECTED_ROWS, "all_rows")
    require(len({row["sample_id"] for row in samples}) == EXPECTED_ROWS, "unique_sample_ids")
    require(len({row["sample_id"] for row in predictions}) == EXPECTED_ROWS, "unique_prediction_ids")

    conditions = {
        row["condition_id"]: row
        for row in protocol["conditions"]
        if row["research_role"] == "confirmatory"
    }
    runs = {
        row["condition_id"]: row
        for row in run_manifest["runs"]
        if row["research_role"] == "confirmatory"
    }
    sealed = {row["condition_id"]: row for row in seal["conditions"]}
    require(len(conditions) == len(runs) == len(sealed) == EXPECTED_CONDITIONS, "four_conditions")
    rebuilt: dict[str, dict[str, Any]] = {}
    for condition_id in sorted(conditions):
        run = runs[condition_id]
        directory = ROOT / run["output_directory"]
        records = tree_records(directory)
        digest = hashlib.sha256(
            "\n".join(
                f"{item['path']}:{item['size_bytes']}:{item['sha256']}"
                for item in records
            ).encode("utf-8")
        ).hexdigest()
        require(len(records) == sealed[condition_id]["file_count"], f"tree_count_{condition_id}")
        require(digest == sealed[condition_id]["tree_sha256"], f"tree_hash_{condition_id}")
        runtime = load_json(directory / "step_25_2_runtime.json")
        require(len(runtime["frames"]) == 18, f"frame_count_{condition_id}")
        for frame in runtime["frames"]:
            row = dataset_builder.build_sample(
                condition=conditions[condition_id],
                run=run,
                runtime=runtime,
                frame=frame,
            )
            rebuilt[row["sample_id"]] = row
    source = {row["sample_id"]: row for row in samples}
    prediction_map = {row["sample_id"]: row for row in predictions}
    require(source == rebuilt, "rebuilt_sample_index_exact")
    require(set(source) == set(prediction_map), "matching_prediction_ids")

    targets: list[np.ndarray] = []
    zero: list[np.ndarray] = []
    ridge: list[np.ndarray] = []
    formal: list[np.ndarray] = []
    raw: list[np.ndarray] = []
    condition_ids: list[str] = []
    accepted_covered = 0
    upstream_rejections = 0
    for sample_id in sorted(source):
        row = source[sample_id]
        prediction = prediction_map[sample_id]
        inference = infer_shadow(model, packet_from_sample(row))
        require(inference == prediction["formal_inference"], f"inference_{sample_id}")
        ridge_value = ridge_prediction(
            ridge_model,
            row["model_input"]["spatial_temporal_gate_feature_vector"],
        )
        require(ridge_value.round(9).tolist() == prediction["ridge_prediction_yz_mm"], f"ridge_{sample_id}")
        require(
            inference["shadow_control_yz_mm"] == [0.0, 0.0]
            and not inference["learned_output_controls_robot"],
            f"zero_control_{sample_id}",
        )
        if row["expert_target"]["classification"] == "accept":
            target = np.asarray(row["expert_target"]["correction_yz_mm"], dtype=np.float64)
            candidate = np.asarray(inference["candidate_prediction_yz_mm"], dtype=np.float64)
            targets.append(target)
            zero.append(np.zeros(2, dtype=np.float64))
            ridge.append(ridge_value)
            raw.append(candidate)
            formal.append(candidate if inference["decision"] == "accept" else np.zeros(2, dtype=np.float64))
            accepted_covered += inference["decision"] == "accept"
            condition_ids.append(row["group_metadata_not_model_input"]["condition_id"])
        else:
            require(inference["decision"] == "reject", f"preserved_reject_{sample_id}")
            upstream_rejections += 1

    target_array = np.asarray(targets, dtype=np.float64)
    arrays = {
        "zero_baseline": np.asarray(zero, dtype=np.float64),
        "ridge_simple_baseline": np.asarray(ridge, dtype=np.float64),
        "formal_behavior_cloning_gated_policy": np.asarray(formal, dtype=np.float64),
        "raw_behavior_cloning_candidate_diagnostic": np.asarray(raw, dtype=np.float64),
    }
    metrics = {name: vector_metrics(target_array, value) for name, value in arrays.items()}
    require(
        all(metrics[name] == reported["accepted_sample_metrics"][name] for name in metrics),
        "sample_metrics",
    )
    aggregate_names = {
        "zero_baseline": "zero_baseline",
        "ridge_simple_baseline": "ridge_baseline",
        "formal_behavior_cloning_gated_policy": "formal_behavior_cloning",
        "raw_behavior_cloning_candidate_diagnostic": "raw_behavior_cloning_candidate_diagnostic",
    }
    aggregate = {
        output_name: condition_aggregated_metrics(condition_ids, target_array, arrays[input_name])
        for input_name, output_name in aggregate_names.items()
    }
    require(aggregate == reported["condition_aggregated_metrics"], "condition_metrics")
    require(accepted_covered == 51, "full_valid_coverage")
    require(upstream_rejections == 21, "all_upstream_rejections")
    require(
        relative_improvement(
            metrics["zero_baseline"]["vector_mae_mm"],
            metrics["formal_behavior_cloning_gated_policy"]["vector_mae_mm"],
        ) == reported["accepted_sample_metrics"]["formal_relative_mae_improvement_over_zero"],
        "relative_improvement",
    )
    require(all(reported["acceptance"].values()), "all_acceptance_checks")

    valid = next(row for row in source.values() if row["expert_target"]["classification"] == "accept")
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
    require(
        sha256(ROOT / "pick_place_ik.py")
        == sha256(ROOT / "steps/stage_07_eye_in_hand_visual_preentry.py")
        == sha256(ROOT / "steps/experiments/step_24_4_precontact_damped_ik_candidate.py")
        == "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92",
        "frozen_controller_triple",
    )
    require(
        sha256(OLD_TEST) == model["dataset_hashes"]["old_test_evaluation_sha256"],
        "old_test_evaluation_unchanged",
    )
    result = {
        "schema": "step_25_5_confirmatory_independent_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "metrics": metrics,
        "accepted_coverage": accepted_covered,
        "upstream_rejections_preserved": upstream_rejections,
        "offline_faults_rejected": len(faults),
        "formal_step_acceptance": "PASS",
        "confirmatory_opening_count": 1,
        "post_confirmation_tuning": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_25_5_CONFIRMATORY_INDEPENDENT_EVALUATION: PASS "
        f"({len(checks)} checks, coverage {accepted_covered}/51, faults {len(faults)}/8)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
