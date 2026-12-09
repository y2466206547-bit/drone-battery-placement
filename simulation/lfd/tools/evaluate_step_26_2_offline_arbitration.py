#!/usr/bin/env python3
"""Replay Step-25.5 confirmation through the Step-26.2 zero-motion arbiter."""

from __future__ import annotations

import copy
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
from steps.experiments.step_26_2_limited_preentry_arbiter import (
    arbitrate_limited_preentry,
)


RESULTS = ROOT / "results"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"
SAMPLES = RESULTS / "step_25_5_confirmatory_samples.jsonl"
RUN_MANIFEST = RESULTS / "step_25_5_collection_run_manifest.json"
PROTOCOL = RESULTS / "step_26_1_limited_closed_loop_protocol.json"
REPLAY = RESULTS / "step_26_2_offline_arbitration_replay.json"
OUTPUT = RESULTS / "step_26_2_offline_arbitration_evaluation.json"


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(path)
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    model = load_model(MODEL)
    protocol = load_json(PROTOCOL)
    samples = load_jsonl(SAMPLES)
    run_manifest = load_json(RUN_MANIFEST)
    require(protocol["status"] == "frozen_before_learned_control_integration", "protocol_frozen")
    require(sha256(MODEL) == protocol["immutable_inputs"]["model_sha256"], "model_hash")
    require(len(samples) == 72, "all_confirmation_rows")
    by_condition: dict[str, list[dict[str, Any]]] = {}
    for row in samples:
        by_condition.setdefault(row["group_metadata_not_model_input"]["condition_id"], []).append(row)
    require(len(by_condition) == 4, "four_confirmation_conditions")
    runs = {row["condition_id"]: row for row in run_manifest["runs"] if row["research_role"] == "confirmatory"}
    require(set(runs) == set(by_condition), "matching_runtime_conditions")

    condition_results = []
    for condition_id in sorted(by_condition):
        rows = sorted(by_condition[condition_id], key=lambda row: row["group_metadata_not_model_input"]["sequence_id"])
        runtime = load_json(ROOT / runs[condition_id]["output_directory"] / "step_25_2_runtime.json")
        application = runtime["visual_preentry_application"]
        frame_inferences = [
            {
                "sequence_id": row["group_metadata_not_model_input"]["sequence_id"],
                "inference": infer_shadow(model, packet_from_sample(row)),
            }
            for row in rows
        ]
        arbitration = arbitrate_limited_preentry(
            analytical_accepted=bool(application["accepted"]),
            analytical_correction_yz_mm=application["aggregated_correction_yz_mm"],
            consensus_inlier_sequence_ids=application["consensus_inlier_sequence_ids"],
            frame_inferences=frame_inferences,
            integration_enabled=False,
        )
        require(arbitration["learned_authority_granted"], f"authority_{condition_id}")
        require(arbitration["learned_control_event_count"] == 0, f"zero_event_{condition_id}")
        require(arbitration["learned_control_applied_yz_mm"] == [0.0, 0.0], f"zero_command_{condition_id}")
        require(not arbitration["learned_output_controls_robot"], f"zero_control_{condition_id}")
        require(arbitration["eligible_consensus_frame_count"] >= 10, f"frames_{condition_id}")
        require(arbitration["maximum_learned_frame_residual_mm"] <= 0.20, f"dispersion_{condition_id}")
        require(arbitration["learned_expert_disagreement_mm"] <= 0.30, f"disagreement_{condition_id}")
        condition_results.append({"condition_id": condition_id, "arbitration": arbitration})

    valid = next(row for row in samples if row["expert_target"]["classification"] == "accept")
    valid_inference = infer_shadow(model, packet_from_sample(valid))
    base_sequences = list(range(10))
    base_inferences = [
        {"sequence_id": sequence_id, "inference": copy.deepcopy(valid_inference)}
        for sequence_id in base_sequences
    ]
    analytical = valid["expert_target"]["correction_yz_mm"]
    fault_results = []

    def fault(name: str, **kwargs: Any) -> None:
        result = arbitrate_limited_preentry(
            analytical_accepted=kwargs.pop("analytical_accepted", True),
            analytical_correction_yz_mm=kwargs.pop("analytical_correction_yz_mm", analytical),
            consensus_inlier_sequence_ids=kwargs.pop("consensus_inlier_sequence_ids", base_sequences),
            frame_inferences=kwargs.pop("frame_inferences", copy.deepcopy(base_inferences)),
            integration_enabled=True,
        )
        require(not result["learned_authority_granted"], f"fault_revoke_{name}")
        require(result["learned_control_applied_yz_mm"] == [0.0, 0.0], f"fault_zero_{name}")
        require(not result["learned_output_controls_robot"], f"fault_no_control_{name}")
        fault_results.append({"fault_id": name, "result": result})

    fault("analytical_reject", analytical_accepted=False)
    fault("malformed_analytical", analytical_correction_yz_mm=[float("nan"), 0.0])
    fault("insufficient_frames", consensus_inlier_sequence_ids=list(range(9)))
    fault("missing_inference", frame_inferences=base_inferences[:-1])
    rejected = copy.deepcopy(base_inferences)
    rejected[0]["inference"]["decision"] = "reject"
    rejected[0]["inference"]["reason"] = "injected_model_reject"
    fault("model_reject", frame_inferences=rejected)
    malformed = copy.deepcopy(base_inferences)
    malformed[0]["inference"]["candidate_prediction_yz_mm"] = [None, 0.0]
    fault("malformed_candidate", frame_inferences=malformed)
    dispersed = copy.deepcopy(base_inferences)
    dispersed[0]["inference"]["candidate_prediction_yz_mm"] = [0.8, 0.8]
    fault("excessive_dispersion", frame_inferences=dispersed)
    axis = copy.deepcopy(base_inferences)
    for row in axis:
        row["inference"]["candidate_prediction_yz_mm"] = [0.91, 0.0]
    fault("strict_axis_limit", frame_inferences=axis)
    norm = copy.deepcopy(base_inferences)
    for row in norm:
        row["inference"]["candidate_prediction_yz_mm"] = [0.75, 0.75]
    fault("strict_norm_limit", frame_inferences=norm)
    disagreement = copy.deepcopy(base_inferences)
    for row in disagreement:
        row["inference"]["candidate_prediction_yz_mm"] = [-0.8, -0.8]
    fault("expert_disagreement", frame_inferences=disagreement)

    model_faults = []
    for fault_id, packet, kwargs in build_fault_packets(model, packet_from_sample(valid)):
        inference = infer_shadow(model, packet, **kwargs)
        rows = copy.deepcopy(base_inferences)
        rows[0]["inference"] = inference
        result = arbitrate_limited_preentry(
            analytical_accepted=True,
            analytical_correction_yz_mm=analytical,
            consensus_inlier_sequence_ids=base_sequences,
            frame_inferences=rows,
            integration_enabled=True,
        )
        require(not result["learned_authority_granted"], f"model_fault_revoke_{fault_id}")
        require(result["learned_control_applied_yz_mm"] == [0.0, 0.0], f"model_fault_zero_{fault_id}")
        model_faults.append({"fault_id": fault_id, "arbitration": result})
    require([row["fault_id"] for row in model_faults] == list(FAULT_IDS), "all_eight_model_faults")
    controller_hashes = [
        sha256(ROOT / "steps/stage_07_eye_in_hand_visual_preentry.py"),
        sha256(ROOT / "steps/experiments/step_24_4_precontact_damped_ik_candidate.py"),
    ]
    require(len(set(controller_hashes)) == 1 == len({protocol["immutable_inputs"]["controller_sha256"]}), "controller_hash_set")
    require(controller_hashes[0] == protocol["immutable_inputs"]["controller_sha256"], "controller_unchanged")

    replay = {
        "schema": "step_26_2_offline_arbitration_replay_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "condition_results": condition_results,
        "arbiter_fault_results": fault_results,
        "model_fault_results": model_faults,
        "confirmation_rows_replayed": len(samples),
        "condition_authorizations": sum(row["arbitration"]["learned_authority_granted"] for row in condition_results),
        "actual_learned_control_events": 0,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    REPLAY.write_text(json.dumps(replay, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    evaluation = {
        "schema": "step_26_2_offline_arbitration_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "confirmation_rows_replayed": 72,
        "condition_authorizations": "4/4",
        "arbiter_faults_rejected": len(fault_results),
        "model_faults_rejected": len(model_faults),
        "controller_modified": False,
        "learned_output_controls_robot": False,
        "next_gate": "implement_explicit_opt_in_integration_candidate_without_changing_frozen_controller",
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_26_2_OFFLINE_ARBITRATION: PASS "
        f"({len(checks)} checks, 72 rows, 4/4 authorizations, "
        f"faults {len(fault_results)}+{len(model_faults)}, robot control 0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
