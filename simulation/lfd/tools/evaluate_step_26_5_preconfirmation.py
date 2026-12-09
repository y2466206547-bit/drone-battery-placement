#!/usr/bin/env python3
"""Independently evaluate Step-26.5 before opening new GUI confirmation."""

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
    sha256,
)
from steps.experiments.step_26_2_limited_preentry_arbiter import arbitrate_limited_preentry
from steps.experiments.step_26_5_gui_consistency_protocol import (
    CONFIRMATORY_CONDITIONS,
    REMOVED_FEATURE,
)
from tools.build_step_25_2_dataset import FEATURE_NAMES, feature_vector
from tools import train_step_25_3_behavior_cloning as base
from tools import train_step_25_5_remediated_model as prior

RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_26_5_gui_consistency_protocol.json"
MODEL_PATH = RESULTS / "step_26_5_renderer_stable_behavior_cloning_model.json"
PREDICTIONS = RESULTS / "step_26_5_development_shadow_predictions.jsonl"
TRAINING = RESULTS / "step_26_5_training_evaluation.json"
DIAGNOSTIC = RESULTS / "step_26_5_gui_domain_diagnostic.json"
OUTPUT = RESULTS / "step_26_5_preconfirmation_evaluation.json"
EXPECTED_REMOVED_FEATURES = (REMOVED_FEATURE,)
STEP_26_4_MANIFEST = RESULTS / "step_26_4_paired_gpu_run_manifest.json"
STEP_26_4_EVALUATION = RESULTS / "step_26_4_paired_gpu_evaluation.json"
EXPECTED_STEP_26_4_MANIFEST_SHA256 = "4917b96dd70d786df59d4b0125f792715128c82e7a3394451ffd718a3246d3af"
EXPECTED_STEP_26_4_EVALUATION_SHA256 = "41373babaea4a7a62def95ffec5dc5ff05421a68639799027fa8006bddbb4347"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def model_packet_for(model: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    model_input = row["model_input"]
    full = model_input["spatial_temporal_gate_feature_vector"]
    index = [FEATURE_NAMES.index(name) for name in model["feature_names"]]
    return {
        "feature_vector": [full[i] for i in index],
        "sequence_id": model_input["sequence_id"],
        "observation_age_ms": model_input["observation_age_ms"],
        "rgb_available_and_hash_valid": True,
        "depth_available_and_hash_valid": True,
        "asset_shape_and_dtype_valid": True,
    }


def runtime_inferences(model: dict[str, Any], runtime_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runtime = load_json(runtime_path)
    kept_index = [FEATURE_NAMES.index(name) for name in model["feature_names"]]
    results = []
    last_sequence_id: int | None = None
    for frame in sorted(runtime["frames"], key=lambda row: int(row["sequence_id"])):
        sensor_path = Path(frame["sensor_frame_path"])
        sensor = load_json(sensor_path)
        full = feature_vector(frame, sensor)
        packet = {
            "feature_vector": [full[index] for index in kept_index],
            "sequence_id": frame["sequence_id"],
            "observation_age_ms": frame["temporal"]["observation_age_ms"],
            "rgb_available_and_hash_valid": True,
            "depth_available_and_hash_valid": True,
            "asset_shape_and_dtype_valid": True,
        }
        inference = infer_shadow(model, packet, last_sequence_id=last_sequence_id)
        results.append({"sequence_id": int(frame["sequence_id"]), "inference": inference})
        last_sequence_id = int(frame["sequence_id"])
    return runtime, results


def arbitration_for(model: dict[str, Any], runtime_path: Path) -> dict[str, Any]:
    runtime, inferences = runtime_inferences(model, runtime_path)
    application = runtime["visual_preentry_application"]
    return arbitrate_limited_preentry(
        analytical_accepted=bool(application["accepted"]),
        analytical_correction_yz_mm=application["aggregated_correction_yz_mm"],
        consensus_inlier_sequence_ids=application["consensus_inlier_sequence_ids"],
        frame_inferences=inferences,
        integration_enabled=True,
    )


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite frozen evaluation: {OUTPUT}")
    checks: list[str] = []

    def require(value: bool, name: str) -> None:
        if not value:
            raise AssertionError(name)
        checks.append(name)

    protocol = load_json(PROTOCOL)
    model = load_model(MODEL_PATH)
    training = load_json(TRAINING)
    diagnostic = load_json(DIAGNOSTIC)
    protocol_conditions = protocol.get("new_gui_confirmation", {}).get(
        "conditions", protocol.get("unchanged_confirmation_conditions")
    )
    require(protocol_conditions == [dict(row) for row in CONFIRMATORY_CONDITIONS], "confirmation_conditions_frozen")
    require(protocol.get("new_confirmation_opened_at_protocol_freeze", protocol.get("new_confirmation_opened_at_freeze")) is False, "confirmation_unopened_at_freeze")
    require(len(model["feature_names"]) == len(FEATURE_NAMES) - len(EXPECTED_REMOVED_FEATURES), "feature_count")
    require(all(name not in model["feature_names"] for name in EXPECTED_REMOVED_FEATURES), "renderer_features_removed")
    require(model["feature_remediation"]["removed_features"] == list(EXPECTED_REMOVED_FEATURES), "removed_feature_contract")
    require(model["feature_remediation"]["score_clipped"] is False, "no_score_clipping")
    require(model["feature_remediation"]["renderer_specific_override"] is False, "no_renderer_override")
    require(model["training_contract"]["old_test_feature_or_label_used"] is False, "old_test_unused")
    require(model["training_contract"]["old_confirmatory_feature_or_label_used"] is False, "old_confirmation_unused")
    require(model["training_contract"]["gui_diagnostic_feature_or_label_used"] is False, "gui_diagnostic_unused_for_training")
    require(model["training_contract"]["new_gui_confirmation_opened"] is False, "new_confirmation_unopened")
    require(training["result"] == "PASS" and training["model_sha256"] == sha256(MODEL_PATH), "training_result_and_model_hash")
    require(training["accepted_coverage"] == {"train": 225, "validation": 77}, "full_accept_coverage")
    require(training["preserved_rejections"] == 130, "all_development_rejections_preserved")

    records, _ = prior.load_rows()
    stored = {
        row["sample_id"]: row
        for row in (
            json.loads(line)
            for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    require(len(stored) == len(records) == 432, "prediction_count_432")
    targets: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    candidates: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    fault_source: dict[str, Any] | None = None
    for row, split, _ in records:
        recomputed = infer_shadow(model, model_packet_for(model, row))
        require(recomputed == stored[row["sample_id"]]["inference"], f"prediction_{row['sample_id']}")
        if row["expert_target"]["classification"] == "accept":
            require(recomputed["decision"] == "accept", f"coverage_{row['sample_id']}")
            targets[split].append(np.asarray(row["expert_target"]["correction_yz_mm"], dtype=float))
            candidates[split].append(np.asarray(recomputed["candidate_prediction_yz_mm"], dtype=float))
            fault_source = fault_source or row
        else:
            require(recomputed["decision"] == "reject", f"rejection_{row['sample_id']}")
    recomputed_metrics = {
        split: base.metrics(np.asarray(targets[split]), np.asarray(candidates[split]))
        for split in ("train", "validation")
    }
    require(recomputed_metrics["train"] == training["train"], "train_metrics")
    require(recomputed_metrics["validation"] == training["validation"], "validation_metrics")
    require(fault_source is not None, "fault_source")
    faults = []
    for fault_id, packet, kwargs in build_fault_packets(model, model_packet_for(model, fault_source)):
        result = infer_shadow(model, packet, **kwargs)
        require(result["decision"] == "reject", f"fault_reject_{fault_id}")
        require(result["shadow_control_yz_mm"] == [0.0, 0.0], f"fault_zero_{fault_id}")
        faults.append(fault_id)
    require(faults == list(FAULT_IDS), "eight_faults")

    gui_replays = []
    for row in diagnostic["runs"]:
        runtime_path = RESULTS / "step_26_5_gui_diagnostic_runtime" / f"{row['diagnostic_id']}.json"
        decision = arbitration_for(model, runtime_path)
        require(decision["learned_authority_granted"] is True, f"gui_grant_{row['diagnostic_id']}")
        require(decision["learned_control_event_count"] == 1, f"gui_event_{row['diagnostic_id']}")
        require(decision["learned_expert_disagreement_mm"] <= 0.30, f"gui_disagreement_{row['diagnostic_id']}")
        gui_replays.append({"diagnostic_id": row["diagnostic_id"], "arbitration": decision})

    headless_manifest = load_json(STEP_26_4_MANIFEST)
    headless_replays = []
    learned_runs = [row for row in headless_manifest["runs"] if row["arm"] == "limited_learned"]
    require(len(learned_runs) == 4, "four_historical_headless_learned_runs")
    for row in learned_runs:
        runtime_path = ROOT / row["output_directory"] / "step_26_runtime.json"
        decision = arbitration_for(model, runtime_path)
        require(decision["learned_authority_granted"] is True, f"headless_grant_{row['condition_id']}")
        require(decision["learned_control_event_count"] == 1, f"headless_event_{row['condition_id']}")
        headless_replays.append({"condition_id": row["condition_id"], "arbitration": decision})
    require(sha256(STEP_26_4_MANIFEST) == EXPECTED_STEP_26_4_MANIFEST_SHA256, "step_26_4_manifest_immutable")
    require(sha256(STEP_26_4_EVALUATION) == EXPECTED_STEP_26_4_EVALUATION_SHA256, "step_26_4_evaluation_immutable")
    require(not (RESULTS / "step_26_5_gui_confirmatory_run_manifest.json").exists(), "new_confirmation_manifest_absent")
    require(not (RESULTS / "step_26_5_gui_confirmatory_raw").exists(), "new_confirmation_raw_absent")

    output = {
        "schema": "step_26_5_preconfirmation_evaluation_v1",
        "date": "2026-08-01",
        "result": "PASS",
        "check_count": len(checks),
        "model_sha256": sha256(MODEL_PATH),
        "protocol_sha256": sha256(PROTOCOL),
        "metrics": recomputed_metrics,
        "development_accept_coverage": {"train": len(targets["train"]), "validation": len(targets["validation"])},
        "development_rejections_preserved": sum(row[0]["expert_target"]["classification"] != "accept" for row in records),
        "offline_faults_rejected": len(faults),
        "gui_development_replays": gui_replays,
        "historical_headless_replays": headless_replays,
        "gui_development_authorizations": sum(row["arbitration"]["learned_authority_granted"] for row in gui_replays),
        "historical_headless_authorizations": sum(row["arbitration"]["learned_authority_granted"] for row in headless_replays),
        "new_gui_confirmation_opened": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_26_5_PRECONFIRMATION: PASS "
        f"({len(checks)} checks, GUI diagnostics 2/2 authorize, historical headless 4/4 authorize, confirmation unopened)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
