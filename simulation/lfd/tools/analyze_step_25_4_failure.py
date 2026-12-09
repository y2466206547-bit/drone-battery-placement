#!/usr/bin/env python3
"""Diagnose the frozen Step-25.4 negative result without changing the model."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_25_3_behavior_cloning_shadow import load_model
from steps.experiments.step_25_4_sealed_shadow_evaluation import vector_metrics

RESULTS = ROOT / "results"
MODEL = RESULTS / "step_25_3_behavior_cloning_model.json"
SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
PREDICTIONS = RESULTS / "step_25_4_shadow_predictions.jsonl"
OUTPUT = RESULTS / "step_25_4_failure_analysis.json"


def main() -> int:
    model = load_model(MODEL)
    source = {
        row["sample_id"]: row
        for row in (
            json.loads(line)
            for line in SAMPLES.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    predictions = [
        json.loads(line)
        for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    targets: list[np.ndarray] = []
    raw_candidates: list[np.ndarray] = []
    accepted_targets: list[np.ndarray] = []
    accepted_candidates: list[np.ndarray] = []
    rejection_reasons: Counter[str] = Counter()
    rejection_conditions: dict[str, Counter[str]] = defaultdict(Counter)
    ood_drivers: Counter[str] = Counter()
    mean = np.asarray(model["normalization"]["mean"], dtype=np.float64)
    scale = np.asarray(model["normalization"]["scale"], dtype=np.float64)
    support = np.asarray(
        model["ood_gate"]["training_support_abs_z"], dtype=np.float64
    )
    for prediction in predictions:
        if prediction["expert_classification"] != "accept":
            continue
        inference = prediction["formal_inference"]
        target = np.asarray(prediction["expert_target_yz_mm"], dtype=np.float64)
        candidate = np.asarray(
            inference["candidate_prediction_yz_mm"], dtype=np.float64
        )
        targets.append(target)
        raw_candidates.append(candidate)
        if inference["decision"] == "accept":
            accepted_targets.append(target)
            accepted_candidates.append(candidate)
            continue
        reason = inference["reason"]
        condition = prediction["condition_id"]
        rejection_reasons[reason] += 1
        rejection_conditions[condition][reason] += 1
        if reason == "ood_support":
            feature = np.asarray(
                source[prediction["sample_id"]]["model_input"][
                    "spatial_temporal_gate_feature_vector"
                ],
                dtype=np.float64,
            )
            ratio = np.abs((feature - mean) / scale) / np.maximum(support, 1e-12)
            ood_drivers[model["feature_names"][int(np.argmax(ratio))]] += 1

    raw = vector_metrics(
        np.asarray(targets, dtype=np.float64),
        np.asarray(raw_candidates, dtype=np.float64),
    )
    covered = vector_metrics(
        np.asarray(accepted_targets, dtype=np.float64),
        np.asarray(accepted_candidates, dtype=np.float64),
    )
    result: dict[str, Any] = {
        "schema": "step_25_4_failure_analysis_v1",
        "date": "2026-08-01",
        "role": "post_test_diagnosis_only_not_model_selection_or_tuning",
        "frozen_model_changed": False,
        "thresholds_changed": False,
        "test_reused_as_new_validation_set": False,
        "accepted_expert_rows": len(targets),
        "gated_accept_rows": len(accepted_targets),
        "gated_reject_rows": len(targets) - len(accepted_targets),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "rejection_conditions": {
            key: dict(sorted(value.items()))
            for key, value in sorted(rejection_conditions.items())
        },
        "ood_dominant_features": dict(sorted(ood_drivers.items())),
        "diagnostic_raw_candidate_metrics_all_51": raw,
        "accepted_candidate_metrics_45_only": covered,
        "interpretation": (
            "The candidate regressor generalized, but the frozen uncertainty/OOD "
            "calibration rejected six valid samples. Fail-closed zero substitution "
            "caused the formal gated P95 failure; this diagnosis cannot justify "
            "post-test threshold relaxation."
        ),
        "required_remediation": (
            "Collect a new development-only boundary set, recalibrate or retrain "
            "without fitting to the opened test, then evaluate once on a newly "
            "generated confirmatory holdout."
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_25_4_FAILURE_ANALYSIS: PASS "
        f"(raw candidate MAE/P95 {raw['vector_mae_mm']:.6f}/"
        f"{raw['vector_p95_mm']:.6f} mm; rejects {len(targets) - len(accepted_targets)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
