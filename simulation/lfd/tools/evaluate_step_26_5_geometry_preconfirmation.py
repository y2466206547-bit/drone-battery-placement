#!/usr/bin/env python3
"""Evaluate the revised Step-26.5 geometry model before confirmation."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_5b_geometry_feature_protocol import REMOVED_FEATURES
from tools import evaluate_step_26_5_preconfirmation as evaluator

RESULTS = ROOT / "results"
evaluator.PROTOCOL = RESULTS / "step_26_5_geometry_feature_protocol.json"
evaluator.MODEL_PATH = RESULTS / "step_26_5_geometry_behavior_cloning_model.json"
evaluator.PREDICTIONS = RESULTS / "step_26_5_geometry_development_shadow_predictions.jsonl"
evaluator.TRAINING = RESULTS / "step_26_5_geometry_training_evaluation.json"
evaluator.OUTPUT = RESULTS / "step_26_5_geometry_preconfirmation_evaluation.json"
evaluator.EXPECTED_REMOVED_FEATURES = tuple(REMOVED_FEATURES)


if __name__ == "__main__":
    raise SystemExit(evaluator.main())
