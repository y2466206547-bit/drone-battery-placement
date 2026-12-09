#!/usr/bin/env python3
"""Train the revised Step-26.5 geometry/temporal allowlist model."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_5b_geometry_feature_protocol import REMOVED_FEATURES
from tools.build_step_25_2_dataset import FEATURE_NAMES
from tools import train_step_26_5_renderer_stable_model as trainer


RESULTS = ROOT / "results"

trainer.PROTOCOL = RESULTS / "step_26_5_geometry_feature_protocol.json"
trainer.MODEL = RESULTS / "step_26_5_geometry_behavior_cloning_model.json"
trainer.PREDICTIONS = RESULTS / "step_26_5_geometry_development_shadow_predictions.jsonl"
trainer.EVALUATION = RESULTS / "step_26_5_geometry_training_evaluation.json"
trainer.REMOVED_FEATURES = tuple(REMOVED_FEATURES)
trainer.EXPECTED_PROTOCOL_STATUS = "frozen_before_revised_training_and_new_confirmation"
trainer.PROTOCOL_REMEDIATION_SECTION = "revised_remediation"
trainer.MODEL_ROLE = "step_26_5_geometry_limited_behavior_cloning_policy"
trainer.FEATURE_REMEDIATION_REASON = (
    "renderer-sensitive connected-component appearance and ranking fields "
    "that do not enter the subpixel rim-center ray-plane estimate"
)
trainer.KEEP_INDICES = tuple(
    index for index, name in enumerate(FEATURE_NAMES)
    if name not in trainer.REMOVED_FEATURES
)
trainer.KEPT_FEATURE_NAMES = [FEATURE_NAMES[index] for index in trainer.KEEP_INDICES]


if __name__ == "__main__":
    raise SystemExit(trainer.main())
