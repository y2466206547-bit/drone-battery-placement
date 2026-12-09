#!/usr/bin/env python3
"""Runtime-only bridge from truth-isolated wrist records to Step-26 arbiter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from steps.experiments.step_25_3_behavior_cloning_shadow import (
    infer_shadow,
    load_model,
)
from steps.experiments.step_26_1_limited_closed_loop_protocol import MODEL_SHA256
from steps.experiments.step_26_5c_geometry_model_freeze import (
    MODEL_SHA256 as STEP_26_5_GEOMETRY_MODEL_SHA256,
)
from tools.build_step_25_2_dataset import FEATURE_NAMES, feature_vector


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_limited_model(path: Path) -> dict[str, Any]:
    """Load only an exact model frozen by a Step-26 control protocol."""

    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    digest = sha256(resolved)
    if digest not in {MODEL_SHA256, STEP_26_5_GEOMETRY_MODEL_SHA256}:
        raise ValueError("Limited-control model hash differs from Step-26 freezes")
    model = load_model(resolved)
    if any(name not in FEATURE_NAMES for name in model["feature_names"]):
        raise ValueError("Limited-control model requests an unknown runtime feature")
    return model


def infer_runtime_records(
    model: dict[str, Any],
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Verify target-free assets and infer each already captured runtime record."""

    results = []
    last_sequence_id: int | None = None
    for record in sorted(records, key=lambda row: int(row["sequence_id"])):
        sequence_id = int(record["sequence_id"])
        sensor_path = Path(record["sensor_frame_path"]).resolve()
        sensor = json.loads(sensor_path.read_text(encoding="utf-8"))
        rgb_path = Path(sensor["rgb_path"]).resolve()
        depth_path = Path(sensor["depth_path"]).resolve()
        truth_isolation_valid = sensor.get("truth_isolation") == {
            "contains_projected_targets": False,
            "contains_runtime_object_pose": False,
            "intended_use": "vision_inference_input",
        }
        rgb_valid = (
            rgb_path.is_file()
            and sha256(rgb_path) == sensor.get("rgb_sha256") == record.get("rgb_sha256")
        )
        depth_valid = (
            depth_path.is_file()
            and sha256(depth_path) == sensor.get("depth_sha256") == record.get("depth_sha256")
        )
        full_feature_vector = feature_vector(record, sensor)
        full_feature_index = {
            name: index for index, name in enumerate(FEATURE_NAMES)
        }
        packet = {
            "feature_vector": [
                full_feature_vector[full_feature_index[name]]
                for name in model["feature_names"]
            ],
            "sequence_id": sequence_id,
            "observation_age_ms": record["temporal"]["observation_age_ms"],
            "rgb_available_and_hash_valid": bool(rgb_valid and truth_isolation_valid),
            "depth_available_and_hash_valid": bool(depth_valid and truth_isolation_valid),
            "asset_shape_and_dtype_valid": bool(
                sensor.get("image_size_wh") == [640, 480]
                and len(sensor.get("intrinsics_px", [])) == 3
            ),
        }
        inference = infer_shadow(
            model,
            packet,
            last_sequence_id=last_sequence_id,
        )
        results.append({"sequence_id": sequence_id, "inference": inference})
        last_sequence_id = sequence_id
    return results


__all__ = ["infer_runtime_records", "load_frozen_limited_model"]
