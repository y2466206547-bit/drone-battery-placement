#!/usr/bin/env python3
"""Evaluate a saved Step 23.6 shadow prediction against simulation truth."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


FRAME_LABEL = "old_battery_pregrasp_observation"
MAX_COMPONENT_ERROR_MM = 0.50
MAX_NORM_ERROR_MM = 0.65


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nominal_audit", type=Path)
    parser.add_argument("query_audit", type=Path)
    parser.add_argument("saved_prediction", type=Path)
    parser.add_argument("output_path", type=Path)
    args = parser.parse_args()

    prediction = _load_json(args.saved_prediction)
    # Truth is intentionally opened only after the prediction already exists.
    nominal_audit = _load_json(args.nominal_audit)
    query_audit = _load_json(args.query_audit)
    nominal_target = nominal_audit["frames"][FRAME_LABEL]["targets"][
        "old_battery_center"
    ]
    query_target = query_audit["frames"][FRAME_LABEL]["targets"][
        "old_battery_center"
    ]
    true_xy_m = (
        np.asarray(query_target["world_position_m"], dtype=float)[:2]
        - np.asarray(nominal_target["world_position_m"], dtype=float)[:2]
    )
    predicted_xy_m = (
        np.asarray(
            prediction["suggested_correction_world_xy_mm"], dtype=float
        )
        / 1000.0
    )
    error_mm = (predicted_xy_m - true_xy_m) * 1000.0
    error_norm_mm = float(np.linalg.norm(error_mm))
    gates = {
        "prediction_was_saved_before_truth_evaluation": (
            args.saved_prediction.is_file()
        ),
        "prediction_declares_truth_isolation": bool(
            prediction["truth_isolation"]["inference_opened_audit_file"] is False
            and prediction["truth_isolation"]["runtime_object_pose_used"] is False
            and prediction["truth_isolation"]["projected_target_used"] is False
        ),
        "shadow_prediction_accepted": bool(
            prediction["accepted_for_future_contact_free_use"]
        ),
        "control_unchanged": bool(
            prediction["applied_to_control"] is False
            and np.allclose(
                prediction["applied_control_correction_world_m"],
                np.zeros(3),
            )
        ),
        "component_error_bounded": bool(
            np.all(np.abs(error_mm) <= MAX_COMPONENT_ERROR_MM)
        ),
        "norm_error_bounded": bool(error_norm_mm <= MAX_NORM_ERROR_MM),
    }
    result = {
        "step": "23.6",
        "evaluation_mode": "post_prediction_simulation_truth_only",
        "source_hashes": {
            "nominal_audit_sha256": _sha256(args.nominal_audit),
            "query_audit_sha256": _sha256(args.query_audit),
            "saved_prediction_sha256": _sha256(args.saved_prediction),
        },
        "true_old_battery_displacement_world_xy_mm": np.round(
            true_xy_m * 1000.0, 4
        ).tolist(),
        "predicted_displacement_world_xy_mm": np.round(
            predicted_xy_m * 1000.0, 4
        ).tolist(),
        "prediction_error_world_xy_mm": np.round(error_mm, 4).tolist(),
        "prediction_error_norm_mm": round(error_norm_mm, 4),
        "limits": {
            "maximum_component_error_mm": MAX_COMPONENT_ERROR_MM,
            "maximum_norm_error_mm": MAX_NORM_ERROR_MM,
        },
        "gates": gates,
        "passed": all(gates.values()),
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Result: {args.output_path.resolve()}")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
