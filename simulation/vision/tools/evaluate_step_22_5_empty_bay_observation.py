#!/usr/bin/env python3
"""Evaluate a saved Step 22.5 prediction after inference has completed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PROJECT_DIR = Path(__file__).resolve().parents[1]
PREDICTION_DIR = PROJECT_DIR / "results/step_22_5_empty_bay_observation_baseline"
DEFAULT_PREDICTION = PREDICTION_DIR / "step_22_5_empty_bay_prediction.json"
DEFAULT_AUDIT = (
    PROJECT_DIR
    / "results/step_22_4_rear_empty_bay_observation"
    / "step_21_eye_in_hand_rgbd_audit.json"
)
DEFAULT_OUTPUT = PREDICTION_DIR / "step_22_5_empty_bay_evaluation.json"
MAX_RIM_CENTER_ERROR_PX = 10.0
MAX_DEPTH_ERROR_M = 0.050
BBOX_MARGIN_PX = 5.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, default=DEFAULT_PREDICTION)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    prediction_payload = json.loads(args.prediction.read_text(encoding="utf-8"))
    if prediction_payload.get("ground_truth_accessed") is not False:
        raise RuntimeError("Prediction does not certify ground-truth isolation")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    prediction = prediction_payload["prediction"]
    target = audit["frames"]["empty_bay_observation"]["targets"]["bay_mouth_center"]
    predicted_uv = np.asarray(prediction["entrance_rim_center_uv"], dtype=float)
    ground_truth_uv = np.asarray(target["pixel_uv"], dtype=float)
    rim_center_error = float(np.linalg.norm(predicted_uv - ground_truth_uv))
    depth_error = abs(float(prediction["median_depth_m"]) - float(target["sampled_depth_m"]))
    bbox = np.asarray(prediction["bbox_xyxy"], dtype=float)
    center_in_expanded_bbox = bool(
        bbox[0] - BBOX_MARGIN_PX <= ground_truth_uv[0] <= bbox[2] + BBOX_MARGIN_PX
        and bbox[1] - BBOX_MARGIN_PX <= ground_truth_uv[1] <= bbox[3] + BBOX_MARGIN_PX
    )
    checks = {
        "prediction_accepted_without_ground_truth": bool(prediction["accepted"]),
        "rim_center_error_within_10px": rim_center_error <= MAX_RIM_CENTER_ERROR_PX,
        "ground_truth_center_near_predicted_region": center_in_expanded_bbox,
        "predicted_region_depth_consistent": depth_error <= MAX_DEPTH_ERROR_M,
    }
    passed = all(checks.values())

    rgb_path = Path(prediction_payload["inputs"]["rgb"])
    overlay = Image.open(rgb_path).convert("RGB")
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(tuple(bbox), outline=(0, 255, 0), width=2)
    pu, pv = predicted_uv
    gu, gv = ground_truth_uv
    draw.ellipse((pu - 5, pv - 5, pu + 5, pv + 5), outline=(255, 0, 255), width=2)
    draw.line((gu - 6, gv, gu + 6, gv), fill=(255, 0, 0), width=2)
    draw.line((gu, gv - 6, gu, gv + 6), fill=(255, 0, 0), width=2)
    overlay_path = args.output.parent / "empty_bay_aperture_evaluation_overlay.png"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(overlay_path)

    output = {
        "stage": 7,
        "step": "22.5",
        "prediction_created_before_ground_truth_read": True,
        "prediction_path": str(args.prediction.resolve()),
        "ground_truth_audit": str(args.audit.resolve()),
        "measurements": {
            "predicted_rim_center_uv": np.round(predicted_uv, 3).tolist(),
            "ground_truth_bay_mouth_center_uv": np.round(ground_truth_uv, 3).tolist(),
            "rim_center_error_px": round(rim_center_error, 4),
            "predicted_region_bbox_xyxy": bbox.astype(int).tolist(),
            "ground_truth_center_inside_5px_expanded_region": center_in_expanded_bbox,
            "predicted_region_median_depth_m": prediction["median_depth_m"],
            "ground_truth_center_sampled_depth_m": target["sampled_depth_m"],
            "depth_error_m": round(depth_error, 5),
        },
        "thresholds": {
            "maximum_rim_center_error_px": MAX_RIM_CENTER_ERROR_PX,
            "maximum_depth_error_m": MAX_DEPTH_ERROR_M,
            "region_expansion_margin_px": BBOX_MARGIN_PX,
        },
        "checks": checks,
        "passed": passed,
        "evaluation_overlay": str(overlay_path.resolve()),
        "boundary": (
            "One nominal frame supports only an initial 2D observation result. "
            "Perturbed-view repeatability, metric 3D rim fitting, 6D pose and closed-loop control remain unproven."
        ),
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_5_EMPTY_BAY_EVALUATION: "
        f"{'SUCCESS' if passed else 'FAILED'} "
        f"rim_center_error_px={rim_center_error:.3f} "
        f"depth_error_mm={depth_error * 1000.0:.2f}"
    )
    print(args.output)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
