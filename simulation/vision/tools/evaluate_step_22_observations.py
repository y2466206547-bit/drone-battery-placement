#!/usr/bin/env python3
"""Evaluate saved Step-22.2 observations against Step-22.1 ground truth."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np


OCCLUSION_DEPTH_RESIDUAL_MM = 20.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("ground_truth_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    return parser.parse_args()


def point_error(first: list[float], second: list[float]) -> float:
    return float(np.linalg.norm(np.asarray(first, dtype=float) - np.asarray(second, dtype=float)))


def polygon_error(predicted: list[list[float]], truth: list[list[float]]) -> float:
    predicted_array = np.asarray(predicted, dtype=float)
    truth_array = np.asarray(truth, dtype=float)
    return min(
        float(np.mean(np.linalg.norm(predicted_array[list(order)] - truth_array, axis=1)))
        for order in itertools.permutations(range(4))
    )


def depth_residual_mm(record: dict[str, object]) -> float:
    geometric = float(record["geometric_camera_depth_m"])
    sampled = float(record["sampled_ray_depth_m"])
    return abs(sampled - geometric) * 1000.0


def main() -> None:
    args = parse_args()
    predictions = json.loads(args.predictions.resolve().read_text(encoding="utf-8"))
    ground_truth = json.loads(args.ground_truth_manifest.resolve().read_text(encoding="utf-8"))
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_metrics: dict[str, dict[str, object]] = {}
    battery_errors: list[float] = []
    bay_center_errors: list[float] = []
    bay_corner_errors: list[float] = []
    bay_annotated = 0
    bay_accepted = 0
    bay_candidate_errors: list[float] = []
    bay_visible_point_count = 0
    bay_total_point_count = 0
    overlays: list[Path] = []

    for label, truth_frame in ground_truth["frames"].items():
        prediction_frame = predictions["frames"][label]
        overlay = cv2.imread(prediction_frame["overlay_path"])
        metrics: dict[str, object] = {}
        battery_truth = truth_frame["annotations"].get("battery_pack")
        battery_prediction = prediction_frame["battery_pack"]
        if battery_truth and battery_prediction.get("detected"):
            error = point_error(
                battery_prediction["center_pixel_uv"],
                battery_truth["center"]["pixel_uv"],
            )
            battery_errors.append(error)
            metrics["battery_center_reprojection_error_px"] = round(error, 3)
            truth_center = tuple(np.round(battery_truth["center"]["pixel_uv"]).astype(int))
            cv2.drawMarker(overlay, truth_center, (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(overlay, "battery GT", (truth_center[0] + 8, truth_center[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1, cv2.LINE_AA)

        bay_truth = truth_frame["annotations"].get("battery_bay_mouth")
        bay_prediction = prediction_frame["battery_bay_mouth"]
        if bay_truth:
            bay_annotated += 1
            truth_center = bay_truth["center"]["pixel_uv"]
            truth_polygon = bay_truth["polygon_pixel_uv"]
            records = [bay_truth["center"], *bay_truth["corners"].values()]
            residuals = [depth_residual_mm(record) for record in records]
            visible_flags = [value <= OCCLUSION_DEPTH_RESIDUAL_MM for value in residuals]
            bay_visible_point_count += sum(visible_flags)
            bay_total_point_count += len(visible_flags)
            metrics["bay_ground_truth_ray_depth_residual_mm"] = [round(value, 3) for value in residuals]
            metrics["bay_ground_truth_points_depth_consistent"] = int(sum(visible_flags))
            if "center_pixel_uv" in bay_prediction:
                candidate_error = point_error(bay_prediction["center_pixel_uv"], truth_center)
                bay_candidate_errors.append(candidate_error)
                metrics["bay_candidate_center_error_px"] = round(candidate_error, 3)
            if bay_prediction.get("accepted"):
                bay_accepted += 1
                center_error = point_error(bay_prediction["center_pixel_uv"], truth_center)
                corner_error = polygon_error(bay_prediction["polygon_pixel_uv"], truth_polygon)
                bay_center_errors.append(center_error)
                bay_corner_errors.append(corner_error)
                metrics["bay_center_reprojection_error_px"] = round(center_error, 3)
                metrics["bay_corner_mean_reprojection_error_px"] = round(corner_error, 3)
            polygon = np.round(np.asarray(truth_polygon)).astype(np.int32)
            center = tuple(np.round(np.asarray(truth_center)).astype(int))
            cv2.polylines(overlay, [polygon], True, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.drawMarker(overlay, center, (255, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(overlay, "bay GT (evaluation only)", (center[0] + 8, center[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)

        overlay_path = output_dir / f"{label}_evaluation_overlay.png"
        cv2.imwrite(str(overlay_path), overlay)
        overlays.append(overlay_path)
        frame_metrics[label] = metrics

    first = cv2.imread(str(overlays[0]))
    height, width = first.shape[:2]
    overview = np.full((2 * height, 2 * width, 3), (18, 22, 28), np.uint8)
    for index, overlay_path in enumerate(overlays[:4]):
        overlay = cv2.imread(str(overlay_path))
        overview[(index // 2) * height : (index // 2 + 1) * height, (index % 2) * width : (index % 2 + 1) * width] = overlay
    overview_path = output_dir / "step_22_2_evaluation_overview.png"
    cv2.imwrite(str(overview_path), overview)

    summary = {
        "battery_detection_rate": len(battery_errors) / max(len(ground_truth["frames"]), 1),
        "battery_center_mean_reprojection_error_px": round(float(np.mean(battery_errors)), 3),
        "battery_center_max_reprojection_error_px": round(float(np.max(battery_errors)), 3),
        "bay_accepted_detection_rate_on_annotated_frames": bay_accepted / max(bay_annotated, 1),
        "bay_candidate_center_mean_error_px": (
            None if not bay_candidate_errors else round(float(np.mean(bay_candidate_errors)), 3)
        ),
        "bay_center_mean_reprojection_error_px": (
            None if not bay_center_errors else round(float(np.mean(bay_center_errors)), 3)
        ),
        "bay_corner_mean_reprojection_error_px": (
            None if not bay_corner_errors else round(float(np.mean(bay_corner_errors)), 3)
        ),
        "bay_ground_truth_depth_consistent_point_rate": (
            bay_visible_point_count / max(bay_total_point_count, 1)
        ),
        "bay_depth_consistency_threshold_mm": OCCLUSION_DEPTH_RESIDUAL_MM,
        "interpretation": (
            "Projection inside the image is not visibility. A bay point is depth-consistent only "
            "when sampled ray depth agrees with its geometric camera depth within the threshold."
        ),
    }
    report = {
        "stage": 7,
        "step": "22.2",
        "predictions": str(args.predictions.resolve()),
        "ground_truth_manifest": str(args.ground_truth_manifest.resolve()),
        "overview_path": str(overview_path),
        "summary": summary,
        "frames": frame_metrics,
    }
    report_path = output_dir / "step_22_2_evaluation.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_22_2_EVALUATION_RESULT: SUCCESS "
        f"battery_rate={summary['battery_detection_rate']:.2f} "
        f"battery_mean_error_px={summary['battery_center_mean_reprojection_error_px']:.2f} "
        f"bay_rate={summary['bay_accepted_detection_rate_on_annotated_frames']:.2f} "
        f"bay_depth_consistent_rate={summary['bay_ground_truth_depth_consistent_point_rate']:.2f} "
        f"output={report_path}"
    )


if __name__ == "__main__":
    main()
