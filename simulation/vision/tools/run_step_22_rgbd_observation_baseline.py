#!/usr/bin/env python3
"""Run the Step-22.2 RGB-D observation baseline without reading ground truth.

The detector discovers ``*_rgb.png``/``*_depth_mm.png`` pairs in an input
directory.  It never opens the Step-22.1 manifest.  Ground-truth evaluation is
performed later by ``evaluate_step_22_observations.py``.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


BATTERY_ROI = (0.20, 0.20, 0.78, 0.72)
BATTERY_DEPTH_RANGE_MM = (50, 250)
BATTERY_LOCAL_DEPTH_STEP_MM = 2
BAY_ACCEPTANCE_SCORE = 0.72
BAY_RELATIVE_X_RANGE = (0.08, 0.45)
BAY_RELATIVE_Y_MAX = 0.35


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Directory containing clean RGB-D frame pairs")
    parser.add_argument("output_dir", type=Path, help="Prediction and review output directory")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_legacy_audit_marks(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove only the fixed red cross color used by the old Step-21 audit.

    New captures contain no marks.  This compatibility path prevents the known
    projections in the four historical frames from becoming detector inputs;
    the removed pixel locations are discarded and never used as predictions.
    """

    red_mark = (
        (rgb[:, :, 0] >= 245)
        & (rgb[:, :, 1] >= 40)
        & (rgb[:, :, 1] <= 70)
        & (rgb[:, :, 2] >= 30)
        & (rgb[:, :, 2] <= 65)
    )
    count = int(np.count_nonzero(red_mark))
    if count == 0:
        return rgb.copy(), 0
    mask = cv2.dilate(red_mark.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    cleaned = cv2.inpaint(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mask, 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB), count


def nearest_seed(valid: np.ndarray) -> tuple[int, int] | None:
    height, width = valid.shape
    y0, y1 = int(0.40 * height), int(0.60 * height)
    x0, x1 = int(0.42 * width), int(0.58 * width)
    points = np.argwhere(valid[y0:y1, x0:x1])
    if not len(points):
        return None
    points += np.array([y0, x0])
    center = np.array([height / 2.0, width / 2.0])
    return tuple(points[np.argmin(np.sum((points - center) ** 2, axis=1))])


def battery_surface_observation(rgb: np.ndarray, depth_mm: np.ndarray) -> tuple[dict[str, object], np.ndarray]:
    height, width = depth_mm.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    x0, y0 = int(BATTERY_ROI[0] * width), int(BATTERY_ROI[1] * height)
    x1, y1 = int(BATTERY_ROI[2] * width), int(BATTERY_ROI[3] * height)
    roi = np.zeros_like(depth_mm, dtype=bool)
    roi[y0:y1, x0:x1] = True
    valid = (
        roi
        & (depth_mm >= BATTERY_DEPTH_RANGE_MM[0])
        & (depth_mm <= BATTERY_DEPTH_RANGE_MM[1])
        & (hsv[:, :, 1] < 70)
        & (hsv[:, :, 2] > 65)
    )
    seed = nearest_seed(valid)
    if seed is None:
        return {"detected": False, "reason": "no_valid_central_seed"}, np.zeros_like(depth_mm, np.uint8)

    mask = np.zeros_like(depth_mm, np.uint8)
    mask[seed] = 1
    queue: deque[tuple[int, int]] = deque([seed])
    neighbours = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while queue:
        y, x = queue.popleft()
        current_depth = int(depth_mm[y, x])
        for dy, dx in neighbours:
            yy, xx = y + dy, x + dx
            if (
                0 <= yy < height
                and 0 <= xx < width
                and mask[yy, xx] == 0
                and valid[yy, xx]
                and abs(int(depth_mm[yy, xx]) - current_depth) <= BATTERY_LOCAL_DEPTH_STEP_MM
            ):
                mask[yy, xx] = 1
                queue.append((yy, xx))

    points_yx = np.argwhere(mask > 0)
    if len(points_yx) < 2000:
        return {
            "detected": False,
            "reason": "central_surface_too_small",
            "surface_pixel_count": int(len(points_yx)),
        }, mask

    points_xy = points_yx[:, ::-1].astype(np.float32)
    center = np.mean(points_xy, axis=0)
    rectangle = cv2.minAreaRect(points_xy)
    polygon = cv2.boxPoints(rectangle)
    depth_values = depth_mm[mask > 0]
    area_fraction = len(points_yx) / float((x1 - x0) * (y1 - y0))
    confidence = float(np.clip(area_fraction / 0.35, 0.0, 1.0))
    return {
        "detected": True,
        "observation_type": "visible_rgbd_surface",
        "center_pixel_uv": np.round(center, 3).tolist(),
        "polygon_pixel_uv": np.round(polygon, 3).tolist(),
        "surface_pixel_count": int(len(points_yx)),
        "median_surface_depth_mm": float(np.median(depth_values)),
        "confidence": round(confidence, 4),
        "reference_boundary": (
            "The visible-surface centroid is not yet corrected to the projected 3D battery center."
        ),
    }, mask


def bay_mouth_candidate(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    battery_mask: np.ndarray,
) -> dict[str, object]:
    """Return a conservative edge/depth quadrilateral candidate.

    A candidate below the acceptance threshold remains in the diagnostics but
    is not reported as a detected bay mouth.
    """

    height, width = depth_mm.shape
    battery_points = np.argwhere(battery_mask > 0)
    battery_center = (
        None
        if not len(battery_points)
        else np.mean(battery_points[:, ::-1].astype(np.float32), axis=0)
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    valid_depth = depth_mm > 0
    if np.any(valid_depth):
        low, high = np.percentile(depth_mm[valid_depth], [2, 98])
    else:
        low, high = 0.0, 1.0
    depth_view = np.clip((depth_mm.astype(np.float32) - low) / max(high - low, 1.0) * 255.0, 0, 255).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 105)
    edges |= cv2.Canny(cv2.GaussianBlur(depth_view, (5, 5), 0), 25, 75)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, dict[str, object]]] = []
    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if not 700.0 <= contour_area <= 30000.0:
            continue
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(contour)
        if min(rw, rh) < 20.0 or max(rw, rh) > 240.0:
            continue
        if not (24.0 <= cx < width - 24.0 and 24.0 <= cy < height - 24.0):
            continue
        rectangle_area = max(float(rw * rh), 1.0)
        rectangularity = float(np.clip(contour_area / rectangle_area, 0.0, 1.0))
        contour_mask = np.zeros_like(battery_mask)
        cv2.drawContours(contour_mask, [contour], -1, 1, thickness=-1)
        overlap = float(np.count_nonzero((contour_mask > 0) & (battery_mask > 0)))
        overlap_ratio = overlap / max(float(np.count_nonzero(contour_mask)), 1.0)
        perimeter = max(float(cv2.arcLength(contour, True)), 1.0)
        compactness = float(np.clip(4.0 * np.pi * contour_area / (perimeter * perimeter), 0.0, 1.0))
        non_overlap = 1.0 - overlap_ratio
        score = 0.55 * rectangularity + 0.20 * compactness + 0.25 * non_overlap
        relative_geometry_valid = False
        if battery_center is not None:
            delta_x = float(battery_center[0] - cx)
            delta_y = float(abs(battery_center[1] - cy))
            relative_geometry_valid = bool(
                BAY_RELATIVE_X_RANGE[0] * width
                <= delta_x
                <= BAY_RELATIVE_X_RANGE[1] * width
                and delta_y <= BAY_RELATIVE_Y_MAX * height
            )
        polygon = cv2.boxPoints(((cx, cy), (rw, rh), angle))
        candidates.append(
            (
                score,
                {
                    "accepted": bool(
                        score >= BAY_ACCEPTANCE_SCORE and relative_geometry_valid
                    ),
                    "observation_type": "rgb_depth_edge_quadrilateral",
                    "center_pixel_uv": [round(float(cx), 3), round(float(cy), 3)],
                    "polygon_pixel_uv": np.round(polygon, 3).tolist(),
                    "score": round(score, 4),
                    "acceptance_threshold": BAY_ACCEPTANCE_SCORE,
                    "rectangularity": round(rectangularity, 4),
                    "battery_overlap_ratio": round(overlap_ratio, 4),
                    "relative_geometry_valid": relative_geometry_valid,
                    "contour_area_px2": round(contour_area, 2),
                },
            )
        )
    if not candidates:
        return {
            "accepted": False,
            "reason": "no_edge_depth_quadrilateral_candidate",
            "acceptance_threshold": BAY_ACCEPTANCE_SCORE,
        }
    return max(candidates, key=lambda item: item[0])[1]


def draw_prediction_overlay(
    rgb: np.ndarray,
    label: str,
    battery: dict[str, object],
    bay: dict[str, object],
    removed_mark_pixels: int,
) -> np.ndarray:
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), (18, 22, 28), -1)
    cv2.putText(
        canvas,
        f"Step 22.2 observation only | {label} | removed legacy marks: {removed_mark_pixels}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 244, 250),
        1,
        cv2.LINE_AA,
    )
    if battery.get("detected"):
        polygon = np.round(np.asarray(battery["polygon_pixel_uv"])).astype(np.int32)
        center = tuple(np.round(np.asarray(battery["center_pixel_uv"])).astype(int))
        cv2.polylines(canvas, [polygon], True, (70, 255, 110), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, center, (70, 255, 110), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(canvas, "battery visible surface", (center[0] + 9, center[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (70, 255, 110), 1, cv2.LINE_AA)
    if "polygon_pixel_uv" in bay:
        polygon = np.round(np.asarray(bay["polygon_pixel_uv"])).astype(np.int32)
        center = tuple(np.round(np.asarray(bay["center_pixel_uv"])).astype(int))
        color = (255, 220, 30) if bay.get("accepted") else (40, 150, 255)
        cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, center, color, cv2.MARKER_TILTED_CROSS, 14, 2)
        state = "accepted" if bay.get("accepted") else "rejected"
        cv2.putText(canvas, f"bay candidate {state}", (center[0] + 9, center[1] + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames: dict[str, dict[str, object]] = {}
    overlays: list[Path] = []

    for rgb_path in sorted(input_dir.glob("*_rgb.png")):
        label = rgb_path.name.removesuffix("_rgb.png")
        depth_path = input_dir / f"{label}_depth_mm.png"
        if not depth_path.is_file():
            continue
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        depth_mm = np.asarray(Image.open(depth_path), dtype=np.uint16)
        clean_rgb, removed_count = remove_legacy_audit_marks(rgb)
        battery, battery_mask = battery_surface_observation(clean_rgb, depth_mm)
        bay = bay_mouth_candidate(clean_rgb, depth_mm, battery_mask)
        overlay_path = output_dir / f"{label}_observation_overlay.png"
        cv2.imwrite(
            str(overlay_path),
            draw_prediction_overlay(clean_rgb, label, battery, bay, removed_count),
        )
        overlays.append(overlay_path)
        frames[label] = {
            "rgb_path": str(rgb_path),
            "rgb_sha256": sha256(rgb_path),
            "depth_path": str(depth_path),
            "depth_sha256": sha256(depth_path),
            "legacy_audit_mark_pixels_removed": removed_count,
            "battery_pack": battery,
            "battery_bay_mouth": bay,
            "overlay_path": str(overlay_path),
        }

    if not frames:
        raise RuntimeError(f"No RGB-D frame pairs found in {input_dir}")
    first = cv2.imread(str(overlays[0]))
    height, width = first.shape[:2]
    overview = np.full((2 * height, 2 * width, 3), (18, 22, 28), np.uint8)
    for index, overlay_path in enumerate(overlays[:4]):
        overlay = cv2.imread(str(overlay_path))
        overview[(index // 2) * height : (index // 2 + 1) * height, (index % 2) * width : (index % 2 + 1) * width] = overlay
    overview_path = output_dir / "step_22_2_observation_overview.png"
    cv2.imwrite(str(overview_path), overview)

    prediction = {
        "stage": 7,
        "step": "22.2",
        "mode": "inference_only_no_ground_truth_manifest_read",
        "input_dir": str(input_dir),
        "configuration": {
            "battery_roi_fraction_xyxy": BATTERY_ROI,
            "battery_depth_range_mm": BATTERY_DEPTH_RANGE_MM,
            "battery_local_depth_step_mm": BATTERY_LOCAL_DEPTH_STEP_MM,
            "bay_acceptance_score": BAY_ACCEPTANCE_SCORE,
            "bay_relative_x_range_fraction": BAY_RELATIVE_X_RANGE,
            "bay_relative_y_max_fraction": BAY_RELATIVE_Y_MAX,
        },
        "overview_path": str(overview_path),
        "frames": frames,
    }
    prediction_path = output_dir / "step_22_2_observations.json"
    prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    battery_count = sum(bool(frame["battery_pack"].get("detected")) for frame in frames.values())
    bay_count = sum(bool(frame["battery_bay_mouth"].get("accepted")) for frame in frames.values())
    print(
        "STEP_22_2_OBSERVATION_RESULT: SUCCESS "
        f"frames={len(frames)} battery_detections={battery_count} "
        f"accepted_bay_detections={bay_count} output={prediction_path}"
    )


if __name__ == "__main__":
    main()
