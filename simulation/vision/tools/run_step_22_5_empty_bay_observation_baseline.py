#!/usr/bin/env python3
"""Run a no-ground-truth RGB-D empty-bay entrance observation baseline."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PROJECT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_DIR / "results/step_22_4_rear_empty_bay_observation"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "results/step_22_5_empty_bay_observation_baseline"
LUMINANCE_MAX = 80.0
DEPTH_MIN_MM = 200
DEPTH_MAX_MM = 500
MIN_COMPONENT_AREA_PX = 500
ROI_X_FRACTION = (0.20, 0.78)
ROI_Y_FRACTION = (0.32, 0.78)


def binary_dilation(mask: np.ndarray, size: int) -> np.ndarray:
    radius = size // 2
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.any(windows, axis=(-2, -1))


def binary_erosion(mask: np.ndarray, size: int) -> np.ndarray:
    radius = size // 2
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.all(windows, axis=(-2, -1))


def clean_mask(mask: np.ndarray) -> np.ndarray:
    opened = binary_dilation(binary_erosion(mask, 3), 3)
    return binary_erosion(binary_dilation(opened, 5), 5)


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    remaining = {tuple(index) for index in np.argwhere(mask)}
    components: list[np.ndarray] = []
    while remaining:
        start = remaining.pop()
        queue = deque([start])
        component = [start]
        while queue:
            y, x = queue.popleft()
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
                    component.append(neighbor)
        components.append(np.asarray(component, dtype=int))
    return components


def detect_empty_bay_aperture(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    *,
    luminance_max: float = LUMINANCE_MAX,
    depth_range_mm: tuple[int, int] = (
        DEPTH_MIN_MM,
        DEPTH_MAX_MM,
    ),
    minimum_component_area_px: int = MIN_COMPONENT_AREA_PX,
    roi_x_fraction: tuple[float, float] = ROI_X_FRACTION,
    roi_y_fraction: tuple[float, float] = ROI_Y_FRACTION,
) -> tuple[dict[str, object], list[dict[str, object]], np.ndarray]:
    """Return the accepted no-ground-truth aperture and its binary mask.

    The keyword parameters preserve the frozen Step 22 defaults while allowing
    a separately calibrated camera to use its measured working-distance band.
    """

    if rgb.shape[:2] != depth_mm.shape:
        raise ValueError("RGB and depth shapes do not match")
    if (
        depth_range_mm[0] < 0
        or depth_range_mm[1] <= depth_range_mm[0]
    ):
        raise ValueError("Invalid aperture detector depth range")
    if minimum_component_area_px < 50:
        raise ValueError("Aperture component gate cannot be below 50 px")
    height, width = depth_mm.shape
    luminance = np.mean(rgb.astype(float), axis=2)
    roi = np.zeros((height, width), dtype=bool)
    x0 = int(round(width * roi_x_fraction[0]))
    x1 = int(round(width * roi_x_fraction[1]))
    y0 = int(round(height * roi_y_fraction[0]))
    y1 = int(round(height * roi_y_fraction[1]))
    roi[y0:y1, x0:x1] = True
    raw_mask = (
        (luminance < luminance_max)
        & (depth_mm >= depth_range_mm[0])
        & (depth_mm <= depth_range_mm[1])
        & roi
    )
    mask = clean_mask(raw_mask)

    candidates: list[dict[str, object]] = []
    image_center = np.array([0.5 * width, 0.55 * height])
    for component in connected_components(mask):
        ys = component[:, 0]
        xs = component[:, 1]
        area = len(component)
        if area < 50:
            continue
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        bbox_width = bbox[2] - bbox[0] + 1
        bbox_height = bbox[3] - bbox[1] + 1
        aspect = bbox_width / bbox_height
        centroid = np.array([float(np.mean(xs)), float(np.mean(ys))])
        center_distance = float(
            np.linalg.norm((centroid - image_center) / np.array([width, height]))
        )
        score = float(area * max(0.1, 1.0 - center_distance))
        candidates.append(
            {
                "area_px": area,
                "bbox_xyxy": bbox,
                "bbox_aspect": round(aspect, 5),
                "centroid_uv": np.round(centroid, 3).tolist(),
                "median_depth_m": round(
                    float(np.median(depth_mm[ys, xs])) / 1000.0, 5
                ),
                "score": round(score, 3),
                "_component": component,
            }
        )
    candidates.sort(key=lambda item: float(item["score"]), reverse=True)
    accepted = [
        item
        for item in candidates
        if int(item["area_px"]) >= minimum_component_area_px
        and 0.8 <= float(item["bbox_aspect"]) <= 3.0
    ]
    if not accepted:
        raise RuntimeError(
            "No empty-bay aperture candidate passed the baseline gates"
        )
    prediction = accepted[0]
    component = prediction.pop("_component")
    for item in candidates:
        item.pop("_component", None)

    bbox = prediction["bbox_xyxy"]
    central_x_min = int(round(bbox[0] + 0.25 * (bbox[2] - bbox[0])))
    central_x_max = int(round(bbox[0] + 0.75 * (bbox[2] - bbox[0])))
    top_rows = []
    component_mask = np.zeros_like(mask)
    component_mask[component[:, 0], component[:, 1]] = True
    for x in range(central_x_min, central_x_max + 1):
        rows = np.flatnonzero(component_mask[:, x])
        if len(rows):
            top_rows.append(int(rows.min()))
    entrance_rim_center = [
        round(0.5 * float(bbox[0] + bbox[2] + 1), 3),
        round(float(np.median(top_rows)), 3),
    ]
    prediction["entrance_rim_center_uv"] = entrance_rim_center
    prediction["accepted"] = True
    return prediction, candidates, component_mask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rgb",
        type=Path,
        default=SOURCE_DIR / "empty_bay_observation_rgb.png",
    )
    parser.add_argument(
        "--depth",
        type=Path,
        default=SOURCE_DIR / "empty_bay_observation_depth_mm.png",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rgb = np.asarray(Image.open(args.rgb).convert("RGB"), dtype=np.uint8)
    depth_mm = np.asarray(Image.open(args.depth), dtype=np.uint16)
    prediction, candidates, component_mask = detect_empty_bay_aperture(
        rgb, depth_mm
    )
    bbox = prediction["bbox_xyxy"]
    entrance_rim_center = prediction["entrance_rim_center_uv"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = args.output_dir / "empty_bay_aperture_prediction_mask.png"
    overlay_path = args.output_dir / "empty_bay_aperture_prediction_overlay.png"
    prediction_path = args.output_dir / "step_22_5_empty_bay_prediction.json"
    Image.fromarray((component_mask.astype(np.uint8) * 255), mode="L").save(mask_path)
    overlay = Image.fromarray(rgb.copy(), mode="RGB")
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(tuple(bbox), outline=(0, 255, 0), width=2)
    u, v = entrance_rim_center
    draw.line((u - 6, v, u + 6, v), fill=(255, 0, 255), width=2)
    draw.line((u, v - 6, u, v + 6), fill=(255, 0, 255), width=2)
    overlay.save(overlay_path)

    payload = {
        "stage": 7,
        "step": "22.5",
        "method": "no-ground-truth dark connected RGB-D aperture baseline",
        "ground_truth_accessed": False,
        "inputs": {
            "rgb": str(args.rgb.resolve()),
            "depth": str(args.depth.resolve()),
        },
        "parameters": {
            "roi_x_fraction": ROI_X_FRACTION,
            "roi_y_fraction": ROI_Y_FRACTION,
            "luminance_max": LUMINANCE_MAX,
            "depth_range_mm": [DEPTH_MIN_MM, DEPTH_MAX_MM],
            "minimum_component_area_px": MIN_COMPONENT_AREA_PX,
        },
        "prediction": prediction,
        "candidate_count": len(candidates),
        "candidates": candidates[:10],
        "outputs": {
            "mask": str(mask_path.resolve()),
            "prediction_overlay": str(overlay_path.resolve()),
        },
        "boundary": (
            "This is a single-frame 2D entrance observation baseline. "
            "It does not estimate metric 6D bay pose or drive control."
        ),
    }
    prediction_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_5_EMPTY_BAY_PREDICTION: SUCCESS "
        f"rim_center_uv=({entrance_rim_center[0]:.1f},{entrance_rim_center[1]:.1f}) "
        f"area_px={prediction['area_px']} depth_m={prediction['median_depth_m']:.3f}"
    )
    print(prediction_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
