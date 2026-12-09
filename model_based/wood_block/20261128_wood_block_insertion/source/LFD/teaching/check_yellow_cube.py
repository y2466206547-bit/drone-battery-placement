"""Measure a fixed yellow object's visible surface with Gemini 305 RGB-D."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .devices import Orbbec
from .record import bounded_int, new_directory, write_image, write_json


YELLOW_LOW = (17, 100, 80)
YELLOW_HIGH = (39, 255, 255)
KERNEL = np.ones((5, 5), np.uint8)


def select_yellow(rgb, roi):
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV), YELLOW_LOW, YELLOW_HIGH)
    if roi:
        x, y, width, height = roi
        if min(x, y) < 0 or min(width, height) <= 0 or x + width > mask.shape[1] or y + height > mask.shape[0]:
            raise ValueError("ROI must lie within the color image")
        restricted = np.zeros_like(mask)
        restricted[y:y + height, x:x + width] = mask[y:y + height, x:x + width]
        mask = restricted
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    area = stats[label, cv2.CC_STAT_AREA]
    if not 100 <= area <= mask.size * 0.25:
        return None
    component = np.where(labels == label, 255, 0).astype(np.uint8)
    return cv2.erode(component, KERNEL)


def measure(rgb, depth_raw, depth_scale, intrinsics, distortion, roi=None):
    mask = select_yellow(rgb, roi)
    if mask is None or not np.any(mask):
        return {"status": "no_yellow_region"}, None
    y, x = np.nonzero(mask)
    depth = depth_raw[y, x].astype(np.float64) * depth_scale
    valid = depth > 0
    result = {
        "region_pixels": int(len(depth)),
        "valid_depth_pixels": int(valid.sum()),
        "valid_depth_fraction": round(float(valid.mean()), 5),
    }
    if valid.sum() < 30 or valid.mean() < 0.5:
        return {"status": "insufficient_depth", **result}, mask
    pixels = np.column_stack((x[valid], y[valid])).astype(np.float64)
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), intrinsics, distortion).reshape(-1, 2)
    xyz = np.column_stack((rays, np.ones(len(rays)))) * depth[valid, None]
    return {
        "status": "measured", **result,
        "uv_px": np.median(pixels, axis=0).round(3).tolist(),
        "xyz_mm": np.median(xyz, axis=0).round(5).tolist(),
        "surface_depth_p25_p75_mm": np.percentile(depth[valid], [25, 75]).round(3).tolist(),
    }, mask


def summarize(rows):
    result = {"frame_pairs": len(rows), "measured_pairs": 0}
    measured = [row for row in rows if row["status"] == "measured"]
    if measured:
        xyz = np.array([row["xyz_mm"] for row in measured])
        result.update(
            measured_pairs=len(measured),
            median_xyz_mm=np.median(xyz, axis=0).round(3).tolist(),
            population_sd_xyz_mm=np.std(xyz, axis=0).round(3).tolist(),
            peak_to_peak_xyz_mm=np.ptp(xyz, axis=0).round(3).tolist(),
            median_valid_depth_fraction=round(float(np.median([row["valid_depth_fraction"] for row in measured])), 5),
            min_valid_depth_fraction=min(row["valid_depth_fraction"] for row in measured),
        )
    return result


def capture(frame_count, roi):
    camera = Orbbec(30)
    try:
        ob = camera.ob
        align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        model = camera.metadata["rgb"]
        intrinsics = model["intrinsics"]
        matrix = np.array([[intrinsics["fx"], 0, intrinsics["cx"]],
                           [0, intrinsics["fy"], intrinsics["cy"]], [0, 0, 1]])
        distortion = model["distortion"]
        if distortion["model"] != "BROWN_CONRADY_K6":
            raise ValueError(f"Unsupported RGB distortion model {distortion['model']}")
        coefficients = np.array([distortion[key] for key in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")])
        root = Path(__file__).resolve().parents[2] / "real_robot_data" / "vision_trials" / "yellow_cube"
        output = new_directory(root)
        rows = []
        preview_saved = False
        first_rgb = None
        warmup_end = time.monotonic() + 1
        deadline = warmup_end + frame_count / 30 + 4
        with (output / "measurements.jsonl").open("x", encoding="utf-8") as log:
            while len(rows) < frame_count and time.monotonic() < deadline:
                frames = camera.pipeline.wait_for_frames(150)
                received_ns = time.monotonic_ns()
                if frames is None or time.monotonic() < warmup_end:
                    continue
                aligned = align.process(frames)
                if aligned is None:
                    continue
                pair = aligned.as_frame_set()
                rgb_frame, depth_frame = pair.get_color_frame(), pair.get_depth_frame()
                if rgb_frame is None or depth_frame is None:
                    continue
                rgb = camera.color_image(rgb_frame)
                depth = np.frombuffer(depth_frame.get_data(), dtype="<u2").reshape(
                    depth_frame.get_height(), depth_frame.get_width())
                if depth.shape != rgb.shape[:2]:
                    raise ValueError("Aligned depth and color resolutions differ")
                if first_rgb is None:
                    first_rgb = rgb.copy()
                scale = depth_frame.get_depth_scale()
                row, mask = measure(rgb, depth, scale, matrix, coefficients, roi)
                row.update(host_received_ns=received_ns, rgb_frame_index=rgb_frame.get_index(),
                           depth_frame_index=depth_frame.get_index(), depth_mm_per_unit=scale)
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if row["status"] == "measured" and not preview_saved:
                    preview = rgb.copy()
                    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(preview, contours, -1, (255, 0, 255), 2)
                    cv2.drawMarker(preview, tuple(round(value) for value in row["uv_px"]), (255, 0, 255), cv2.MARKER_CROSS)
                    write_image(output / "preview.jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 93])
                    write_image(output / "aligned_depth.png", depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    write_image(output / "measurement_mask.png", mask, [])
                    preview_saved = True
        if not preview_saved and first_rgb is not None:
            write_image(output / "preview.jpg", first_rgb, [cv2.IMWRITE_JPEG_QUALITY, 93])
        report = {
            "data_role": "commissioning", "camera": camera.metadata, "requested_pairs": frame_count,
            "alignment": "Orbbec software depth-to-color", "roi_xywh": roi,
            "yellow_hsv_lower": YELLOW_LOW, "yellow_hsv_upper": YELLOW_HIGH,
            "scope": "Visible surface median in the color camera frame, not a geometric cube center.",
            **summarize(rows),
        }
        write_json(output / "report.json", report)
        print(f"{output}\n{report['measured_pairs']}/{len(rows)} measured pairs", flush=True)
        return 0 if len(rows) == frame_count and report["measured_pairs"] else 1
    finally:
        camera.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=bounded_int(1, 300), default=90)
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    args = parser.parse_args()
    try:
        return capture(args.frames, args.roi)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Yellow cube: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
