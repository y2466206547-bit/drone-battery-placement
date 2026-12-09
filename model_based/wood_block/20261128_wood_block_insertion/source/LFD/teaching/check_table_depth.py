"""Compare native and SDK-aligned depth over one tabletop region."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .devices import Orbbec
from .record import bounded_int, new_directory, write_image, write_json


PLANE_TOLERANCE_MM = 3.0


def camera_model(model):
    info, d = model["intrinsics"], model["distortion"]
    matrix = np.array([[info["fx"], 0, info["cx"]], [0, info["fy"], info["cy"]], [0, 0, 1]])
    keys = ("k1", "k2", "p1", "p2", "k3")
    if d["model"] == "BROWN_CONRADY_K6":
        keys += ("k4", "k5", "k6")
    elif d["model"] != "BROWN_CONRADY":
        raise ValueError(f"Unsupported distortion model {d['model']}")
    return matrix, np.array([d[key] for key in keys])


def rays_for_pixels(pixels, model):
    uv = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    points = cv2.undistortPoints(uv, *model).reshape(-1, 2)
    return np.column_stack((points, np.ones(len(points))))


def in_color_roi(points, model, roi):
    pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), *model)[0].reshape(-1, 2)
    u, v = pixels.T
    x, y, width, height = roi
    return (u >= x) & (u < x + width) & (v >= y) & (v < y + height)


class NativeDepthRegion:
    def __init__(self, metadata, color_model, roi):
        profile = metadata["depth"]["profile"]
        y, x = np.indices((profile["height"], profile["width"]))
        extrinsics = metadata["depth_to_color"]
        rotation = np.asarray(extrinsics["rotation"])
        self.translation = np.asarray(extrinsics["translation_mm"])
        self.rays = rays_for_pixels(np.column_stack((x.ravel(), y.ravel())), camera_model(metadata["depth"])) @ rotation.T
        self.color_model = color_model
        self.roi = roi
        self.indices = None
        if not np.any(self.translation):
            self.indices = np.flatnonzero((self.rays[:, 2] > 0) & in_color_roi(self.rays, color_model, roi))
            self.rays = self.rays[self.indices]

    def points(self, depth):
        z = depth.ravel()
        if self.indices is not None:
            z = z[self.indices]
            valid = z > 0
            return self.rays[valid] * z[valid, None], len(z)
        valid = z > 0
        points = self.rays[valid] * z[valid, None] + self.translation
        points = points[points[:, 2] > 0]
        if len(points):
            points = points[in_color_roi(points, self.color_model, self.roi)]
        return points, None


def depth_in_mm(frame):
    values = np.frombuffer(frame.get_data(), dtype="<u2").reshape(frame.get_height(), frame.get_width())
    return values, values.astype(np.float64) * frame.get_depth_scale()


def depth_summary(points, candidates):
    z = points[:, 2]
    result = {"valid_points": len(z), "valid_fraction": round(len(z) / candidates, 5) if candidates else None}
    if len(z):
        q25, median, q75 = np.percentile(z, [25, 50, 75])
        result.update(median_z_mm=round(float(median), 4), depth_iqr_mm=round(float(q75 - q25), 4))
    return result


def plane_summary(points):
    if len(points) < 40:
        return None
    rng = np.random.default_rng(26)
    if len(points) > 1800:
        points = points[rng.choice(len(points), 1800, replace=False)]
    best = np.zeros(len(points), dtype=bool)
    for _ in range(100):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        inliers = abs((points - a) @ (normal / norm)) <= PLANE_TOLERANCE_MM
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 3:
        return None
    center = points[best].mean(axis=0)
    normal = np.linalg.svd(points[best] - center, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    residuals = (points - center) @ normal
    inliers = abs(residuals) <= PLANE_TOLERANCE_MM
    return {
        "fitted_points": len(points),
        "fraction_within_3mm": round(float(inliers.mean()), 5),
        "normal_color": normal.round(5).tolist(),
        "optical_axis_z_mm": round(float((center @ normal) / normal[2]), 4) if normal[2] > 0.1 else None,
    }


def summarize(rows, name):
    values = [row[name] for row in rows if "median_z_mm" in row[name]]
    result = {"usable_frames": len(values)}
    if values:
        z = [row["median_z_mm"] for row in values]
        fractions = [row["valid_fraction"] for row in values if row["valid_fraction"] is not None]
        result.update(median_z_mm=round(float(np.median(z)), 3), peak_to_peak_z_mm=round(max(z) - min(z), 3),
                      median_depth_iqr_mm=round(float(np.median([row["depth_iqr_mm"] for row in values])), 3),
                      median_valid_fraction=round(float(np.median(fractions)), 5) if fractions else None,
                      min_valid_fraction=min(fractions) if fractions else None)
    return result


def capture(count, roi):
    camera = Orbbec(30)
    try:
        ob = camera.ob
        rgb_model = camera_model(camera.metadata["rgb"])
        x, y, width, height = roi
        profile = camera.metadata["rgb"]["profile"]
        if min(x, y) < 0 or min(width, height) <= 0 or x + width > profile["width"] or y + height > profile["height"]:
            raise ValueError("ROI must lie within the RGB image")
        v, u = np.indices((height, width))
        color_rays = rays_for_pixels(np.column_stack((u.ravel() + x, v.ravel() + y)), rgb_model)
        native_region = NativeDepthRegion(camera.metadata, rgb_model, roi)
        align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        root = Path(__file__).resolve().parents[2] / "real_robot_data" / "vision_trials" / "bare_table"
        output = new_directory(root)
        rows = []
        warmup = time.monotonic() + 1
        deadline = warmup + count / 30 + 8
        plane_frames = {0, count // 2, count - 1}
        with (output / "measurements.jsonl").open("x", encoding="utf-8") as log:
            while len(rows) < count and time.monotonic() < deadline:
                frames = camera.pipeline.wait_for_frames(150)
                received_ns = time.monotonic_ns()
                if frames is None or time.monotonic() < warmup:
                    continue
                raw = frames.get_depth_frame()
                color = frames.get_color_frame()
                alignment = align.process(frames)
                if raw is None or color is None or alignment is None:
                    continue
                aligned = alignment.as_frame_set().get_depth_frame()
                if aligned is None:
                    continue
                raw_image, raw_mm = depth_in_mm(raw)
                aligned_image, aligned_mm = depth_in_mm(aligned)
                if aligned_image.shape != (profile["height"], profile["width"]):
                    raise ValueError("SDK aligned depth dimensions differ from RGB")
                dense = aligned_mm[y:y + height, x:x + width].ravel()
                valid = dense > 0
                native_points, candidates = native_region.points(raw_mm)
                aligned_points = color_rays[valid] * dense[valid, None]
                row = {"host_received_ns": received_ns, "depth_frame_index": raw.get_index(),
                       "native_in_color_roi": depth_summary(native_points, candidates),
                       "aligned_color_roi": depth_summary(aligned_points, len(dense))}
                if len(rows) in plane_frames:
                    row["native_plane"] = plane_summary(native_points)
                    row["aligned_plane"] = plane_summary(aligned_points)
                if not rows:
                    preview = camera.color_image(color).copy()
                    cv2.rectangle(preview, (x, y), (x + width - 1, y + height - 1), (255, 0, 255), 2)
                    write_image(output / "preview.jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 93])
                    write_image(output / "native_depth.png", raw_image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    write_image(output / "aligned_depth.png", aligned_image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
        report = {"data_role": "commissioning", "camera": camera.metadata, "roi_xywh": roi,
                  "requested_frames": count, "captured_frames": len(rows),
                  "native_in_color_roi": summarize(rows, "native_in_color_roi"),
                  "aligned_color_roi": summarize(rows, "aligned_color_roi"),
                  "planes": [{key: row[key] for key in ("depth_frame_index", "native_plane", "aligned_plane")}
                             for row in rows if "native_plane" in row]}
        write_json(output / "report.json", report)
        print(f"{output}\n{len(rows)}/{count} paired native and aligned frames", flush=True)
        return 0 if len(rows) == count else 1
    finally:
        camera.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=bounded_int(3, 300), default=90)
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), required=True)
    args = parser.parse_args()
    try:
        return capture(args.frames, args.roi)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Table depth: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
