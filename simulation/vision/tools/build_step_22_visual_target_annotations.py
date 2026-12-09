#!/usr/bin/env python3
"""Build Step-22 target definitions and review overlays from the Step-21 audit.

The input projections are simulation-ground-truth annotations for dataset and
evaluation use only.  They are deliberately not reported as image detections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


BAY_CORNER_ORDER = (
    "bay_mouth_y_minus_z_minus",
    "bay_mouth_y_minus_z_plus",
    "bay_mouth_y_plus_z_plus",
    "bay_mouth_y_plus_z_minus",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="Step-21 RGB-D audit JSON")
    parser.add_argument("output_dir", type=Path, help="Step-22 annotation output directory")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_frame_file(audit_path: Path, recorded_path: str) -> Path:
    path = Path(recorded_path)
    if path.is_file():
        return path
    fallback = audit_path.parent / path.name
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(recorded_path)


def point(targets: dict[str, dict[str, object]], name: str) -> tuple[float, float]:
    values = targets[name]["pixel_uv"]
    return float(values[0]), float(values[1])


def draw_cross(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    color: tuple[int, int, int],
    radius: int = 7,
    width: int = 3,
) -> None:
    x, y = xy
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=width)
    draw.line((x - radius - 3, y, x + radius + 3, y), fill=color, width=width)
    draw.line((x, y - radius - 3, x, y + radius + 3), fill=color, width=width)


def target_record(values: dict[str, object]) -> dict[str, object]:
    return {
        "pixel_uv": values["pixel_uv"],
        "world_position_m": values["world_position_m"],
        "geometric_camera_depth_m": values["camera_depth_m"],
        "sampled_ray_depth_m": values["sampled_depth_m"],
        "inside_image_margin": values["inside_image_margin"],
    }


def main() -> None:
    args = parse_args()
    audit_path = args.audit.resolve()
    output_dir = args.output_dir.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    width, height = (int(value) for value in audit["resolution"])
    output_dir.mkdir(parents=True, exist_ok=True)

    schema = {
        "stage": 7,
        "step": "22.1",
        "purpose": "visual target and annotation contract",
        "label_source": "simulation ground truth; annotation/evaluation only",
        "control_boundary": (
            "The current controller remains on the frozen Stage-6 ground-truth pose source. "
            "These labels are not image detections and do not drive the robot."
        ),
        "coordinate_conventions": {
            "image": "u right, v down, pixel origin at top-left",
            "camera": "ROS optical axes: +X right, +Y up, +Z forward",
            "world_units": "meters",
        },
        "classes": {
            "battery_pack": {
                "pose_reference": "battery_center",
                "current_label": "projected 3D center",
                "future_observation": "visible contour/keypoints plus RGB-D surface support",
            },
            "battery_bay_mouth": {
                "pose_reference": "bay_mouth_center",
                "current_label": "projected center and ordered four-corner polygon",
                "corner_order": list(BAY_CORNER_ORDER),
                "future_observation": "rim/edge keypoints plus depth-plane support",
            },
        },
        "evaluation_metrics": {
            "detection": ["keypoint_reprojection_error_px", "target_in_frame_rate"],
            "localization": ["translation_error_mm", "yaw_error_deg"],
            "depth": ["valid_depth_fraction", "surface_depth_residual_mm"],
        },
        "visibility_rule": (
            "inside_image_margin means projection coverage only. Occlusion-aware visibility "
            "requires later semantic/instance masks and is not claimed in Step 22.1."
        ),
    }
    schema_path = output_dir / "step_22_visual_target_schema.json"
    schema_path.write_text(
        json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest_frames: dict[str, dict[str, object]] = {}
    overlay_paths: list[Path] = []
    all_points_inside = True
    minimum_edge_margin = float("inf")
    bay_frame_count = 0
    for label, frame in audit["frames"].items():
        rgb_path = resolve_frame_file(audit_path, frame["rgb_path"])
        depth_path = resolve_frame_file(audit_path, frame["depth_path"])
        image = Image.open(rgb_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        targets = frame["targets"]

        draw.rectangle((0, 0, width, 31), fill=(10, 15, 22))
        draw.text((10, 9), f"Step 22.1 ground-truth annotation | {label}", fill=(240, 244, 250))

        battery_name = next(
            (name for name in ("old_battery_center", "new_battery_center") if name in targets),
            None,
        )
        annotations: dict[str, object] = {}
        if battery_name is not None:
            battery_xy = point(targets, battery_name)
            draw_cross(draw, battery_xy, (70, 255, 110))
            draw.text((battery_xy[0] + 11, battery_xy[1] - 15), "battery center", fill=(70, 255, 110))
            annotations["battery_pack"] = {
                "center": target_record(targets[battery_name]),
                "label_type": "geometry_projection",
            }

        if all(name in targets for name in BAY_CORNER_ORDER):
            bay_frame_count += 1
            polygon = [point(targets, name) for name in BAY_CORNER_ORDER]
            draw.line((*polygon, polygon[0]), fill=(35, 225, 255), width=3, joint="curve")
            for corner_xy in polygon:
                draw.ellipse(
                    (
                        corner_xy[0] - 4,
                        corner_xy[1] - 4,
                        corner_xy[0] + 4,
                        corner_xy[1] + 4,
                    ),
                    fill=(35, 225, 255),
                )
            center_xy = point(targets, "bay_mouth_center")
            draw_cross(draw, center_xy, (255, 205, 40))
            draw.text((center_xy[0] + 11, center_xy[1] - 15), "bay mouth", fill=(255, 205, 40))
            annotations["battery_bay_mouth"] = {
                "center": target_record(targets["bay_mouth_center"]),
                "corners": {
                    name: target_record(targets[name]) for name in BAY_CORNER_ORDER
                },
                "polygon_pixel_uv": [[round(x, 3), round(y, 3)] for x, y in polygon],
                "label_type": "geometry_projection",
            }

        annotated_points = [
            point(targets, name)
            for name in targets
            if name.endswith("_center") or name in BAY_CORNER_ORDER
        ]
        for x, y in annotated_points:
            inside = 0.0 <= x < width and 0.0 <= y < height
            all_points_inside = all_points_inside and inside
            minimum_edge_margin = min(
                minimum_edge_margin,
                x,
                y,
                width - 1.0 - x,
                height - 1.0 - y,
            )

        overlay_path = output_dir / f"{label}_targets_overlay.png"
        image.save(overlay_path)
        overlay_paths.append(overlay_path)
        manifest_frames[label] = {
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "overlay_path": str(overlay_path),
            "camera_world_position_m": frame["camera_world_position_m"],
            "camera_world_quaternion_ros": frame["camera_world_quaternion_ros"],
            "annotations": annotations,
        }

    overview_path = output_dir / "step_22_visual_targets_overview.png"
    overview = Image.new("RGB", (2 * width, 2 * height), color=(10, 15, 22))
    for index, overlay_path in enumerate(overlay_paths):
        overview.paste(
            Image.open(overlay_path).convert("RGB"),
            ((index % 2) * width, (index // 2) * height),
        )
    overview.save(overview_path)

    manifest = {
        "stage": 7,
        "step": "22.1",
        "source_audit": str(audit_path),
        "source_audit_sha256": sha256(audit_path),
        "schema": str(schema_path),
        "overview_path": str(overview_path),
        "resolution": [width, height],
        "summary": {
            "frame_count": len(manifest_frames),
            "bay_annotated_frame_count": bay_frame_count,
            "all_projected_targets_inside_image": all_points_inside,
            "minimum_projected_target_edge_margin_px": round(minimum_edge_margin, 3),
        },
        "frames": manifest_frames,
    }
    manifest_path = output_dir / "step_22_visual_target_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_ANNOTATION_RESULT: SUCCESS "
        f"frames={len(manifest_frames)} bay_frames={bay_frame_count} "
        f"all_inside={all_points_inside} min_edge_margin_px={minimum_edge_margin:.1f} "
        f"output={output_dir}"
    )


if __name__ == "__main__":
    main()
