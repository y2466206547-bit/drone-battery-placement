#!/usr/bin/env python3
"""Truth-isolated Step 23.9 wrist empty-bay route localization.

Inference reads one sanitized wrist RGB-D packet, a frozen detector-bias
calibration, and the controller's pre-entry reference.  It never reads the
Isaac Sim audit target block.  The dark aperture detector is the frozen Step
22.5 method; only the independently calibrated view bias is removed before
the corrected pixel ray is intersected with the known bay entrance plane.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    from run_step_22_5_empty_bay_observation_baseline import (
        detect_empty_bay_aperture,
    )
    from step_22_6_visual_correction import (
        build_shadow_correction,
        intersect_pixel_ray_with_world_x_plane,
    )
    from step_23_6_wrist_old_battery_shadow import load_sensor_frame
except ModuleNotFoundError:
    from tools.run_step_22_5_empty_bay_observation_baseline import (
        detect_empty_bay_aperture,
    )
    from tools.step_22_6_visual_correction import (
        build_shadow_correction,
        intersect_pixel_ray_with_world_x_plane,
    )
    from tools.step_23_6_wrist_old_battery_shadow import load_sensor_frame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = (
    PROJECT_ROOT
    / "results/step_23_9_wrist_empty_bay_route_view_bias_calibration.json"
)
STEP_24_2_DEPTH_CONTOUR_CALIBRATION = (
    PROJECT_ROOT
    / "results/step_24_2_wrist_empty_bay_depth_contour_calibration.json"
)
BAY_ENTRANCE_PLANE_WORLD_X_M = 0.4494413
NOMINAL_BAY_CENTER_WORLD_M = np.array(
    [BAY_ENTRANCE_PLANE_WORLD_X_M, -0.250, 0.320]
)
DEFAULT_UNCERTAINTY_M = 0.0015
# The wrist view occupies fewer pixels than the fixed Step 22 view.  Its
# measured aperture depth is 380--420 mm; narrowing to that physical band
# separates it from the surrounding drone shell.  The slightly relaxed
# luminance ceiling covers GUI/headless exposure variation without changing
# the frozen detector-to-mouth bias.  A 250-pixel floor still rejects the
# small renderer speckles and struts in this ROI.
WRIST_APERTURE_LUMINANCE_MAX = 90.0
WRIST_APERTURE_DEPTH_RANGE_MM = (380, 420)
WRIST_APERTURE_MIN_COMPONENT_AREA_PX = 250
DEPTH_CONTOUR_MINIMUM_SAMPLE_COUNT = 8


def refine_rim_center_from_depth_contour(
    depth_mm: np.ndarray,
    bbox_xyxy: list[int],
    *,
    entrance_depth_mm: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate the aperture rim at subpixel depth-threshold crossings.

    The Step 23 detector deliberately used integer connected-component
    extrema.  Step 24.2 retains that component as the spatial gate, then
    interpolates only the already-selected component's 380 mm entrance
    contour.  This removes one-pixel quantization without reading a target
    pose, audit overlay, or environment perturbation.
    """

    depth = np.asarray(depth_mm, dtype=float)
    x_min, y_min, x_max, y_max = (
        int(value) for value in bbox_xyxy
    )

    def crossing(
        first_value: float,
        second_value: float,
        threshold: float,
        first_index: int,
    ) -> float:
        delta = second_value - first_value
        if abs(delta) < 1e-12:
            return float(first_index) + 0.5
        return float(first_index) + (
            threshold - first_value
        ) / delta

    row_start = int(round(y_min + 0.25 * (y_max - y_min)))
    row_stop = int(round(y_min + 0.75 * (y_max - y_min)))
    horizontal_centers: list[float] = []
    for row in range(row_start, row_stop + 1):
        left_crossing: float | None = None
        right_crossing: float | None = None
        for column in range(
            max(1, x_min - 6),
            min(depth.shape[1] - 1, x_min + 7),
        ):
            if (
                depth[row, column - 1] < entrance_depth_mm
                <= depth[row, column]
            ):
                left_crossing = crossing(
                    depth[row, column - 1],
                    depth[row, column],
                    entrance_depth_mm,
                    column - 1,
                )
                break
        for column in range(
            min(depth.shape[1] - 2, x_max + 6),
            max(0, x_max - 7),
            -1,
        ):
            if (
                depth[row, column] >= entrance_depth_mm
                > depth[row, column + 1]
            ):
                right_crossing = crossing(
                    depth[row, column],
                    depth[row, column + 1],
                    entrance_depth_mm,
                    column,
                )
                break
        if (
            left_crossing is not None
            and right_crossing is not None
            and right_crossing - left_crossing > 20.0
        ):
            horizontal_centers.append(
                0.5 * (left_crossing + right_crossing)
            )

    column_start = int(round(x_min + 0.25 * (x_max - x_min)))
    column_stop = int(round(x_min + 0.75 * (x_max - x_min)))
    top_crossings: list[float] = []
    for column in range(column_start, column_stop + 1):
        for row in range(
            max(1, y_min - 6),
            min(depth.shape[0] - 1, y_min + 7),
        ):
            if (
                depth[row - 1, column] < entrance_depth_mm
                <= depth[row, column]
            ):
                top_crossings.append(
                    crossing(
                        depth[row - 1, column],
                        depth[row, column],
                        entrance_depth_mm,
                        row - 1,
                    )
                )
                break

    if (
        len(horizontal_centers) < DEPTH_CONTOUR_MINIMUM_SAMPLE_COUNT
        or len(top_crossings) < DEPTH_CONTOUR_MINIMUM_SAMPLE_COUNT
    ):
        raise RuntimeError(
            "Insufficient valid aperture depth-contour crossings: "
            f"horizontal={len(horizontal_centers)}, "
            f"vertical={len(top_crossings)}, "
            f"required={DEPTH_CONTOUR_MINIMUM_SAMPLE_COUNT}"
        )

    center = np.asarray(
        [
            np.median(horizontal_centers),
            np.median(top_crossings),
        ],
        dtype=float,
    )
    diagnostics = {
        "method": "subpixel_380mm_depth_contour",
        "entrance_depth_mm": entrance_depth_mm,
        "minimum_sample_count": DEPTH_CONTOUR_MINIMUM_SAMPLE_COUNT,
        "horizontal_sample_count": len(horizontal_centers),
        "vertical_sample_count": len(top_crossings),
        "horizontal_center_median_uv": round(
            float(center[0]),
            6,
        ),
        "top_crossing_median_uv": round(float(center[1]), 6),
    }
    return center, diagnostics


def localize_wrist_empty_bay(
    *,
    sensor_frame_path: Path,
    calibration_path: Path,
    controller_reference_world_m: np.ndarray,
    uncertainty_m: float = DEFAULT_UNCERTAINTY_M,
) -> tuple[dict[str, Any], Image.Image]:
    """Return one bounded shadow recommendation and detector overlay."""

    packet = load_sensor_frame(sensor_frame_path.resolve())
    calibration = json.loads(
        calibration_path.resolve().read_text(encoding="utf-8")
    )
    calibration_schema = calibration.get("schema")
    supported_calibrations = {
        "step_23_9_wrist_empty_bay_bias_v1",
        "step_24_2_wrist_empty_bay_depth_contour_bias_v1",
    }
    if calibration_schema not in supported_calibrations:
        raise ValueError("Unsupported Step 23.9 view-bias calibration")
    if calibration.get("ground_truth_accessed_at_runtime") is not False:
        raise ValueError("Calibration does not certify runtime truth isolation")

    rgb = np.asarray(
        Image.open(packet["_rgb_path"]).convert("RGB"),
        dtype=np.uint8,
    )
    depth_mm = np.asarray(
        Image.open(packet["_depth_path"]),
        dtype=np.uint16,
    )
    prediction, candidates, component_mask = detect_empty_bay_aperture(
        rgb,
        depth_mm,
        luminance_max=WRIST_APERTURE_LUMINANCE_MAX,
        depth_range_mm=WRIST_APERTURE_DEPTH_RANGE_MM,
        minimum_component_area_px=WRIST_APERTURE_MIN_COMPONENT_AREA_PX,
    )
    integer_component_center = np.asarray(
        prediction["entrance_rim_center_uv"],
        dtype=float,
    )
    depth_contour: dict[str, Any] | None = None
    if (
        calibration_schema
        == "step_24_2_wrist_empty_bay_depth_contour_bias_v1"
    ):
        raw_center, depth_contour = (
            refine_rim_center_from_depth_contour(
                depth_mm,
                prediction["bbox_xyxy"],
                entrance_depth_mm=float(
                    calibration["entrance_depth_contour_mm"]
                ),
            )
        )
    else:
        raw_center = integer_component_center
    calibrated_bias = np.asarray(
        calibration["detector_to_mouth_pixel_bias_uv"],
        dtype=float,
    )
    corrected_center = raw_center - calibrated_bias
    estimated_center, ray_scale = intersect_pixel_ray_with_world_x_plane(
        pixel_uv=corrected_center,
        intrinsics_px=np.asarray(packet["intrinsics_px"], dtype=float),
        camera_position_world_m=np.asarray(
            packet["camera_world_position_m"],
            dtype=float,
        ),
        camera_quaternion_ros_wxyz=np.asarray(
            packet["camera_world_quaternion_ros_wxyz"],
            dtype=float,
        ),
        plane_world_x_m=BAY_ENTRANCE_PLANE_WORLD_X_M,
    )
    recommendation = build_shadow_correction(
        estimated_bay_center_world_m=estimated_center,
        controller_reference_world_m=np.asarray(
            controller_reference_world_m,
            dtype=float,
        ),
        corrected_center_uv=corrected_center,
        image_size_wh=tuple(
            int(value) for value in packet["image_size_wh"]
        ),
        uncertainty_m=uncertainty_m,
        observation_valid=bool(prediction["accepted"]),
        max_component_m=0.003,
        max_norm_m=0.003,
    )

    overlay_array = rgb.copy()
    tint = np.array([25, 230, 220], dtype=np.float32)
    overlay_array[component_mask] = np.clip(
        0.55 * overlay_array[component_mask].astype(np.float32)
        + 0.45 * tint,
        0,
        255,
    ).astype(np.uint8)
    overlay = Image.fromarray(overlay_array, mode="RGB")
    draw = ImageDraw.Draw(overlay)
    bbox = tuple(int(value) for value in prediction["bbox_xyxy"])
    draw.rectangle(bbox, outline=(0, 255, 0), width=2)
    u_raw, v_raw = raw_center
    draw.line(
        (u_raw - 6, v_raw, u_raw + 6, v_raw),
        fill=(255, 0, 255),
        width=2,
    )
    draw.line(
        (u_raw, v_raw - 6, u_raw, v_raw + 6),
        fill=(255, 0, 255),
        width=2,
    )
    u_corrected, v_corrected = corrected_center
    draw.line(
        (
            u_corrected - 6,
            v_corrected,
            u_corrected + 6,
            v_corrected,
        ),
        fill=(255, 220, 0),
        width=2,
    )
    draw.line(
        (
            u_corrected,
            v_corrected - 6,
            u_corrected,
            v_corrected + 6,
        ),
        fill=(255, 220, 0),
        width=2,
    )

    result: dict[str, Any] = {
        "stage": 7,
        "step": (
            "24.2"
            if calibration_schema
            == "step_24_2_wrist_empty_bay_depth_contour_bias_v1"
            else "23.9"
        ),
        "schema": (
            "step_24_2_wrist_empty_bay_localization_v1"
            if calibration_schema
            == "step_24_2_wrist_empty_bay_depth_contour_bias_v1"
            else "step_23_9_wrist_empty_bay_localization_v1"
        ),
        "method": (
            "truth-isolated wrist RGB-D dark-aperture detection, frozen "
            "view-bias removal and known entrance-plane ray intersection"
        ),
        "ground_truth_accessed": False,
        "sensor_packet": str(sensor_frame_path.resolve()),
        "calibration": str(calibration_path.resolve()),
        "rgb_sha256": packet["rgb_sha256"],
        "depth_sha256": packet["depth_sha256"],
        "detector": {
            "luminance_max": WRIST_APERTURE_LUMINANCE_MAX,
            "depth_range_mm": list(WRIST_APERTURE_DEPTH_RANGE_MM),
            "minimum_component_area_px": (
                WRIST_APERTURE_MIN_COMPONENT_AREA_PX
            ),
            "prediction": prediction,
            "candidate_count": len(candidates),
            "integer_component_entrance_rim_center_uv": np.round(
                integer_component_center,
                4,
            ).tolist(),
            "depth_contour_refinement": depth_contour,
            "raw_entrance_rim_center_uv": np.round(
                raw_center,
                4,
            ).tolist(),
            "calibrated_detector_to_mouth_bias_uv": np.round(
                calibrated_bias,
                4,
            ).tolist(),
            "corrected_mouth_center_uv": np.round(
                corrected_center,
                4,
            ).tolist(),
        },
        "entrance_plane_world_x_m": BAY_ENTRANCE_PLANE_WORLD_X_M,
        "ray_plane_distance_scale_m": round(ray_scale, 7),
        "recommendation": recommendation,
        "runtime_contract": {
            "robot_motion_state_added_by_inference": False,
            "per_frame_control_output_is_zero": True,
            "allowed_future_use": (
                "median aggregate at contact-free pre-entry only"
            ),
            "force_insert_new_unchanged": True,
        },
    }
    return result, overlay


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-frame", type=Path, required=True)
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
    )
    parser.add_argument(
        "--controller-reference-yz-mm",
        type=float,
        nargs=2,
        default=(-250.0, 320.0),
        metavar=("Y", "Z"),
    )
    parser.add_argument(
        "--uncertainty-mm",
        type=float,
        default=DEFAULT_UNCERTAINTY_M * 1000.0,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    args = parser.parse_args()

    reference = NOMINAL_BAY_CENTER_WORLD_M.copy()
    reference[1:] = (
        np.asarray(args.controller_reference_yz_mm, dtype=float) / 1000.0
    )
    result, overlay = localize_wrist_empty_bay(
        sensor_frame_path=args.sensor_frame,
        calibration_path=args.calibration,
        controller_reference_world_m=reference,
        uncertainty_m=args.uncertainty_mm / 1000.0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.overlay.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    overlay.save(args.overlay)
    recommendation = result["recommendation"]
    print(
        "STEP_23_9_WRIST_EMPTY_BAY: "
        f"{'ACCEPTED' if recommendation['accepted_for_future_contact_free_use'] else 'REJECTED'} "
        f"estimated_yz_mm="
        f"{np.round(np.asarray(recommendation['estimated_bay_center_world_m'])[1:] * 1000.0, 4)} "
        f"suggestion_yz_mm={recommendation['suggested_correction_yz_mm']} "
        "applied_to_control=False"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
