#!/usr/bin/env python3
"""Build the curated Step-25.2 truth-isolated sample index from raw runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_25_2_collection_protocol_v2.json"
RUN_MANIFEST = RESULTS / "step_25_2_collection_run_manifest.json"
DEFAULT_SAMPLES = RESULTS / "step_25_2_dataset_samples.jsonl"
DEFAULT_MANIFEST = RESULTS / "step_25_2_dataset_manifest.json"
EXPERT_SHA256 = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"


FEATURE_NAMES = [
    "reported_camera_position_x_m",
    "reported_camera_position_y_m",
    "reported_camera_position_z_m",
    "reported_camera_quaternion_w",
    "reported_camera_quaternion_x",
    "reported_camera_quaternion_y",
    "reported_camera_quaternion_z",
    "observation_age_ms",
    "sequence_id",
    "valid_depth_fraction",
    "ray_plane_distance_scale_m",
    "detector_area_px",
    "detector_bbox_aspect",
    "detector_centroid_u_px",
    "detector_centroid_v_px",
    "detector_median_depth_m",
    "detector_score",
    "detector_candidate_count",
    "refined_rim_center_u_px",
    "refined_rim_center_v_px",
    "uncertainty_mm",
    "spatial_accepted",
    "gate_observation_valid",
    "gate_finite",
    "gate_inside_image_margin",
    "gate_component_bounded",
    "gate_norm_bounded",
    "gate_uncertainty_bounded",
    "temporally_accepted",
    "would_forward_shadow_recommendation",
    "suggestion_jump_mm",
    "suggestion_jump_available",
    "consecutive_valid",
    "consecutive_drops",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"{path} must contain one JSON object")
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def relative_existing(path_text: str) -> Path:
    path = Path(path_text).resolve()
    try:
        path.relative_to(ROOT)
    except ValueError as error:
        raise RuntimeError(f"Asset outside project root: {path}") from error
    if not path.is_file():
        raise RuntimeError(f"Missing raw asset: {path}")
    return path


def feature_vector(
    frame: dict[str, Any],
    sensor: dict[str, Any],
) -> list[float]:
    prediction = frame["detector"]["prediction"]
    refinement = frame["detector"]["depth_contour_refinement"]
    recommendation = frame["recommendation"]
    gates = recommendation["gates"]
    temporal = frame["temporal"]
    position = sensor["camera_world_position_m"]
    quaternion = sensor["camera_world_quaternion_ros_wxyz"]
    values = [
        *position,
        *quaternion,
        temporal["observation_age_ms"],
        frame["sequence_id"],
        sensor["valid_depth_fraction"],
        frame["ray_plane_distance_scale_m"],
        prediction["area_px"],
        prediction["bbox_aspect"],
        *prediction["centroid_uv"],
        prediction["median_depth_m"],
        prediction["score"],
        frame["detector"]["candidate_count"],
        *frame["detector"]["raw_entrance_rim_center_uv"],
        recommendation["uncertainty_mm"],
        recommendation["accepted_for_future_contact_free_use"],
        gates["observation_valid"],
        gates["finite"],
        gates["inside_image_margin"],
        gates["component_bounded"],
        gates["norm_bounded"],
        gates["uncertainty_bounded"],
        temporal["temporally_accepted"],
        temporal["would_forward_shadow_recommendation"],
        temporal.get("suggestion_jump_mm", 0.0),
        "suggestion_jump_mm" in temporal,
        temporal["consecutive_valid"],
        temporal["consecutive_drops"],
    ]
    if len(values) != len(FEATURE_NAMES):
        raise RuntimeError(
            f"Feature length {len(values)} differs from {len(FEATURE_NAMES)}"
        )
    return [float(value) for value in values]


def sample_id(
    condition_id: str,
    run_id: str,
    sequence_id: int,
    rgb_hash: str,
    depth_hash: str,
) -> str:
    value = (
        f"{condition_id}/{run_id}/{sequence_id}/{rgb_hash}/{depth_hash}"
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_sample(
    *,
    condition: dict[str, Any],
    run: dict[str, Any],
    runtime: dict[str, Any],
    frame: dict[str, Any],
) -> dict[str, Any]:
    sensor_path = relative_existing(frame["sensor_frame_path"])
    sensor = load_json(sensor_path)
    rgb_path = relative_existing(sensor["rgb_path"])
    depth_path = relative_existing(sensor["depth_path"])
    rgb_hash = sha256(rgb_path)
    depth_hash = sha256(depth_path)
    if rgb_hash != sensor["rgb_sha256"] or rgb_hash != frame["rgb_sha256"]:
        raise RuntimeError(f"RGB hash mismatch in {sensor_path}")
    if (
        depth_hash != sensor["depth_sha256"]
        or depth_hash != frame["depth_sha256"]
    ):
        raise RuntimeError(f"Depth hash mismatch in {sensor_path}")
    if sensor["truth_isolation"] != {
        "contains_projected_targets": False,
        "contains_runtime_object_pose": False,
        "intended_use": "vision_inference_input",
    }:
        raise RuntimeError(f"Sensor truth isolation differs: {sensor_path}")
    application = runtime["visual_preentry_application"]
    sequence_id = int(frame["sequence_id"])
    accepted_for_label = bool(
        application["accepted"]
        and frame["recommendation"][
            "accepted_for_future_contact_free_use"
        ]
        and frame["temporal"]["would_forward_shadow_recommendation"]
        and sequence_id
        in application["consensus_inlier_sequence_ids"]
    )
    label = (
        application["aggregated_correction_yz_mm"]
        if accepted_for_label
        else [0.0, 0.0]
    )
    run_id = run["run_id"]
    return {
        "sample_schema": "step_25_2_lfd_curated_sample_v1",
        "sample_id": sample_id(
            condition["condition_id"],
            run_id,
            sequence_id,
            rgb_hash,
            depth_hash,
        ),
        "group_metadata_not_model_input": {
            "condition_id": condition["condition_id"],
            "run_id": run_id,
            "split": condition["split"],
            "sequence_id": sequence_id,
        },
        "model_input": {
            "rgb_path": rgb_path.relative_to(ROOT).as_posix(),
            "depth_mm_path": depth_path.relative_to(ROOT).as_posix(),
            "rgb_sha256": rgb_hash,
            "depth_sha256": depth_hash,
            "intrinsics_px": sensor["intrinsics_px"],
            "reported_camera_world_position_m": sensor[
                "camera_world_position_m"
            ],
            "reported_camera_world_quaternion_ros_wxyz": sensor[
                "camera_world_quaternion_ros_wxyz"
            ],
            "observation_age_ms": frame["temporal"][
                "observation_age_ms"
            ],
            "sequence_id": sequence_id,
            "valid_depth_fraction": sensor["valid_depth_fraction"],
            "spatial_temporal_gate_feature_names": FEATURE_NAMES,
            "spatial_temporal_gate_feature_vector": feature_vector(
                frame,
                sensor,
            ),
        },
        "expert_target": {
            "classification": "accept" if accepted_for_label else "reject",
            "correction_yz_mm": [float(value) for value in label],
            "source": (
                "runtime.visual_preentry_application."
                "aggregated_correction_yz_mm"
                if accepted_for_label
                else "per-frame spatial/temporal/consensus rejection"
            ),
            "expert_sha256": EXPERT_SHA256,
        },
        "safety_attestation": {
            "frame_applied_to_control": frame["applied_to_control"],
            "frame_applied_control_correction_world_m": frame[
                "applied_control_correction_world_m"
            ],
            "learned_output_controls_robot": False,
            "environment_truth_available_to_model": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-output", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = load_json(PROTOCOL)
    run_manifest = load_json(RUN_MANIFEST)
    if not run_manifest.get("complete"):
        raise RuntimeError("Step-25.2 collection run manifest is incomplete")
    runs = {
        row["condition_id"]: row
        for row in run_manifest["runs"]
        if row["role"] == "accepted_demonstration"
    }
    conditions = protocol["demonstration_conditions"]
    if len(runs) != 20 or len(conditions) != 20:
        raise RuntimeError("Expected exactly 20 demonstration executions")
    samples: list[dict[str, Any]] = []
    condition_records: list[dict[str, Any]] = []
    for condition in conditions:
        condition_id = condition["condition_id"]
        if condition_id not in runs:
            raise RuntimeError(f"Missing demonstration run: {condition_id}")
        run = runs[condition_id]
        runtime_path = (
            ROOT / run["output_directory"] / "step_25_2_runtime.json"
        )
        runtime = load_json(runtime_path)
        application = runtime["visual_preentry_application"]
        if not application["accepted"]:
            raise RuntimeError(
                f"Expert label was not accepted: {condition_id}"
            )
        frames = runtime["frames"]
        if len(frames) != 18:
            raise RuntimeError(
                f"{condition_id} has {len(frames)} frames, expected 18"
            )
        condition_samples = [
            build_sample(
                condition=condition,
                run=run,
                runtime=runtime,
                frame=frame,
            )
            for frame in frames
        ]
        samples.extend(condition_samples)
        condition_records.append(
            {
                "condition_id": condition_id,
                "split": condition["split"],
                "run_id": run["run_id"],
                "sample_count": len(condition_samples),
                "accepted_sample_count": sum(
                    row["expert_target"]["classification"] == "accept"
                    for row in condition_samples
                ),
                "rejected_sample_count": sum(
                    row["expert_target"]["classification"] == "reject"
                    for row in condition_samples
                ),
                "runtime_path": runtime_path.relative_to(ROOT).as_posix(),
                "runtime_sha256": sha256(runtime_path),
                "expert_correction_yz_mm": application[
                    "aggregated_correction_yz_mm"
                ],
                "runtime_result": run["result"],
                "unsafe_text_detected": run["unsafe_text_detected"],
            }
        )
    args.samples_output.parent.mkdir(parents=True, exist_ok=True)
    args.samples_output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in samples
        ),
        encoding="utf-8",
    )
    split_counts = {
        split: sum(
            row["group_metadata_not_model_input"]["split"] == split
            for row in samples
        )
        for split in ("train", "validation", "test")
    }
    manifest = {
        "schema": "step_25_2_lfd_dataset_manifest_v1",
        "date": "2026-07-30",
        "status": "curated",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "collection_run_manifest_path": RUN_MANIFEST.relative_to(
            ROOT
        ).as_posix(),
        "collection_run_manifest_sha256": sha256(RUN_MANIFEST),
        "sample_index_path": args.samples_output.relative_to(ROOT).as_posix(),
        "sample_index_sha256": sha256(args.samples_output),
        "feature_names": FEATURE_NAMES,
        "condition_count": len(condition_records),
        "sample_count": len(samples),
        "split_sample_counts": split_counts,
        "accepted_sample_count": sum(
            row["expert_target"]["classification"] == "accept"
            for row in samples
        ),
        "rejected_sample_count": sum(
            row["expert_target"]["classification"] == "reject"
            for row in samples
        ),
        "conditions": condition_records,
        "truth_isolation": {
            "model_input_is_explicit_allowlist": True,
            "environment_truth_available_to_model": False,
            "split_and_condition_metadata_outside_model_input": True,
            "projected_overlays_indexed_as_model_input": False,
            "runtime_object_pose_indexed_as_model_input": False,
        },
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    write_json(args.manifest_output, manifest)
    print(
        "STEP_25_2_DATASET_BUILD: PASS "
        f"({len(condition_records)} conditions, {len(samples)} unique "
        f"observations, split {split_counts['train']}/"
        f"{split_counts['validation']}/{split_counts['test']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
