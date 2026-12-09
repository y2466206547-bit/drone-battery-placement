#!/usr/bin/env python3
"""Evaluate the accepted Step 22.8 live RGB-D shadow-stream artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "results"
    / "step_22_8_runtime_shadow_nominal_final"
    / "step_22_8_runtime_shadow.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "step_22_8_runtime_shadow_evaluation.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def resolve_artifact_path(value: str, input_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (input_path.parent / path).resolve()


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    frames = payload["frames"]
    summary = payload["summary"]

    rgb_hashes: list[str] = []
    stored_hashes_match = True
    image_shapes_valid = True
    all_artifacts_exist = True
    for frame in frames:
        rgb_path = resolve_artifact_path(frame["rgb_path"], input_path)
        depth_path = resolve_artifact_path(frame["depth_path"], input_path)
        if not rgb_path.is_file() or not depth_path.is_file():
            all_artifacts_exist = False
            continue
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(depth_path) as image:
            depth = np.asarray(image)
        image_shapes_valid = bool(
            image_shapes_valid
            and rgb.shape == (480, 640, 3)
            and depth.shape == (480, 640)
        )
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        rgb_hashes.append(digest)
        stored_hashes_match = bool(
            stored_hashes_match and digest == frame["rgb_sha256"]
        )

    stable_tail_start = int(summary["stable_tail_start_index"])
    stable_tail = frames[stable_tail_start:]
    warmup = frames[:stable_tail_start]
    suggestions = np.asarray(
        [
            frame["spatial"]["recommendation"][
                "suggested_correction_world_m"
            ]
            for frame in stable_tail
        ],
        dtype=float,
    )
    yz_suggestions_mm = suggestions[:, 1:] * 1000.0
    jumps_mm = np.linalg.norm(np.diff(yz_suggestions_mm, axis=0), axis=1)

    checks = {
        "metadata_step_is_22_8": payload["step"] == "22.8",
        "ground_truth_not_accessed": payload["ground_truth_accessed"] is False,
        "controller_target_not_modified": (
            payload["controller_target_modified"] is False
        ),
        "frame_count_is_15": len(frames) == 15,
        "sequence_ids_are_contiguous": [
            frame["sequence_id"] for frame in frames
        ]
        == list(range(len(frames))),
        "simulation_times_strictly_increase": all(
            right["simulation_time_s"] > left["simulation_time_s"]
            for left, right in zip(frames, frames[1:])
        ),
        "all_rgb_and_depth_artifacts_exist": all_artifacts_exist,
        "all_image_shapes_are_640x480": image_shapes_valid,
        "stored_rgb_hashes_match_pixels": stored_hashes_match,
        "all_15_rgb_frames_are_unique": len(set(rgb_hashes)) == 15,
        "warmup_frames_are_safely_blocked": all(
            not frame["temporal"]["would_forward_shadow_recommendation"]
            for frame in warmup
        ),
        "stable_tail_has_at_least_10_frames": len(stable_tail) >= 10,
        "stable_tail_spatially_accepted": all(
            frame["detection_error"] is None
            and frame["spatial"]["recommendation"][
                "accepted_for_future_contact_free_use"
            ]
            for frame in stable_tail
        ),
        "at_least_10_temporal_frames_accepted": (
            int(summary["temporal_accepted_count"]) >= 10
        ),
        "final_state_is_tracking": (
            summary["final_temporal_state"] == "tracking_shadow"
        ),
        "stable_tail_jump_within_1_5_mm": (
            len(jumps_mm) == 0 or float(np.max(jumps_mm)) <= 1.5
        ),
        "all_control_outputs_are_zero": all(
            not frame["temporal"]["applied_to_control"]
            and frame["temporal"]["applied_control_correction_world_m"]
            == [0.0, 0.0, 0.0]
            for frame in frames
        ),
    }
    evaluation = {
        "stage": 7,
        "step": "22.8",
        "input": str(input_path),
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "frame_count": len(frames),
            "warmup_rejected_count": len(warmup),
            "stable_tail_frame_count": len(stable_tail),
            "spatial_accepted_count": int(
                summary["spatial_accepted_count"]
            ),
            "temporal_accepted_count": int(
                summary["temporal_accepted_count"]
            ),
            "unique_rgb_frame_count": len(set(rgb_hashes)),
            "suggestion_y_mm_range": [
                round(float(np.min(yz_suggestions_mm[:, 0])), 4),
                round(float(np.max(yz_suggestions_mm[:, 0])), 4),
            ],
            "suggestion_z_mm_range": [
                round(float(np.min(yz_suggestions_mm[:, 1])), 4),
                round(float(np.max(yz_suggestions_mm[:, 1])), 4),
            ],
            "suggestion_yz_mean_mm": np.round(
                np.mean(yz_suggestions_mm, axis=0), 4
            ).tolist(),
            "suggestion_yz_std_mm": np.round(
                np.std(yz_suggestions_mm, axis=0), 4
            ).tolist(),
            "max_adjacent_suggestion_jump_mm": round(
                float(np.max(jumps_mm)), 4
            ),
        },
        "control_boundary": {
            "visual_control_enabled": False,
            "applied_to_control": False,
            "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        },
    }
    args.output.resolve().write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_22_8_RUNTIME_SHADOW: "
        f"{'PASS' if evaluation['passed'] else 'FAIL'} "
        f"frames={len(frames)} stable_tail={len(stable_tail)} "
        f"tracking={summary['temporal_accepted_count']} "
        f"unique_rgb={len(set(rgb_hashes))} "
        f"max_jump_mm={evaluation['metrics']['max_adjacent_suggestion_jump_mm']}"
    )
    return 0 if evaluation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
