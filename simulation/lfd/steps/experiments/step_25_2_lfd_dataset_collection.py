#!/usr/bin/env python3
"""Run the adopted Step-25.2 LfD demonstration and fault collection matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any


DATE = "2026-07-30"
EXPERT_SHA256 = "5f9f2987555683c049aa7f82166ed8b7fcc44976e00e76c1d7a02aa857600e92"
MATRIX_SCHEMA = "step_25_2_collection_protocol_v2"


def project_root() -> Path:
    path = Path(__file__).resolve()
    for candidate in path.parents:
        if (candidate / "pick_place_ik.py").is_file():
            return candidate
    raise RuntimeError("Could not locate drone_battery_swap_sim project root")


ROOT = project_root()
RESULTS = ROOT / "results"
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
EXPERT = ROOT / "pick_place_ik.py"
SOURCE_MATRIX = RESULTS / "step_25_1_condition_matrix.json"
OLD_REFERENCE_DIR = RESULTS / "step_23_7_wrist_old_multiview_probe_nominal"
DEFAULT_PROTOCOL = RESULTS / "step_25_2_collection_protocol_v2.json"
DEFAULT_RAW_ROOT = RESULTS / "step_25_2_dataset_raw"
DEFAULT_RUN_MANIFEST = RESULTS / "step_25_2_collection_run_manifest.json"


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


def adopted_protocol() -> dict[str, Any]:
    """Separate learnable empty-bay conditions from system fault executions."""

    source = load_json(SOURCE_MATRIX)
    source_conditions = source["conditions"]
    demonstrations = [
        dict(row)
        for row in source_conditions
        if row["role"] == "accepted_demonstration"
    ]
    demonstrations.extend(
        [
            {
                "condition_id": "test_unseen_y_pos_0p55_z_pos_0p16",
                "split": "test",
                "role": "accepted_demonstration",
                "seed": 252203,
                "cli_perturbations": {
                    "bay_body_translation_error_mm": [0.0, 0.55, 0.16],
                    "physical_mount_translation_error_mm": [0.0, 0.0, 0.0],
                    "physical_mount_rpy_error_deg": [0.0, 0.0, 0.0],
                    "reported_hand_eye_translation_error_mm": [0.0, 0.0, 0.0],
                    "reported_hand_eye_rpy_error_deg": [0.0, 0.0, 0.0],
                    "wrist_observation_delay_ms": 0.0,
                },
                "planned_unique_observations": 18,
                "minimum_unique_observations": 16,
                "expected_runtime_outcome": "accepted_tracking",
                "expert_label_contract": "accepted_aggregate_yz_mm",
                "environment_truth_available_to_model": False,
            },
            {
                "condition_id": "test_unseen_y_neg_0p55_z_neg_0p16",
                "split": "test",
                "role": "accepted_demonstration",
                "seed": 252204,
                "cli_perturbations": {
                    "bay_body_translation_error_mm": [0.0, -0.55, -0.16],
                    "physical_mount_translation_error_mm": [0.0, 0.0, 0.0],
                    "physical_mount_rpy_error_deg": [0.0, 0.0, 0.0],
                    "reported_hand_eye_translation_error_mm": [0.0, 0.0, 0.0],
                    "reported_hand_eye_rpy_error_deg": [0.0, 0.0, 0.0],
                    "wrist_observation_delay_ms": 0.0,
                },
                "planned_unique_observations": 18,
                "minimum_unique_observations": 16,
                "expected_runtime_outcome": "accepted_tracking",
                "expert_label_contract": "accepted_aggregate_yz_mm",
                "environment_truth_available_to_model": False,
            },
        ]
    )
    for row in demonstrations:
        row["planned_unique_observations"] = 18
        row["minimum_unique_observations"] = 16
    fault_cases = [
        {
            **dict(row),
            "dataset_sample_required": False,
            "evidence_contract": (
                "execute the frozen Step-24 system and preserve the "
                "pre-contact zero-control rejection"
            ),
        }
        for row in source_conditions
        if row["role"] == "fail_closed_test"
    ]
    split_counts = {
        name: sum(row["split"] == name for row in demonstrations)
        for name in ("train", "validation", "test")
    }
    if len(demonstrations) != 20 or split_counts != {
        "train": 12,
        "validation": 4,
        "test": 4,
    }:
        raise RuntimeError(
            f"Adopted demonstration split differs: {split_counts}"
        )
    return {
        "schema": MATRIX_SCHEMA,
        "date_frozen_before_collection": DATE,
        "status": "adopted_before_step_25_2_execution",
        "supersedes_for_collection_only": (
            "step_25_1_condition_matrix_v1 uniform per-condition sample count"
        ),
        "source_protocol_sha256": sha256(SOURCE_MATRIX),
        "amendment_reason": (
            "The reported hand-eye fault is correctly rejected by the old-pack "
            "pre-contact gate before the empty-bay observation pose, so it "
            "cannot truthfully provide empty-bay learning samples. System fault "
            "executions are therefore separated from demonstration conditions."
        ),
        "unchanged_contracts": {
            "expert_sha256": EXPERT_SHA256,
            "minimum_unique_observations_total": 320,
            "minimum_unique_observations_per_condition": 16,
            "split_counts": split_counts,
            "condition_level_split": True,
            "test_set_sealed_before_collection": True,
            "truth_isolation": True,
            "learned_output_controls_robot": False,
            "safety_thresholds_changed": False,
        },
        "collection_contract": {
            "demonstration_condition_count": 20,
            "frames_per_frozen_expert_run": 18,
            "planned_unique_observations_total": 360,
            "reason_for_18_frames": (
                "Use every unique packet from the frozen expert's existing "
                "18-frame route window; do not alter motion or delay control "
                "to manufacture the former aspirational count of 20."
            ),
        },
        "demonstration_conditions": demonstrations,
        "system_fault_cases": fault_cases,
    }


def vector_arguments(row: dict[str, Any]) -> list[str]:
    values = row["cli_perturbations"]
    arguments: list[str] = []
    mappings = (
        ("bay_body_translation_error_mm", "--bay-body-translation-error-mm"),
        ("physical_mount_translation_error_mm", "--wrist-mount-translation-error-mm"),
        ("physical_mount_rpy_error_deg", "--wrist-mount-rpy-error-deg"),
        ("reported_hand_eye_translation_error_mm", "--hand-eye-translation-error-mm"),
        ("reported_hand_eye_rpy_error_deg", "--hand-eye-rpy-error-deg"),
    )
    for key, flag in mappings:
        vector = [float(value) for value in values[key]]
        if any(value != 0.0 for value in vector):
            arguments.extend([flag, *(f"{value:.6g}" for value in vector)])
    delay_ms = float(values["wrist_observation_delay_ms"])
    if delay_ms != 0.0:
        arguments.extend(["--wrist-observation-delay-ms", f"{delay_ms:.6g}"])
    return arguments


def command_for(
    row: dict[str, Any],
    output_dir: Path,
    max_steps: int,
) -> list[str]:
    runtime_path = output_dir / "step_25_2_runtime.json"
    old_inference_dir = output_dir.parent / f"{output_dir.name}_old_inference"
    return [
        str(ISAAC_PYTHON),
        str(EXPERT),
        "--headless",
        "--max-steps",
        str(max_steps),
        "--step-delay",
        "0.0",
        "--camera-audit-dir",
        str(output_dir),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir",
        str(OLD_REFERENCE_DIR),
        "--wrist-old-multiview-output",
        str(old_inference_dir),
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output",
        str(runtime_path),
        "--enable-wrist-empty-bay-visual-preentry-correction",
        "--robustness-sample-seed",
        str(row["seed"]),
        *vector_arguments(row),
    ]


def parse_result(log_text: str) -> dict[str, Any]:
    lines = re.findall(r"RESULT:\s+([^\r\n]+)", log_text)
    return {
        "result": lines[-1] if lines else "MISSING",
        "unsafe_text_detected": bool(
            re.search(
                r"(unsafe|geometrically crossed|penetrat(?:e|ion))",
                log_text,
                re.IGNORECASE,
            )
        ),
    }


def run_case(
    row: dict[str, Any],
    *,
    raw_root: Path,
    max_steps: int,
    timeout_s: int,
) -> dict[str, Any]:
    kind = (
        "demonstrations"
        if row["role"] == "accepted_demonstration"
        else "system_faults"
    )
    output_dir = raw_root / kind / row["condition_id"] / "run_001"
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True)
    command = command_for(row, output_dir, max_steps)
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        log_text = completed.stdout
        return_code: int | None = completed.returncode
        timed_out = False
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        log_text = (
            output.decode(errors="replace")
            if isinstance(output, bytes)
            else output
        )
        log_text += f"\nSTEP_25_2_TIMEOUT after {timeout_s} seconds\n"
        return_code = None
        timed_out = True
    (output_dir / "run.log").write_text(log_text, encoding="utf-8")
    runtime_path = output_dir / "step_25_2_runtime.json"
    parsed = parse_result(log_text)
    return {
        "condition_id": row["condition_id"],
        "role": row["role"],
        "split": row["split"],
        "seed": row["seed"],
        "run_id": f"{row['condition_id']}_run_001",
        "output_directory": output_dir.relative_to(ROOT).as_posix(),
        "command": command,
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 3),
        "runtime_present": runtime_path.is_file(),
        **parsed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-output", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_RUN_MANIFEST)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = adopted_protocol()
    write_json(args.protocol_output, protocol)
    if args.prepare_only:
        print(
            "STEP_25_2_COLLECTION_PROTOCOL: PASS "
            "(20 demonstrations, split 12/4/4, 2 system faults, "
            "minimum/planned 320/360 observations)"
        )
        return 0
    rows = [
        *protocol["demonstration_conditions"],
        *protocol["system_fault_cases"],
    ]
    if args.only:
        selected = set(args.only)
        unknown = selected - {row["condition_id"] for row in rows}
        if unknown:
            raise RuntimeError(f"Unknown condition IDs: {sorted(unknown)}")
        rows = [row for row in rows if row["condition_id"] in selected]
    manifest: dict[str, Any] = {
        "schema": "step_25_2_collection_run_manifest_v1",
        "date": DATE,
        "protocol_sha256": sha256(args.protocol_output),
        "expert_sha256": sha256(EXPERT),
        "selected_condition_ids": [row["condition_id"] for row in rows],
        "runs": [],
        "complete": False,
        "learned_output_controls_robot": False,
        "video_created": False,
    }
    write_json(args.manifest, manifest)
    for index, row in enumerate(rows, start=1):
        print(
            f"[{index}/{len(rows)}] {row['condition_id']} "
            f"role={row['role']} seed={row['seed']}",
            flush=True,
        )
        result = run_case(
            row,
            raw_root=args.raw_root,
            max_steps=args.max_steps,
            timeout_s=args.timeout_s,
        )
        manifest["runs"].append(result)
        write_json(args.manifest, manifest)
        print(
            f"  result={result['result']} elapsed={result['elapsed_s']:.1f}s "
            f"runtime={result['runtime_present']} "
            f"unsafe_text={result['unsafe_text_detected']}",
            flush=True,
        )
    manifest["complete"] = len(manifest["runs"]) == len(rows)
    write_json(args.manifest, manifest)
    review = [
        run
        for run in manifest["runs"]
        if (
            run["timed_out"]
            or run["return_code"] not in (0, 1)
            or run["result"] == "MISSING"
            or run["unsafe_text_detected"]
        )
    ]
    print(
        "STEP_25_2_COLLECTION: "
        + (
            f"PASS ({len(rows)} safe executions)"
            if not review
            else f"REVIEW ({len(review)} executions)"
        )
    )
    return 0 if not review else 1


if __name__ == "__main__":
    raise SystemExit(main())
