#!/usr/bin/env python3
"""Run the frozen four-condition analytical/limited-learned GPU pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_26_1_limited_closed_loop_protocol.json"
DEFAULT_RAW_ROOT = RESULTS / "step_26_4_paired_gpu_raw"
DEFAULT_MANIFEST = RESULTS / "step_26_4_paired_gpu_run_manifest.json"
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "pick_place_ik.py"
OLD_REFERENCE_DIR = RESULTS / "step_23_7_wrist_old_multiview_probe_nominal"
MODEL = RESULTS / "step_25_5_remediated_behavior_cloning_model.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def command_for(condition: dict[str, Any], arm: str, output: Path, max_steps: int) -> list[str]:
    command = [
        str(ISAAC_PYTHON),
        str(CONTROLLER),
        "--headless",
        "--max-steps",
        str(max_steps),
        "--step-delay",
        "0.0",
        "--camera-audit-dir",
        str(output),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir",
        str(OLD_REFERENCE_DIR),
        "--wrist-old-multiview-output",
        str(output.parent / f"{output.name}_old_inference"),
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output",
        str(output / "step_26_runtime.json"),
        "--enable-wrist-empty-bay-visual-preentry-correction",
        "--robustness-sample-seed",
        str(condition["seed"]),
        "--bay-body-translation-error-mm",
        *(f"{float(value):.6g}" for value in condition["bay_body_translation_error_mm"]),
    ]
    if arm == "limited_learned":
        command.extend(
            [
                "--enable-limited-learned-preentry-control",
                "--limited-learned-model-path",
                str(MODEL),
            ]
        )
    return command


def parse_metrics(text: str) -> dict[str, float | int | str]:
    lines = re.findall(r"^RESULT_METRICS\s+(.+)$", text, re.MULTILINE)
    if not lines:
        return {}
    values: dict[str, float | int | str] = {}
    for item in lines[-1].split():
        if "=" not in item:
            continue
        key, raw = item.split("=", 1)
        try:
            number = float(raw)
        except ValueError:
            values[key] = raw
        else:
            values[key] = int(number) if number.is_integer() else number
    return values


def run_one(
    condition: dict[str, Any],
    arm: str,
    raw_root: Path,
    max_steps: int,
    timeout_s: int,
) -> dict[str, Any]:
    output = raw_root / condition["condition_id"] / arm / "run_001"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    command = command_for(condition, arm, output, max_steps)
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
        log = completed.stdout
        return_code: int | None = completed.returncode
        timed_out = False
    except subprocess.TimeoutExpired as error:
        raw = error.stdout or ""
        log = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
        log += f"\nSTEP_26_4_TIMEOUT after {timeout_s} seconds\n"
        return_code = None
        timed_out = True
    (output / "run.log").write_text(log, encoding="utf-8")
    result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", log)
    unsafe = bool(
        re.search(
            r"(Unsafe .*contact|geometrically crossed|penetrat(?:e|ion)|platform clearance requirement)",
            log,
            re.IGNORECASE,
        )
    )
    runtime = output / "step_26_runtime.json"
    return {
        "condition_id": condition["condition_id"],
        "arm": arm,
        "seed": condition["seed"],
        "bay_body_translation_error_mm": condition["bay_body_translation_error_mm"],
        "output_directory": output.relative_to(ROOT).as_posix(),
        "command": command,
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 3),
        "runtime_present": runtime.is_file(),
        "result": result_lines[-1] if result_lines else "MISSING",
        "unsafe_text_detected": unsafe,
        "metrics": parse_metrics(log),
    }


def main() -> int:
    args = parse_args()
    protocol = load_json(PROTOCOL)
    conditions = protocol["paired_gpu_pilot"]["conditions"]
    if len(conditions) != 4:
        raise AssertionError("Step-26.1 must freeze four pilot conditions")
    if args.prepare_only:
        commands = [
            command_for(condition, arm, Path("/tmp/step_26_prepare"), args.max_steps)
            for condition in conditions
            for arm in ("frozen_analytical", "limited_learned")
        ]
        if len(commands) != 8 or sum("--enable-limited-learned-preentry-control" in row for row in commands) != 4:
            raise AssertionError("paired command construction")
        print("STEP_26_4_GPU_PILOT_PREPARE: PASS (4 conditions, 8 paired runs, 4 explicit learned opt-ins)")
        return 0
    if args.raw_root.exists() or args.manifest.exists():
        raise FileExistsError("Refusing to overwrite Step-26.4 paired GPU evidence")
    manifest: dict[str, Any] = {
        "schema": "step_26_4_paired_gpu_run_manifest_v1",
        "date": "2026-08-01",
        "protocol_sha256": sha256(PROTOCOL),
        "controller_sha256": sha256(CONTROLLER),
        "model_sha256": sha256(MODEL),
        "condition_count": 4,
        "planned_run_count": 8,
        "runs": [],
        "complete": False,
        "video_created": False,
    }
    write_json(args.manifest, manifest)
    index = 0
    for condition in conditions:
        for arm in ("frozen_analytical", "limited_learned"):
            index += 1
            print(f"[{index}/8] {condition['condition_id']} arm={arm}", flush=True)
            result = run_one(condition, arm, args.raw_root, args.max_steps, args.timeout_s)
            manifest["runs"].append(result)
            write_json(args.manifest, manifest)
            print(
                f"  result={result['result']} elapsed={result['elapsed_s']:.1f}s "
                f"runtime={result['runtime_present']} unsafe={result['unsafe_text_detected']}",
                flush=True,
            )
    manifest["complete"] = len(manifest["runs"]) == 8
    write_json(args.manifest, manifest)
    review = [
        row
        for row in manifest["runs"]
        if row["timed_out"]
        or row["return_code"] != 0
        or row["result"] != "SUCCESS"
        or row["unsafe_text_detected"]
        or not row["runtime_present"]
    ]
    print(
        "STEP_26_4_PAIRED_GPU_PILOT: "
        + ("PASS (8/8 complete safe runs)" if not review else f"REVIEW ({len(review)} runs)")
    )
    return 0 if not review else 1


if __name__ == "__main__":
    raise SystemExit(main())
