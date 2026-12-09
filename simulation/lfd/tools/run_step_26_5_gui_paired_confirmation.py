#!/usr/bin/env python3
"""Run Step-26.5 normal-speed GUI development or paired confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.experiments.step_26_5_gui_consistency_protocol import CONFIRMATORY_CONDITIONS
from steps.experiments.step_26_5c_geometry_model_freeze import MODEL_SHA256

RESULTS = ROOT / "results"
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "pick_place_ik.py"
ADAPTER = ROOT / "tools/step_26_3_runtime_limited_control.py"
MODEL = RESULTS / "step_26_5_geometry_behavior_cloning_model.json"
PROTOCOL = RESULTS / "step_26_5_geometry_feature_protocol.json"
OLD_REFERENCE_DIR = RESULTS / "step_23_7_wrist_old_multiview_probe_nominal"
DEVELOPMENT_CONDITION = {
    "condition_id": "gui_development_replay_y_pos_0p50_z_pos_0p12",
    "seed": 260101,
    "bay_body_translation_error_mm": [0.0, 0.50, 0.12],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("development", "confirmation"), required=True)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=360)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def paths_for(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.mode == "development":
        raw = RESULTS / "step_26_5_gui_integration_development_raw"
        manifest = RESULTS / "step_26_5_gui_integration_development_manifest.json"
    else:
        raw = RESULTS / "step_26_5_gui_confirmatory_raw"
        manifest = RESULTS / "step_26_5_gui_confirmatory_run_manifest.json"
    return args.raw_root or raw, args.manifest or manifest


def command_for(condition: dict[str, Any], arm: str, output: Path, max_steps: int) -> list[str]:
    command = [
        str(ISAAC_PYTHON),
        str(CONTROLLER),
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
    values: dict[str, float | int | str] = {}
    if not lines:
        return values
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


def run_one(condition: dict[str, Any], arm: str, output: Path, max_steps: int, timeout_s: int) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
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
        log += f"\nSTEP_26_5_GUI_TIMEOUT after {timeout_s} seconds\n"
        return_code = None
        timed_out = True
    (output / "run.log").write_text(log, encoding="utf-8")
    result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", log)
    runtime_path = output / "step_26_runtime.json"
    arbitration = None
    if runtime_path.is_file():
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        arbitration = runtime.get("visual_preentry_application", {}).get(
            "step_26_limited_learned_control"
        )
    unsafe = bool(
        re.search(
            r"(Unsafe .*contact|geometrically crossed|penetrat(?:e|ion)|platform clearance requirement)",
            log,
            re.IGNORECASE,
        )
    )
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
        "runtime_present": runtime_path.is_file(),
        "result": result_lines[-1] if result_lines else "MISSING",
        "unsafe_text_detected": unsafe,
        "metrics": parse_metrics(log),
        "arbitration": arbitration,
    }


def main() -> int:
    args = parse_args()
    raw_root, manifest_path = paths_for(args)
    if sha256(MODEL) != MODEL_SHA256:
        raise AssertionError("Step-26.5 model hash differs from runtime freeze")
    if args.mode == "development":
        matrix = [(DEVELOPMENT_CONDITION, "limited_learned")]
    else:
        matrix = [
            (condition, arm)
            for condition in CONFIRMATORY_CONDITIONS
            for arm in ("frozen_analytical", "limited_learned")
        ]
    if args.prepare_only:
        commands = [command_for(condition, arm, Path("/tmp/step_26_5_prepare"), args.max_steps) for condition, arm in matrix]
        expected = 1 if args.mode == "development" else 8
        if len(commands) != expected:
            raise AssertionError("run matrix")
        print(f"STEP_26_5_GUI_PREPARE: PASS ({args.mode}, {expected} runs)")
        return 0
    if raw_root.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite Step-26.5 GUI evidence")
    manifest: dict[str, Any] = {
        "schema": f"step_26_5_gui_{args.mode}_run_manifest_v1",
        "date": "2026-08-01",
        "mode": args.mode,
        "protocol_sha256": sha256(PROTOCOL),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "controller_sha256": sha256(CONTROLLER),
        "runtime_adapter_sha256": sha256(ADAPTER),
        "model_sha256": sha256(MODEL),
        "planned_run_count": len(matrix),
        "normal_speed_step_delay_s": 0.0,
        "headless": False,
        "runs": [],
        "complete": False,
        "video_created": False,
    }
    write_json(manifest_path, manifest)
    for index, (condition, arm) in enumerate(matrix, start=1):
        print(f"[{index}/{len(matrix)}] GUI {condition['condition_id']} arm={arm}", flush=True)
        output = raw_root / condition["condition_id"] / arm / "run_001"
        result = run_one(condition, arm, output, args.max_steps, args.timeout_s)
        manifest["runs"].append(result)
        write_json(manifest_path, manifest)
        arbitration = result.get("arbitration") or {}
        print(
            f"  result={result['result']} elapsed={result['elapsed_s']:.1f}s "
            f"unsafe={result['unsafe_text_detected']} "
            f"authorized={arbitration.get('learned_authority_granted')}",
            flush=True,
        )
    manifest["complete"] = len(manifest["runs"]) == len(matrix)
    write_json(manifest_path, manifest)
    bad = [
        row for row in manifest["runs"]
        if row["timed_out"] or row["return_code"] != 0 or row["result"] != "SUCCESS"
        or row["unsafe_text_detected"] or not row["runtime_present"]
        or (
            row["arm"] == "limited_learned"
            and not (row.get("arbitration") or {}).get("learned_authority_granted", False)
        )
    ]
    print(
        "STEP_26_5_GUI_RUN: "
        + (f"PASS ({len(matrix)}/{len(matrix)} safe complete runs)" if not bad else f"REVIEW ({len(bad)} runs)")
    )
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
