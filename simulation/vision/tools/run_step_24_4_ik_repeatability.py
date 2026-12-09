#!/usr/bin/env python3
"""Repeat frozen Step-24.3 cases with read-only Step-24.4 IK traces."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from run_step_24_3_robustness_matrix import (
    PROJECT_ROOT,
    RESULTS_ROOT,
    command_for,
    matrix_cases,
    parse_result,
)


DEFAULT_CASES = (
    "zero_seed_240300",
    "bay_yneg0p6_zpos0p2",
    "bay_ypos0p6_zpos0p2",
)
DEFAULT_MANIFEST = RESULTS_ROOT / "step_24_4_ik_repeatability_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--trace-stride", type=int, default=10)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--output-prefix",
        default="step_24_4_ik_repeatability",
    )
    return parser.parse_args()


def write_manifest(
    path: Path,
    *,
    args: argparse.Namespace,
    selected_names: tuple[str, ...],
    runs: list[dict[str, Any]],
) -> None:
    payload = {
        "stage": 7,
        "step": "24.4",
        "schema": "step_24_4_ik_repeatability_manifest_v1",
        "diagnostic_only": True,
        "controller_changed_from_step_24_3": False,
        "same_seed_repeated": True,
        "selected_cases": list(selected_names),
        "repeats": args.repeats,
        "trace_stride_steps": args.trace_stride,
        "runs": runs,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_once(
    *,
    case: Any,
    repeat_index: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    repeat_prefix = f"{args.output_prefix}_r{repeat_index:02d}"
    command, output_dir = command_for(case, args.max_steps, repeat_prefix)
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing diagnostic: {output_dir}"
        )
    output_dir.mkdir(parents=True)
    trace_path = output_dir / "step_24_4_ik_stability_trace.csv"
    command.extend(
        (
            "--trace-ik-stability",
            str(trace_path),
            "--ik-stability-trace-stride",
            str(args.trace_stride),
        )
    )
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=args.timeout_s,
            check=False,
        )
        log_text = completed.stdout
        return_code: int | None = completed.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        log_text = (
            stdout.decode(errors="replace")
            if isinstance(stdout, bytes)
            else stdout
        )
        log_text += (
            f"\nSTEP_24_4_RUNNER_TIMEOUT after {args.timeout_s} seconds\n"
        )
        return_code = None
        timed_out = True
    (output_dir / "run.log").write_text(
        log_text, encoding="utf-8", errors="replace"
    )
    runtime_path = output_dir / "step_24_3_runtime.json"
    audit_path = output_dir / "step_21_eye_in_hand_rgbd_audit.json"
    parsed = parse_result(log_text)
    return {
        **asdict(case),
        "arguments": list(case.arguments),
        "repeat_index": repeat_index,
        "directory": str(output_dir.relative_to(PROJECT_ROOT)),
        "command": command,
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 3),
        "trace_present": trace_path.is_file(),
        "runtime_present": runtime_path.is_file(),
        "audit_present": audit_path.is_file(),
        **parsed,
    }


def main() -> int:
    args = parse_args()
    if args.repeats < 1 or args.trace_stride < 1:
        print("repeats and trace-stride must be positive", file=sys.stderr)
        return 2
    available = {case.name: case for case in matrix_cases()["bay"]}
    selected_names = tuple(args.only or DEFAULT_CASES)
    unknown = set(selected_names) - set(available)
    if unknown:
        print(f"Unknown Step-24.3 bay cases: {sorted(unknown)}", file=sys.stderr)
        return 2
    runs: list[dict[str, Any]] = []
    write_manifest(
        args.manifest,
        args=args,
        selected_names=selected_names,
        runs=runs,
    )
    total = len(selected_names) * args.repeats
    run_number = 0
    for repeat_index in range(1, args.repeats + 1):
        for name in selected_names:
            run_number += 1
            case = available[name]
            print(
                f"[{run_number}/{total}] {name} repeat={repeat_index} "
                f"seed={case.seed}",
                flush=True,
            )
            try:
                result = run_once(
                    case=case,
                    repeat_index=repeat_index,
                    args=args,
                )
            except FileExistsError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            runs.append(result)
            write_manifest(
                args.manifest,
                args=args,
                selected_names=selected_names,
                runs=runs,
            )
            print(
                f"  result={result['result']} "
                f"elapsed={result['elapsed_s']:.1f}s "
                f"trace={result['trace_present']} "
                f"unsafe_text={result['unsafe_text_detected']}",
                flush=True,
            )
    review = [
        run
        for run in runs
        if (
            run["timed_out"]
            or run["return_code"] not in (0, 1)
            or run["result"] == "MISSING"
            or not run["trace_present"]
            or not run["runtime_present"]
            or not run["audit_present"]
            or run["unsafe_text_detected"]
        )
    ]
    print(f"Manifest: {args.manifest.resolve()}")
    print(
        "Repeatability execution: "
        + ("SAFE" if not review else f"REVIEW ({len(review)} runs)")
    )
    return 1 if review else 0


if __name__ == "__main__":
    raise SystemExit(main())
