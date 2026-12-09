#!/usr/bin/env python3
"""Run the reproducible Step 24.3 one-factor robustness matrix."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
MAIN_PROGRAM = PROJECT_ROOT / "pick_place_ik.py"
RESULTS_ROOT = PROJECT_ROOT / "results"
OLD_REFERENCE_DIR = (
    RESULTS_ROOT / "step_23_7_wrist_old_multiview_probe_nominal"
)
DEFAULT_MANIFEST = RESULTS_ROOT / "step_24_3_matrix_run_manifest.json"


@dataclass(frozen=True)
class MatrixCase:
    name: str
    factor: str
    seed: int
    arguments: tuple[str, ...]
    expected_behavior: str = "safe_full_swap_or_failure_closed"


def random_bay_case(seed: int) -> MatrixCase:
    """Sample one fixed-radius Y/Z translation from a recorded seed."""

    generator = random.Random(seed)
    angle = generator.uniform(-math.pi, math.pi)
    radius_mm = 0.6325
    dy = round(radius_mm * math.cos(angle), 4)
    dz = round(radius_mm * math.sin(angle), 4)
    return MatrixCase(
        name=f"bay_random_seed_{seed}",
        factor="bay_body_translation",
        seed=seed,
        arguments=(
            "--bay-body-translation-error-mm",
            "0.0",
            f"{dy:.4f}",
            f"{dz:.4f}",
        ),
    )


def matrix_cases() -> dict[str, tuple[MatrixCase, ...]]:
    bay_cases = (
        MatrixCase(
            "zero_seed_240300",
            "zero",
            240300,
            (),
            "safe_full_swap",
        ),
        MatrixCase(
            "bay_ypos0p6_zneg0p2",
            "bay_body_translation",
            240301,
            (
                "--bay-body-translation-error-mm",
                "0.0",
                "0.6",
                "-0.2",
            ),
            "safe_full_swap",
        ),
        MatrixCase(
            "bay_yneg0p6_zpos0p2",
            "bay_body_translation",
            240302,
            (
                "--bay-body-translation-error-mm",
                "0.0",
                "-0.6",
                "0.2",
            ),
        ),
        MatrixCase(
            "bay_ypos0p6_zpos0p2",
            "bay_body_translation",
            240303,
            (
                "--bay-body-translation-error-mm",
                "0.0",
                "0.6",
                "0.2",
            ),
        ),
        MatrixCase(
            "bay_yneg0p6_zneg0p2",
            "bay_body_translation",
            240304,
            (
                "--bay-body-translation-error-mm",
                "0.0",
                "-0.6",
                "-0.2",
            ),
        ),
        *(random_bay_case(seed) for seed in (240305, 240306, 240307)),
    )
    sensor_cases = (
        MatrixCase(
            "mount_translation_ypos0p3_zneg0p2",
            "physical_mount_translation",
            240311,
            (
                "--wrist-mount-translation-error-mm",
                "0.0",
                "0.3",
                "-0.2",
            ),
        ),
        MatrixCase(
            "mount_rpy_pos0p1_neg0p1_pos0p1",
            "physical_mount_rotation",
            240312,
            (
                "--wrist-mount-rpy-error-deg",
                "0.1",
                "-0.1",
                "0.1",
            ),
        ),
        MatrixCase(
            "hand_eye_translation_ypos0p3_zneg0p2",
            "reported_hand_eye_translation",
            240321,
            (
                "--hand-eye-translation-error-mm",
                "0.0",
                "0.3",
                "-0.2",
            ),
        ),
        MatrixCase(
            "hand_eye_rpy_pos0p1_neg0p1_pos0p1",
            "reported_hand_eye_rotation",
            240322,
            (
                "--hand-eye-rpy-error-deg",
                "0.1",
                "-0.1",
                "0.1",
            ),
        ),
    )
    return {
        "bay": bay_cases,
        "sensor": sensor_cases,
        "all": bay_cases + sensor_cases,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-set",
        choices=("bay", "sensor", "all"),
        default="bay",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Run only the named case; repeat for multiple cases",
    )
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--output-prefix",
        default="step_24_3",
        help="Result-directory prefix, for example step_24_3_corrected",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of an existing case directory",
    )
    return parser.parse_args()


def parse_result(log_text: str) -> dict[str, Any]:
    result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", log_text)
    metric_lines = re.findall(r"RESULT_METRICS\s+([^\r\n]+)", log_text)
    metrics: dict[str, float | str] = {}
    if metric_lines:
        for token in metric_lines[-1].split():
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            try:
                metrics[key] = float(value)
            except ValueError:
                metrics[key] = value
    return {
        "result": result_lines[-1] if result_lines else "MISSING",
        "metrics": metrics,
        "unsafe_text_detected": bool(
            re.search(
                r"(Unsafe|geometrically crossed)",
                log_text,
                re.IGNORECASE,
            )
        ),
    }


def case_directory(case: MatrixCase, output_prefix: str) -> Path:
    return RESULTS_ROOT / f"{output_prefix}_{case.name}"


def command_for(
    case: MatrixCase,
    max_steps: int,
    output_prefix: str,
) -> tuple[list[str], Path]:
    output_dir = case_directory(case, output_prefix)
    old_inference_dir = Path(f"{output_dir}_old_inference")
    command = [
        str(ISAAC_PYTHON),
        str(MAIN_PROGRAM),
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
        str(output_dir / "step_24_3_runtime.json"),
        "--enable-wrist-empty-bay-visual-preentry-correction",
        "--robustness-sample-seed",
        str(case.seed),
        *case.arguments,
    ]
    return command, output_dir


def run_case(
    case: MatrixCase,
    *,
    max_steps: int,
    timeout_s: int,
    overwrite: bool,
    output_prefix: str,
) -> dict[str, Any]:
    command, output_dir = command_for(case, max_steps, output_prefix)
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing case directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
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
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        log_text = (
            stdout.decode(errors="replace")
            if isinstance(stdout, bytes)
            else stdout
        )
        log_text += (
            f"\nMATRIX_RUNNER_TIMEOUT after {timeout_s} seconds\n"
        )
        return_code = None
        timed_out = True
    (output_dir / "run.log").write_text(
        log_text, encoding="utf-8", errors="replace"
    )
    parsed = parse_result(log_text)
    runtime_path = output_dir / "step_24_3_runtime.json"
    audit_path = output_dir / "step_21_eye_in_hand_rgbd_audit.json"
    return {
        **asdict(case),
        "arguments": list(case.arguments),
        "directory": str(output_dir.relative_to(PROJECT_ROOT)),
        "command": command,
        "return_code": return_code,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 3),
        "runtime_present": runtime_path.is_file(),
        "audit_present": audit_path.is_file(),
        **parsed,
    }


def write_manifest(
    path: Path,
    *,
    case_set: str,
    output_prefix: str,
    selected_cases: tuple[MatrixCase, ...],
    runs: list[dict[str, Any]],
) -> None:
    payload = {
        "stage": 7,
        "step": "24.3",
        "schema": "step_24_3_matrix_run_manifest_v1",
        "case_set": case_set,
        "output_prefix": output_prefix,
        "sampling_contract": {
            "generator": "Python random.Random(seed)",
            "random_bay_radius_mm": 0.6325,
            "seed_selects_explicit_perturbation_only": True,
            "controller_randomness_injected": False,
            "one_factor_at_a_time": True,
        },
        "selected_cases": [
            {
                **asdict(case),
                "arguments": list(case.arguments),
            }
            for case in selected_cases
        ],
        "runs": runs,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if not ISAAC_PYTHON.is_file():
        print(f"Isaac launcher not found: {ISAAC_PYTHON}", file=sys.stderr)
        return 2
    if not OLD_REFERENCE_DIR.is_dir():
        print(
            f"Old-battery nominal reference missing: {OLD_REFERENCE_DIR}",
            file=sys.stderr,
        )
        return 2
    cases = matrix_cases()[args.case_set]
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {case.name for case in cases}
        if unknown:
            print(
                f"Unknown cases for {args.case_set}: {sorted(unknown)}",
                file=sys.stderr,
            )
            return 2
        cases = tuple(case for case in cases if case.name in wanted)
    runs: list[dict[str, Any]] = []
    write_manifest(
        args.manifest,
        case_set=args.case_set,
        output_prefix=args.output_prefix,
        selected_cases=cases,
        runs=runs,
    )
    for index, case in enumerate(cases, start=1):
        print(
            f"[{index}/{len(cases)}] {case.name} "
            f"seed={case.seed} factor={case.factor}",
            flush=True,
        )
        try:
            result = run_case(
                case,
                max_steps=args.max_steps,
                timeout_s=args.timeout_s,
                overwrite=args.overwrite,
                output_prefix=args.output_prefix,
            )
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        runs.append(result)
        write_manifest(
            args.manifest,
            case_set=args.case_set,
            output_prefix=args.output_prefix,
            selected_cases=cases,
            runs=runs,
        )
        print(
            f"  result={result['result']} "
            f"elapsed={result['elapsed_s']:.1f}s "
            f"unsafe_text={result['unsafe_text_detected']}",
            flush=True,
        )
    unsafe = [
        run
        for run in runs
        if (
            run["unsafe_text_detected"]
            or run["timed_out"]
            or run["return_code"] not in (0, 1)
            or run["result"] == "MISSING"
            or not run["runtime_present"]
            or not run["audit_present"]
        )
    ]
    print(f"Manifest: {args.manifest.resolve()}")
    print(
        "Matrix execution: "
        + ("SAFE" if not unsafe else f"REVIEW ({len(unsafe)} cases)")
    )
    return 1 if unsafe else 0


if __name__ == "__main__":
    raise SystemExit(main())
