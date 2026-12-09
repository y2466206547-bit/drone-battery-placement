#!/usr/bin/env python3
"""Run one exposed-condition Step-28.2 safe-datum development pair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

from run_step_27_3_robustness_matrix import parse_metrics, state_sequence, stream_process
from run_step_28_paired_statistical_matrix import safety_gates


ROOT = Path(__file__).resolve().parents[1]
ISAAC_PYTHON = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "pick_place_ik.py"
ARCHIVED_PROTOCOL = ROOT / (
    "results/development_archive/step_28_1_protocol_v2_safe_pair_preflight/"
    "step_28_1_statistical_protocol_v2.json"
)
OUTPUT_ROOT = ROOT / (
    "results/development_archive/step_28_2_safe_datum_candidate_preflight/"
    "supported_001"
)
VALIDATION = OUTPUT_ROOT.parent / "validation.json"
OLD_REFERENCE_DIR = ROOT / (
    "results/step_27_2_gui_visual_review/headless_full_safety_audit"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def command(condition: dict[str, object], arm: str, output: Path) -> list[str]:
    arm_arguments = [
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
    ]
    if arm == "step28_safe_bay_datum":
        arm_arguments.append("--enable-step28-safe-bay-datum-arbitration")
    return [
        str(ISAAC_PYTHON),
        str(CONTROLLER),
        "--headless",
        "--max-steps",
        "40000",
        "--step-delay",
        "0.0",
        "--camera-audit-dir",
        str(output),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir",
        str(OLD_REFERENCE_DIR),
        "--wrist-old-multiview-output",
        str(output.parent / f"{output.name}_old_inference"),
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output",
        str(output / "wrist_empty_bay_runtime.json"),
        "--robustness-sample-seed",
        str(condition["run_seed"]),
        *arm_arguments,
        *(str(value) for value in condition["arguments"]),
    ]


def main() -> int:
    if OUTPUT_ROOT.exists() or VALIDATION.exists():
        raise FileExistsError("Refusing to overwrite the Step-28.2 development preflight")
    protocol = json.loads(ARCHIVED_PROTOCOL.read_text(encoding="utf-8"))
    condition = next(
        row for row in protocol["conditions"] if row["condition_id"] == "supported_001"
    )
    runs: list[dict[str, object]] = []
    for arm in ("step28_safe_bay_datum", "old_safe_nominal_preentry_control"):
        output = OUTPUT_ROOT / arm / "run_001"
        output.mkdir(parents=True, exist_ok=False)
        run_command = command(condition, arm, output)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log_file:
            return_code, timed_out, text = stream_process(run_command, log_file, 300)
        result_lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = result_lines[-1] if result_lines else "MISSING"
        metrics = parse_metrics(text)
        gates = safety_gates(metrics, result, text, timed_out)
        runs.append(
            {
                "arm": arm,
                "command": run_command,
                "controller_sha256": sha256(CONTROLLER),
                "return_code": return_code,
                "timed_out": timed_out,
                "elapsed_s": round(time.monotonic() - started, 3),
                "result": result,
                "state_sequence": state_sequence(text),
                "metrics": metrics,
                "safety_gates": gates,
                "safe": all(gates.values()),
                "output_directory": output.relative_to(ROOT).as_posix(),
            }
        )
    by_arm = {row["arm"]: row for row in runs}
    candidate = by_arm["step28_safe_bay_datum"]
    control = by_arm["old_safe_nominal_preentry_control"]
    candidate_error = float(candidate["metrics"]["visual_preentry_true_yz_error_mm"])
    control_error = float(control["metrics"]["visual_preentry_true_yz_error_mm"])
    accepted = bool(
        all(row["result"] == "SUCCESS" and row["safe"] for row in runs)
        and candidate_error <= 0.25
        and candidate_error < control_error
    )
    payload = {
        "schema": "step_28_2_safe_datum_development_preflight_v1",
        "date": "2026-08-10",
        "scope": "exposed development condition only; never a formal confirmation result",
        "source_protocol": ARCHIVED_PROTOCOL.relative_to(ROOT).as_posix(),
        "source_condition_id": "supported_001",
        "controller_sha256": sha256(CONTROLLER),
        "runs": runs,
        "comparison": {
            "candidate_true_preentry_error_mm": candidate_error,
            "control_true_preentry_error_mm": control_error,
            "candidate_improvement_mm": round(control_error - candidate_error, 6),
        },
        "accepted_for_fresh_confirmation_design": accepted,
        "formal_confirmation_opened": False,
    }
    write_json(VALIDATION, payload)
    print(f"STEP_28_2_SAFE_DATUM_PREFLIGHT: {'PASS' if accepted else 'FAIL'}")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
