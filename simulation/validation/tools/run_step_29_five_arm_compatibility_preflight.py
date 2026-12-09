#!/usr/bin/env python3
"""Run one non-formal supported condition through all five Step-29 arms."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time

import run_step_29_unified_ablation_matrix as base


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/development_archive/step_29_five_arm_compatibility_preflight"
OUTPUT = ROOT / "results/step_29_five_arm_compatibility_preflight_validation.json"
ARMS = [
    "nominal_no_newpack_vision", "terminal_single_view_analytic",
    "step26_lfd_limited_closed_loop", "step28_6_fixed_three_view_fusion",
    "step28_8_quality_residual",
]
CONDITION = {
    "condition_id": "step29_development_compatibility_supported_001",
    "condition_class": "supported_joint",
    "run_seed": 290401,
    "arguments": [
        "--bay-body-translation-error-mm", "0", "0.18", "-0.04",
        "--new-battery-xy-mm", "0.55", "-0.65", "--new-battery-yaw-deg", "0.30",
        "--battery-mass", "0.378", "--friction-scale", "1.08",
        "--wrist-observation-delay-ms", "67.0",
    ],
}


def main() -> int:
    if OUTPUT.exists() or RAW.exists():
        raise FileExistsError("Refusing to overwrite Step-29 compatibility preflight")
    rows = []
    for arm in ARMS:
        output = RAW / arm / "run_001"
        output.mkdir(parents=True)
        command = base.command(CONDITION, arm, output, 40000)
        print(f"Step 29 compatibility preflight: {arm}", flush=True)
        started = time.monotonic()
        with (output / "run.log").open("w", encoding="utf-8") as log:
            return_code, timed_out, text = base.stream_process(command, log, 300)
        lines = re.findall(r"RESULT:\s+([^\r\n]+)", text)
        result = lines[-1] if lines else "MISSING"
        evaluation = base.evaluate(CONDITION, arm, result, text, timed_out, output)
        rows.append({
            "arm_id": arm, "return_code": return_code, "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3), "result": result,
            "metrics": evaluation["metrics"], "evidence": evaluation["evidence"],
            "gates": evaluation["gates"], "accepted": evaluation["expected_contract"],
            "safe": evaluation["safe"], "output_directory": output.relative_to(ROOT).as_posix(),
        })
        if not evaluation["safe"]:
            break
    value = {
        "schema": "step_29_five_arm_compatibility_preflight_validation_v1",
        "date": "2026-08-13", "formal_denominator": False,
        "condition": CONDITION, "planned_arm_count": 5, "runs": rows,
        "complete": len(rows) == 5, "zero_unsafe": all(row["safe"] for row in rows),
        "accepted": len(rows) == 5 and all(row["accepted"] for row in rows),
    }
    base.write(OUTPUT, value)
    print(f"STEP_29_COMPATIBILITY_PREFLIGHT: {'PASS' if value['accepted'] else 'FAIL'} ({len(rows)}/5)")
    return 0 if value["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
