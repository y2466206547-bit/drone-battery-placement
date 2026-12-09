#!/usr/bin/env python3
"""Freeze Step-30.7 v4 after the v3 GPU-environment startup failure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_7_development_protocol_v4.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v4 protocol")
    v3_path = ROOT / "results/step_30_7_development_protocol_v3.json"
    v3 = json.loads(v3_path.read_text(encoding="utf-8"))
    failure_path = ROOT / "results/step_30_7_v3_environment_failure.json"
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    if failure["physics_run_count"] != 0 or failure["policy_runtime_count"] != 0:
        raise RuntimeError("v4 recovery boundary invalid")
    runner = ROOT / "tools/run_step_30_7_development_matrix_v4.py"
    payload = dict(v3)
    payload.update({
        "schema": "step_30_7_development_protocol_v4",
        "status": "frozen_after_v3_environment_failure_before_v4_execution",
        "v3_protocol_path": v3_path.relative_to(ROOT).as_posix(),
        "v3_protocol_sha256": sha(v3_path),
        "v3_environment_failure_path": failure_path.relative_to(ROOT).as_posix(),
        "v3_environment_failure_sha256": sha(failure_path),
        "v3_physics_run_count": 0,
        "v3_policy_runtime_count": 0,
        "bounded_change": "execution_environment_gpu_access_only",
        "execution_environment": "Isaac-compatible Vulkan/CUDA GPU access required",
        "runner": {"path": runner.relative_to(ROOT).as_posix(), "sha256": sha(runner)},
        "next_stop": "complete_v4_matrix_then_review_before_any_control_change_or_step_30_8"
    })
    payload["cases"] = [
        {**row, "case_id": row["case_id"].replace("step30_7_v3_", "step30_7_v4_")}
        for row in v3["cases"]
    ]
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_7_DEVELOPMENT_PROTOCOL_V4: FROZEN (GPU environment only; same controller and 12 runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
