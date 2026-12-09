#!/usr/bin/env python3
"""Freeze Step-30.7 v2 after the bounded v1 import-path failure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_7_development_protocol_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v2 protocol")
    v1_path = ROOT / "results/step_30_7_development_protocol_v1.json"
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    failure_path = ROOT / "results/step_30_7_v1_startup_failure.json"
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    if failure["physics_run_count"] != 0:
        raise RuntimeError("v2 import remediation is valid only before any v1 physics run")
    launcher = ROOT / "steps/step_30_7_visual_force_compliance_integration_v2.py"
    runner = ROOT / "tools/run_step_30_7_development_matrix_v2.py"
    payload = dict(v1)
    payload.update({
        "schema": "step_30_7_development_protocol_v2",
        "status": "frozen_after_v1_startup_failure_before_v2_execution",
        "v1_protocol_path": v1_path.relative_to(ROOT).as_posix(),
        "v1_protocol_sha256": sha256(v1_path),
        "v1_startup_failure_path": failure_path.relative_to(ROOT).as_posix(),
        "v1_startup_failure_sha256": sha256(failure_path),
        "v1_physics_run_count": 0,
        "bounded_change": "project_root_sys_path_bootstrap_only",
        "controller": {"path": launcher.relative_to(ROOT).as_posix(), "sha256": sha256(launcher)},
        "runner": {"path": runner.relative_to(ROOT).as_posix(), "sha256": sha256(runner)},
        "next_stop": "complete_v2_matrix_then_review_before_any_control_change_or_step_30_8",
    })
    payload["cases"] = [
        {**row, "case_id": row["case_id"].replace("step30_7_v1_", "step30_7_v2_")}
        for row in v1["cases"]
    ]
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_7_DEVELOPMENT_PROTOCOL_V2: FROZEN (import bootstrap only; same 12 runs)")
    return 0


if __name__ == "__main__": raise SystemExit(main())
