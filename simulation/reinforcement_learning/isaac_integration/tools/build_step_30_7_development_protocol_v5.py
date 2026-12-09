#!/usr/bin/env python3
"""Freeze Step-30.7 v5 after the v4 nominal interface diagnosis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_7_development_protocol_v5.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v5 protocol")
    v4_path = ROOT / "results/step_30_7_development_protocol_v4.json"
    v4 = json.loads(v4_path.read_text(encoding="utf-8"))
    failure_path = ROOT / "results/step_30_7_v4_nominal_interface_failure.json"
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    calibration_path = ROOT / "results/step_30_7_grasp_transform_calibration_v1.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    if failure["physics_run_count"] != 2 or failure["attempted_case_count"] != 2:
        raise RuntimeError("v5 diagnosis boundary invalid")
    if calibration["step30_6_shared_sealed_accessed"] is not False:
        raise RuntimeError("v5 calibration independence invalid")
    controller = ROOT / "steps/step_30_7_visual_force_compliance_integration_v5.py"
    runner = ROOT / "tools/run_step_30_7_development_matrix_v5.py"
    payload = dict(v4)
    payload.update({
        "schema": "step_30_7_development_protocol_v5",
        "status": "frozen_after_v4_interface_diagnosis_before_v5_execution",
        "v4_protocol_path": v4_path.relative_to(ROOT).as_posix(),
        "v4_protocol_sha256": sha(v4_path),
        "v4_interface_failure_path": failure_path.relative_to(ROOT).as_posix(),
        "v4_interface_failure_sha256": sha(failure_path),
        "grasp_transform_calibration_path": calibration_path.relative_to(ROOT).as_posix(),
        "grasp_transform_calibration_sha256": sha(calibration_path),
        "step30_6_shared_sealed_accessed_for_tuning": False,
        "bounded_change": [
            "offline_grasp_transform_from_step30_2_three_trace_componentwise_median",
            "remove_duplicate_visual_reference_addition",
            "flush_policy_runtime_before_isaac_shutdown"
        ],
        "controller": {"path": controller.relative_to(ROOT).as_posix(), "sha256": sha(controller)},
        "runner": {"path": runner.relative_to(ROOT).as_posix(), "sha256": sha(runner)},
        "next_stop": "rerun_only_nominal_pair_then_review_before_remaining_v5_matrix"
    })
    payload["cases"] = [
        {**row, "case_id": row["case_id"].replace("step30_7_v4_", "step30_7_v5_")}
        for row in v4["cases"]
    ]
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_7_DEVELOPMENT_PROTOCOL_V5: FROZEN (three bounded interface fixes; same policy and safety)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
