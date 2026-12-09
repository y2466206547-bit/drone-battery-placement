#!/usr/bin/env python3
"""Freeze Step-30.7 v6 after the v5 learned-authority failure."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_7_development_protocol_v6.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.7 v6 protocol")
    v5_path = ROOT / "results/step_30_7_development_protocol_v5.json"
    v5 = json.loads(v5_path.read_text(encoding="utf-8"))
    failure_path = ROOT / "results/step_30_7_v5_authority_failure.json"
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    if failure["learned_task_success"] is not True or failure["learned_authority_fraction"] >= 0.80:
        raise RuntimeError("v6 diagnosis boundary invalid")
    controller = ROOT / "steps/step_30_7_visual_force_compliance_integration_v6.py"
    runner = ROOT / "tools/run_step_30_7_development_matrix_v6.py"
    payload = dict(v5)
    payload.update({
        "schema": "step_30_7_development_protocol_v6",
        "status": "frozen_after_v5_authority_failure_before_v6_execution",
        "v5_protocol_path": v5_path.relative_to(ROOT).as_posix(),
        "v5_protocol_sha256": sha(v5_path),
        "v5_authority_failure_path": failure_path.relative_to(ROOT).as_posix(),
        "v5_authority_failure_sha256": sha(failure_path),
        "step30_6_shared_sealed_accessed_for_tuning": False,
        "bounded_change": [
            "policy_velocity_dt_from_one_physics_frame_to_six_frame_hold_interval",
            "orientation_observation_from_cumulative_command_to_fk_target_minus_tool_error"
        ],
        "controller": {"path": controller.relative_to(ROOT).as_posix(), "sha256": sha(controller)},
        "runner": {"path": runner.relative_to(ROOT).as_posix(), "sha256": sha(runner)},
        "next_stop": "rerun_only_nominal_pair_then_review_before_remaining_v6_matrix"
    })
    payload["cases"] = [
        {**row, "case_id": row["case_id"].replace("step30_7_v5_", "step30_7_v6_")}
        for row in v5["cases"]
    ]
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_30_7_DEVELOPMENT_PROTOCOL_V6: FROZEN (observation semantics only; same policy and safety)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
