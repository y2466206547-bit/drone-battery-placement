#!/usr/bin/env python3
"""Run the frozen Step19.17-v10-R2 fresh paired probe."""

from pathlib import Path
import json
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import run_step_19_17_v10_adaptive_grip_probe as base  # noqa: E402


base.PROTOCOL = ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_protocol.json"
base.AUDIT = ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_protocol_audit.json"
base.MARKER = ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_execution_marker.json"
base.RAW = ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_raw"
base.SUMMARY = ROOT / "results/step_19_17_v10r2_adaptive_grip_probe_matrix.json"


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> int:
    result = base.main()
    if not base.SUMMARY.is_file():
        return result
    payload = json.loads(base.SUMMARY.read_text())
    rows = payload.get("runs", [])
    controls = [row for row in rows if row["grip_arm"] == "current_50n"]
    timing_gates = {
        "no_early_235n_handoff_6_of_6": len(rows) == 6 and all(
            not row["diagnostic"].get("load_transfer_handoff", True) for row in rows
        ),
        "fixed_arm_remains_50n_3_of_3": len(controls) == 3 and all(
            row["diagnostic"].get("min_commanded_force_n") == 50.0
            for row in controls
        ),
        "fixed_arm_mean_pad_normal_below_80n_3_of_3": len(controls) == 3 and all(
            float(row["diagnostic"].get("mean_pad_normal_sum_n", 1e9)) < 80.0
            for row in controls
        ),
    }
    previous_eligible = bool(payload.get("candidate_probe_eligible"))
    payload["base_v10_effect_gates_eligible"] = previous_eligible
    payload["r2_timing_identity_gates"] = timing_gates
    payload["candidate_probe_eligible"] = bool(
        previous_eligible and all(timing_gates.values())
    )
    if payload.get("interpretable"):
        payload["status"] = (
            "candidate_probe_eligible"
            if payload["candidate_probe_eligible"]
            else "complete_negative"
        )
    write(base.SUMMARY, payload)
    print(
        "STEP_19_17_V10R2_TIMING_GATE: "
        f"{'PASS' if all(timing_gates.values()) else 'FAIL'}; "
        f"final_status={payload.get('status')}"
    )
    return 0 if payload.get("interpretable") else result


if __name__ == "__main__":
    raise SystemExit(main())
