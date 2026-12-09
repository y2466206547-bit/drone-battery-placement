#!/usr/bin/env python3
"""Run the two frozen Step-19.16 v3 full-Isaac cases once."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import run_step_19_16_development_v2 as core


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_19_16_protocol_v3.json"
RAW = ROOT / "results/development_archive/step_19_16_v3_visible_friction"
OUT = ROOT / "results/step_19_16_development_v3.json"


def main() -> int:
    if RAW.exists() or OUT.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v3 development evidence")
    protocol = json.loads(P.read_text(encoding="utf-8"))
    if protocol["status"] != "frozen_unexecuted":
        raise RuntimeError("Step-19.16 v3 protocol not frozen")
    RAW.mkdir(parents=True)
    rows = []
    for index, case in enumerate(protocol["cases"], start=1):
        case_dir = RAW / case["case_id"]
        case_dir.mkdir()
        cmd = core.command(case, case_dir)
        print(f"STEP19_16_V3_CASE_START {index}/2 {case['case_id']}", flush=True)
        log_path = case_dir / "console.log"
        lines: list[str] = []
        with log_path.open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                lines.append(line)
            return_code = process.wait()
        rows.append(core.parse_case(case, case_dir, cmd, return_code, "".join(lines)))
        print(f"STEP19_16_V3_CASE_END {case['case_id']} accepted={rows[-1]['accepted']}", flush=True)
    accepted = len(rows) == 2 and all(row["accepted"] for row in rows)
    payload = {
        "schema": "step_19_16_development_v3",
        "date": "2026-08-25",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": core.sha(P),
        "complete": len(rows) == 2,
        "accepted": accepted,
        "classification": "physical_gripper_baseline_correction_not_machine_learning",
        "measurement_axis": "each_visible_collision_pad_local_y_face_normal",
        "contact_gap_gate_mm": 0.20,
        "gate_relaxed_from_v2": False,
        "fixed_transport_joint_created_count": 0 if all(row["gates"]["friction_only_transport"] for row in rows) else None,
        "video_created": False,
        "gui_human_review": "not_opened_pending_machine_acceptance",
        "runs": rows,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_DEVELOPMENT_V3: {'PASS' if accepted else 'NEGATIVE'} ({sum(row['accepted'] for row in rows)}/2)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())

