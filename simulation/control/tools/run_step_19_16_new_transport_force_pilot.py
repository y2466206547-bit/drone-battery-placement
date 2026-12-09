#!/usr/bin/env python3
"""Run one heavy staged-new-transport-force pilot before freezing v5."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import run_step_19_16_development_v2 as core


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/development_archive/step_19_16_v5_new_transport_force_pilot/heavy"
OUT = ROOT / "results/step_19_16_v5_new_transport_force_pilot.json"
CASE = {
    "case_id": "heavy_lower_friction_new_transport_80n_pilot",
    "battery_mass_kg": 0.50,
    "friction_scale": 0.85,
    "old_battery_xy_mm": [0.0, 0.35],
    "new_battery_xy_mm": [0.0, -0.35],
}


def main() -> int:
    if RAW.parent.exists() or OUT.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v5 force pilot")
    RAW.mkdir(parents=True)
    cmd = core.command(CASE, RAW)
    log_path = RAW / "console.log"
    lines: list[str] = []
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            lines.append(line)
        return_code = process.wait()
    text = "".join(lines)
    row = core.parse_case(CASE, RAW, cmd, return_code, text)
    row["gates"]["old_staged_force_once"] = text.count("STEP19_16_STAGED_GRIP_FORCE:") == 1
    row["gates"]["new_transport_force_once"] = text.count("STEP19_16_NEW_TRANSPORT_FORCE:") == 1
    row["accepted"] = all(row["gates"].values())
    payload = {
        "schema": "step_19_16_v5_new_transport_force_pilot_v1",
        "date": "2026-08-25",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_sha256": core.sha(ROOT / "steps/step_19_16_visible_physical_friction_grasp.py"),
        "parent_sha256": core.sha(ROOT / "pick_place_ik.py"),
        "retained_v4_sha256": core.sha(ROOT / "results/step_19_16_development_v4.json"),
        "force_schedule_n": {
            "initial_contact_close": 40.0,
            "old_guide_extraction": 235.0,
            "old_free_transport": 80.0,
            "new_free_transport": 80.0,
        },
        "formal_performance_evidence": False,
        "video_created": False,
        "run": row,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_NEW_TRANSPORT_FORCE_PILOT: {'PASS' if row['accepted'] else 'NEGATIVE'}")
    return 0 if row["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

