#!/usr/bin/env python3
"""Run R3-R1 after proving GPU visibility, without rerunning invalid R3 rows."""

from __future__ import annotations

from datetime import datetime, timezone
import subprocess
import sys


from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import run_step_19_17_v10r3_force_authority_probe as base  # noqa: E402


base.PROTOCOL = ROOT / "results/step_19_17_v10r3r1_force_authority_protocol.json"
base.AUDIT = ROOT / "results/step_19_17_v10r3r1_force_authority_protocol_audit.json"
base.MARKER = ROOT / "results/step_19_17_v10r3r1_force_authority_execution_marker.json"
base.RAW = ROOT / "results/step_19_17_v10r3r1_force_authority_raw"
base.SUMMARY = ROOT / "results/step_19_17_v10r3r1_force_authority_matrix.json"
PREFLIGHT = ROOT / "results/step_19_17_v10r3r1_gpu_preflight.json"


def gpu_preflight() -> None:
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    visible = probe.returncode == 0 and "NVIDIA" in probe.stdout
    payload = {
        "schema": "step_19_17_v10r3r1_gpu_preflight_v1",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        "return_code": probe.returncode,
        "gpu_visible": visible,
        "output": probe.stdout.strip(),
        "purpose": "infrastructure_access_only_not_experiment_measurement",
    }
    if PREFLIGHT.exists():
        previous = base.load(PREFLIGHT)
        if previous.get("gpu_visible") is not True:
            raise RuntimeError("existing R3-R1 GPU preflight is not valid")
    else:
        base.write(PREFLIGHT, payload)
    if not visible:
        raise RuntimeError(f"R3-R1 GPU preflight failed: {probe.stdout.strip()}")
    print(f"STEP_19_17_V10R3R1_GPU_PREFLIGHT: PASS ({probe.stdout.strip()})")


def main() -> int:
    if "--prepare-only" not in sys.argv:
        gpu_preflight()
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
