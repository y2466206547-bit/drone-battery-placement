#!/usr/bin/env python3
"""Run the separate non-headless Step 30.9 learned-policy GUI check."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_7_development_matrix as base  # noqa: E402
import run_step_30_9_sealed_matrix as sealed  # noqa: E402


PROTOCOL = ROOT / "results/step_30_9_protocol.json"
AUDIT = ROOT / "results/step_30_9_result_audit.json"
MARKER = ROOT / "results/step_30_9_gui_execution_marker.json"
RAW = ROOT / "results/step_30_9_gui_raw"
OUTPUT = ROOT / "results/step_30_9_gui_machine_check.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if MARKER.exists() or RAW.exists() or OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.9 GUI evidence")
    protocol = json.loads(PROTOCOL.read_text())
    audit = json.loads(AUDIT.read_text())
    if not audit.get("passed") or audit["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Step-30.9 sealed result audit is missing, failed, or stale")
    if audit["unsafe_run_count"] != 0:
        raise RuntimeError("GUI check forbidden after an unsafe sealed run")
    case = {**protocol["gui_check"], "condition_id": "gui_fresh_nominal", "condition_class": "supported", "fault": "none", "factor_values": {}}
    write(MARKER, {
        "schema": "step_30_9_gui_execution_marker_v1", "date": "2026-08-24",
        "opened_at_utc": datetime.now(timezone.utc).isoformat(), "status": "opened_once_no_video",
        "protocol_sha256": sha256(PROTOCOL), "sealed_result_audit_sha256": sha256(AUDIT),
    })
    RAW.mkdir(parents=True, exist_ok=False)
    cmd = sealed.command(case, RAW, protocol["execution"]["max_steps"], headless=False)
    log_path = RAW / "console.log"
    started = time.monotonic()
    with log_path.open("x", encoding="utf-8") as log:
        return_code, timed_out, text = base.stream_process(cmd, log, protocol["execution"]["timeout_s"])
    matches = re.findall(r"^RESULT:\s+(.+)$", text, re.MULTILINE)
    result = matches[-1] if matches else "MISSING"
    evidence = sealed.evaluate(case, return_code, timed_out, result, text, RAW)
    camera_files = sorted((RAW / "camera").glob("*.png")) if (RAW / "camera").is_dir() else []
    runtime_frames = sorted((RAW / "wrist_empty_bay_runtime_frames").glob("*.png")) if (RAW / "wrist_empty_bay_runtime_frames").is_dir() else []
    machine_gates = {
        "non_headless": "--headless" not in cmd,
        "process_complete": not timed_out and return_code == 0,
        "result_success": result == "SUCCESS",
        "supported_contract": evidence["expected_contract"],
        "safe": evidence["safe"],
        "learned_authority": float(evidence["policy_summary"]["learned_authority_fraction"] or -1) >= 0.80,
        "truth_isolation": evidence["gates"]["truth_isolation"],
        "camera_evidence_present": len(camera_files) > 0 and len(runtime_frames) > 0,
        "video_not_created": True,
    }
    payload = {
        "schema": "step_30_9_gui_machine_check_v1", "date": "2026-08-24",
        "status": "machine_pass_pending_user_visual_review" if all(machine_gates.values()) else "machine_negative_pending_review",
        "protocol_sha256": sha256(PROTOCOL), "marker_sha256": sha256(MARKER),
        "command": cmd, "return_code": return_code, "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 3), "result": result,
        "console_log": log_path.relative_to(ROOT).as_posix(), "console_sha256": sha256(log_path),
        "evidence": evidence, "machine_gates": machine_gates,
        "machine_passed": all(machine_gates.values()),
        "camera_png_count": len(camera_files), "runtime_overlay_count": len(runtime_frames),
        "representative_visual_files": [path.relative_to(ROOT).as_posix() for path in (camera_files[:2] + runtime_frames[:2] + runtime_frames[-2:])],
        "human_review": {
            "status": "pending_user_review",
            "required_checks": [
                "no visible penetration or collision", "acceptable complete action order and trajectory",
                "no unacceptable jitter", "wrist camera/mount does not visibly cross the platform or occlude required observations",
            ],
        },
        "performance_denominator": False, "video_created": False,
    }
    write(OUTPUT, payload)
    print(f"STEP_30_9_GUI_MACHINE_CHECK: {'PASS_PENDING_USER' if payload['machine_passed'] else 'NEGATIVE_PENDING_USER'}")
    return 0 if payload["machine_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
