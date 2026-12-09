#!/usr/bin/env python3
"""Run the unchanged Step 30.9 GUI case after bounded semantic safety correction."""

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

P = ROOT / "results/step_30_9_protocol.json"
S = ROOT / "results/step_30_9_semantic_correction.json"
M = ROOT / "results/step_30_9_gui_execution_marker.json"
RAW = ROOT / "results/step_30_9_gui_raw"
O = ROOT / "results/step_30_9_gui_machine_check.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if M.exists() or RAW.exists() or O.exists():
        raise FileExistsError("Refusing overwrite")
    protocol = json.loads(P.read_text()); semantic = json.loads(S.read_text())
    if not semantic["passed"] or semantic["corrected_aggregate"]["unsafe_run_count"] != 0:
        raise RuntimeError("Semantic safety correction missing or failed")
    case = {**protocol["gui_check"], "condition_id": "gui_fresh_nominal", "condition_class": "supported", "fault": "none", "factor_values": {}}
    write(M, {
        "schema": "step_30_9_gui_execution_marker_v1", "date": "2026-08-24",
        "opened_at_utc": datetime.now(timezone.utc).isoformat(), "status": "opened_once_no_video_after_bounded_semantic_correction",
        "protocol_sha256": sha(P), "semantic_correction_sha256": sha(S),
    })
    RAW.mkdir(parents=True, exist_ok=False)
    cmd = sealed.command(case, RAW, protocol["execution"]["max_steps"], headless=False)
    log_path = RAW / "console.log"; started = time.monotonic()
    with log_path.open("x", encoding="utf-8") as log:
        return_code, timed_out, text = base.stream_process(cmd, log, protocol["execution"]["timeout_s"])
    matches = re.findall(r"^RESULT:\s+(.+)$", text, re.MULTILINE); result = matches[-1] if matches else "MISSING"
    evidence = sealed.evaluate(case, return_code, timed_out, result, text, RAW)
    actual_unsafe = [line for line in text.splitlines() if re.search(r"Unsafe .*contact|geometrically crossed|intersects|penetrat(?:e|ion)", line, re.I) and "zero-penetration precenter" not in line.lower()]
    corrected_safe = not actual_unsafe and evidence["gates"]["six_forbidden_contacts_zero"]
    camera = sorted((RAW / "camera").glob("*.png")); frames = sorted((RAW / "wrist_empty_bay_runtime_frames").glob("*.png"))
    semantic_supported = result == "SUCCESS" and return_code == 0 and not timed_out and corrected_safe and evidence["gates"]["truth_isolation"] and evidence["gates"]["traditional_final_authority"] and evidence["gates"]["new_pack_seated"] and evidence["gates"]["new_clearance_positive"] and evidence["gates"]["axial_force_below_30n"] and evidence["gates"]["lateral_force_at_most_1n"]
    gates = {
        "non_headless": "--headless" not in cmd, "semantic_supported_contract": semantic_supported,
        "corrected_safe": corrected_safe,
        "learned_authority": float(evidence["policy_summary"]["learned_authority_fraction"] or -1) >= 0.80,
        "camera_evidence_present": bool(camera) and bool(frames), "video_not_created": True,
    }
    payload = {
        "schema": "step_30_9_gui_machine_check_v1", "date": "2026-08-24",
        "status": "machine_pass_pending_user_visual_review" if all(gates.values()) else "machine_negative_pending_review",
        "protocol_sha256": sha(P), "marker_sha256": sha(M), "semantic_correction_sha256": sha(S),
        "runner_variant": "bounded_semantic_v1_no_command_or_condition_change",
        "command": cmd, "return_code": return_code, "timed_out": timed_out, "elapsed_s": round(time.monotonic()-started,3), "result": result,
        "console_log": log_path.relative_to(ROOT).as_posix(), "console_sha256": sha(log_path),
        "evidence": evidence, "machine_gates": gates, "machine_passed": all(gates.values()),
        "camera_png_count": len(camera), "runtime_overlay_count": len(frames),
        "representative_visual_files": [x.relative_to(ROOT).as_posix() for x in (camera[:2]+frames[:2]+frames[-2:])],
        "human_review": {"status": "pending_user_review", "required_checks": ["no visible penetration or collision", "acceptable complete action order and trajectory", "no unacceptable jitter", "camera/mount does not cross platform or block required observation"]},
        "performance_denominator": False, "video_created": False,
    }
    write(O, payload)
    print(f"STEP_30_9_GUI_MACHINE_CHECK_SEMANTIC: {'PASS_PENDING_USER' if payload['machine_passed'] else 'NEGATIVE_PENDING_USER'}")
    return 0 if payload["machine_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
