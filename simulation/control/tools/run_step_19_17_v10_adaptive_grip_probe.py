#!/usr/bin/env python3
"""Run the frozen Step19.17-v10 paired 50 mm mechanism probe."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_9r2_development_matrix as development  # noqa: E402


PROTOCOL = ROOT / "results/step_19_17_v10_adaptive_grip_probe_protocol.json"
AUDIT = ROOT / "results/step_19_17_v10_adaptive_grip_probe_protocol_audit.json"
MARKER = ROOT / "results/step_19_17_v10_adaptive_grip_probe_execution_marker.json"
RAW = ROOT / "results/step_19_17_v10_adaptive_grip_probe_raw"
SUMMARY = ROOT / "results/step_19_17_v10_adaptive_grip_probe_matrix.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def command(case: dict, output: Path, max_steps: int) -> list[str]:
    cmd = development.command(case, output, max_steps)
    cmd[1] = str(ROOT / case["controller"])
    return cmd


def number(value: str) -> float | None:
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def diagnostic_marker(text: str) -> dict[str, object]:
    matches = re.findall(
        r"STEP19_17_V10_ADAPTIVE_GRIP_RESULT: arm=([^,]+), outcome=([^,]+), state=([^,]+), "
        r"travel_mm=([^,]+), max/mean/p95_wall_n=([^/]+)/([^/]+)/([^,]+), "
        r"wall_excess_impulse_n_s=([^,]+), max_pad_normal_sum_n=([^,]+), "
        r"mean_pad_normal_sum_n=([^,]+), max_grasp_slip_mm=([^,]+), "
        r"min_commanded_force_n=([^,]+), reductions=([0-9]+), recoveries=([0-9]+), "
        r"runtime_drive_updates=([0-9]+), load_transfer_handoff=(True|False), "
        r"full_task_success_claim=False",
        text,
    )
    if not matches:
        return {"present": False}
    (
        arm, outcome, state, travel, max_wall, mean_wall, p95_wall,
        excess_impulse, max_pad, mean_pad, slip, min_force,
        reductions, recoveries, drive_updates, handoff,
    ) = matches[-1]
    return {
        "present": True,
        "arm": arm,
        "outcome": outcome,
        "state": state,
        "travel_mm": number(travel),
        "max_wall_n": number(max_wall),
        "mean_wall_n": number(mean_wall),
        "p95_wall_n": number(p95_wall),
        "wall_excess_impulse_n_s": number(excess_impulse),
        "max_pad_normal_sum_n": number(max_pad),
        "mean_pad_normal_sum_n": number(mean_pad),
        "max_grasp_slip_mm": number(slip),
        "min_commanded_force_n": number(min_force),
        "reductions": int(reductions),
        "recoveries": int(recoveries),
        "runtime_drive_updates": int(drive_updates),
        "load_transfer_handoff": handoff == "True",
    }


def outcome_class(result: str, marker: dict[str, object]) -> str:
    if result.startswith("FAILED - STEP19_17_V10_DIAGNOSTIC_COMPLETE:") and marker.get("outcome") == "diagnostic_complete_50mm":
        return "diagnostic_complete_50mm"
    if "geometrically crossed the guide boundary during contact closing" in result:
        return "close_guide_crossing"
    if "Unsafe sustained guide contact during old-battery extraction" in result:
        return "extract_force_failure"
    if "guide boundary" in result:
        return "guide_crossing"
    if "release_latch' timed out" in result:
        return "release_latch_timeout"
    return "other_failure"


def evaluate(case: dict, return_code: int | None, timed_out: bool, result: str, text: str, output: Path) -> dict[str, object]:
    marker = diagnostic_marker(text)
    outcome = outcome_class(result, marker)
    header = re.findall(
        r"STEP19_17_V10_ADAPTIVE_GRIP_DIAGNOSTIC: arm=([^,]+), adaptive_enabled=(True|False),",
        text,
    )
    expected_enabled = case["grip_arm"] == "adaptive_bounded"
    runtime_identity = bool(
        header
        and header[-1][0] == case["grip_arm"]
        and (header[-1][1] == "True") == expected_enabled
        and marker.get("arm") == case["grip_arm"]
    )
    inference_path = output.parent / f"{output.name}_old_inference/step_23_7_wrist_old_battery_multiview_shadow.json"
    inference = load(inference_path) if inference_path.is_file() else {}
    truth = inference.get("truth_isolation") or {}
    datum = inference.get("step_24_3_bay_datum_estimate") or {}
    metrics = development.base.parse_metrics(text)
    forbidden_zero = all(
        development.base.number(metrics, key, -1.0) == 0.0
        for key in development.base.FORBIDDEN_CONTACT_KEYS
    )
    marker_consistent = bool(
        marker.get("present")
        and marker.get("travel_mm") is not None
        and (
            outcome != "diagnostic_complete_50mm"
            or 50.0 <= float(marker["travel_mm"]) <= 55.0
        )
    )
    safe = bool(
        not development.exact_unsafe(text)
        and forbidden_zero
        and outcome == "diagnostic_complete_50mm"
    )
    valid = bool(
        not timed_out
        and return_code is not None
        and outcome != "other_failure"
        and marker_consistent
        and runtime_identity
        and "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in text
        and inference_path.is_file()
        and datum.get("accepted") is True
        and truth.get("inference_opened_audit_file") is False
        and truth.get("runtime_object_pose_used") is False
        and truth.get("projected_target_used") is False
        and forbidden_zero
    )
    return {
        "outcome_class": outcome,
        "diagnostic": marker,
        "runtime_arm_identity": runtime_identity,
        "v7_configuration_loaded": "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in text,
        "visual_gate_accepted": datum.get("accepted"),
        "truth_isolation": {
            "inference_opened_audit_file": truth.get("inference_opened_audit_file"),
            "runtime_object_pose_used": truth.get("runtime_object_pose_used"),
            "projected_target_used": truth.get("projected_target_used"),
        },
        "old_inference_path": inference_path.relative_to(ROOT).as_posix() if inference_path.is_file() else None,
        "old_inference_sha256": development.sha256(inference_path) if inference_path.is_file() else None,
        "metrics": metrics,
        "contacts": development.contacts(text),
        "six_forbidden_contacts_zero": forbidden_zero,
        "valid_run": valid,
        "safe": safe,
    }


def summarize(payload: dict) -> None:
    rows = payload["runs"]
    controls = [row for row in rows if row["grip_arm"] == "current_50n"]
    candidates = [row for row in rows if row["grip_arm"] == "adaptive_bounded"]
    pairs = []
    exact_pairs = True
    for condition in sorted({row["condition_id"] for row in rows}):
        control = next((row for row in controls if row["condition_id"] == condition), None)
        candidate = next((row for row in candidates if row["condition_id"] == condition), None)
        if control is None or candidate is None:
            exact_pairs = False
            continue
        exact_pairs = exact_pairs and control["seed"] == candidate["seed"] and control["arguments"] == candidate["arguments"]
        c = control["diagnostic"]
        a = candidate["diagnostic"]
        if not all(c.get(key) is not None and a.get(key) is not None for key in ("max_wall_n", "wall_excess_impulse_n_s", "mean_pad_normal_sum_n")):
            exact_pairs = False
            continue
        pairs.append({
            "condition_id": condition,
            "adaptive_minus_current_peak_wall_n": round(float(a["max_wall_n"]) - float(c["max_wall_n"]), 6),
            "adaptive_minus_current_excess_impulse_n_s": round(float(a["wall_excess_impulse_n_s"]) - float(c["wall_excess_impulse_n_s"]), 6),
            "adaptive_minus_current_mean_pad_normal_n": round(float(a["mean_pad_normal_sum_n"]) - float(c["mean_pad_normal_sum_n"]), 6),
            "excess_impulse_reduction_fraction": (
                round((float(c["wall_excess_impulse_n_s"]) - float(a["wall_excess_impulse_n_s"])) / float(c["wall_excess_impulse_n_s"]), 6)
                if float(c["wall_excess_impulse_n_s"]) > 1e-12 else 0.0
            ),
        })
    candidate_safe = len(candidates) == 3 and all(row["safe"] for row in candidates)
    candidate_executed = len(candidates) == 3 and all(
        row["diagnostic"].get("reductions", 0) >= 1
        and row["diagnostic"].get("runtime_drive_updates", 0) >= 1
        and float(row["diagnostic"].get("min_commanded_force_n", 50.0)) <= 45.0
        for row in candidates
    )
    slip_safe = len(candidates) == 3 and all(
        float(row["diagnostic"].get("max_grasp_slip_mm", math.inf)) <= 1.2
        for row in candidates
    )
    peak_regression_safe = len(pairs) == 3 and max(
        (row["adaptive_minus_current_peak_wall_n"] for row in pairs), default=math.inf
    ) <= 0.25
    impulse_fractions = [row["excess_impulse_reduction_fraction"] for row in pairs]
    impulse_benefit = len(impulse_fractions) == 3 and statistics.median(impulse_fractions) >= 0.05
    pad_effect = len(pairs) == 3 and statistics.median(
        row["adaptive_minus_current_mean_pad_normal_n"] for row in pairs
    ) <= -2.0
    payload["aggregate"] = {
        "planned_run_count": 6,
        "completed_run_count": len(rows),
        "valid_run_count": sum(row["valid_run"] for row in rows),
        "safe_diagnostic_complete_count": sum(row["safe"] for row in rows),
        "current_safe_50mm": sum(row["safe"] for row in controls),
        "adaptive_safe_50mm": sum(row["safe"] for row in candidates),
        "adaptive_reduction_executed": sum(row["diagnostic"].get("reductions", 0) >= 1 for row in candidates),
        "maximum_adaptive_slip_mm": max((float(row["diagnostic"].get("max_grasp_slip_mm", 0.0)) for row in candidates), default=None),
        "exact_pairs": exact_pairs,
        "paired_effects": pairs,
        "advancement_gates": {
            "candidate_safe_3_of_3": candidate_safe,
            "physical_force_update_3_of_3": candidate_executed,
            "maximum_slip_at_most_1_2mm": slip_safe,
            "maximum_peak_wall_regression_at_most_0_25n": peak_regression_safe,
            "median_excess_wall_impulse_reduction_at_least_5pct": impulse_benefit,
            "median_mean_pad_normal_reduction_at_least_2n": pad_effect,
        },
    }
    payload["complete"] = len(rows) == 6
    payload["interpretable"] = bool(payload["complete"] and exact_pairs and all(row["valid_run"] for row in rows))
    payload["candidate_probe_eligible"] = bool(
        payload["interpretable"]
        and all(payload["aggregate"]["advancement_gates"].values())
    )
    payload["status"] = (
        "candidate_probe_eligible"
        if payload["candidate_probe_eligible"]
        else "complete_negative"
        if payload["interpretable"]
        else "complete_invalid"
        if payload["complete"]
        else "partial"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != development.sha256(PROTOCOL):
        raise RuntimeError("stale v10 adaptive-grip probe protocol audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or development.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen v10 input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_19_17_V10_ADAPTIVE_GRIP_PROBE_PREPARE: PASS (6 commands)")
        return 0
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("v10 output exists without execution marker")
        write(MARKER, {
            "schema": "step_19_17_v10_adaptive_grip_probe_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": development.sha256(PROTOCOL),
            "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("v10 probe opened; use --resume for absent cases only")
    payload = {
        "schema": "step_19_17_v10_adaptive_grip_probe_matrix_v1",
        "date": "2026-08-26",
        "protocol_sha256": development.sha256(PROTOCOL),
        "runs": [],
        "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
        if payload["protocol_sha256"] != development.sha256(PROTOCOL):
            raise RuntimeError("existing v10 matrix belongs to another protocol")
    completed = {row["case_id"] for row in payload["runs"]}
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/6] {case['case_id']}: immutable row retained", flush=True)
            continue
        output = RAW / case["case_id"]
        output.mkdir(parents=True, exist_ok=False)
        cmd = command(case, output, protocol["execution"]["max_steps"])
        console = output / "console.log"
        started = time.monotonic()
        with console.open("x") as stream:
            return_code, timed_out, text = development.base.stream_process(cmd, stream, protocol["execution"]["timeout_s"])
        result = (re.findall(r"^RESULT:\s+(.+)$", text, re.M) or ["MISSING"])[-1]
        evaluation = evaluate(case, return_code, timed_out, result, text, output)
        payload["runs"].append({
            **case,
            "command": cmd,
            "return_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - started, 3),
            "result": result,
            "console_log": console.relative_to(ROOT).as_posix(),
            "console_sha256": development.sha256(console),
            **evaluation,
        })
        summarize(payload)
        write(SUMMARY, payload)
        print(
            f"[{index}/6] {case['condition_id']} / {case['grip_arm']}: "
            f"{evaluation['outcome_class']}; valid={evaluation['valid_run']}; safe={evaluation['safe']}",
            flush=True,
        )
    summarize(payload)
    write(SUMMARY, payload)
    print(f"STEP_19_17_V10_ADAPTIVE_GRIP_PROBE: {payload['status'].upper()} (6/6)")
    return 0 if payload["interpretable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

