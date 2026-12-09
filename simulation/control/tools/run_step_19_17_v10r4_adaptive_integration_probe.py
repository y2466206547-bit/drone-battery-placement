#!/usr/bin/env python3
"""Run the frozen three-condition Step19.17-v10-R4 closeout probe."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
import run_step_30_9r2_development_matrix as development  # noqa: E402
import run_step_19_17_v10r3r1_force_authority_probe as gpu  # noqa: E402


PROTOCOL = ROOT / "results/step_19_17_v10r4_adaptive_integration_protocol.json"
AUDIT = ROOT / "results/step_19_17_v10r4_adaptive_integration_protocol_audit.json"
PREFLIGHT = ROOT / "results/step_19_17_v10r4_gpu_preflight.json"
MARKER = ROOT / "results/step_19_17_v10r4_adaptive_integration_execution_marker.json"
RAW = ROOT / "results/step_19_17_v10r4_adaptive_integration_raw"
SUMMARY = ROOT / "results/step_19_17_v10r4_adaptive_integration_matrix.json"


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


def number(value: str | None) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def slash_numbers(value: str) -> list[float] | None:
    values = [number(item) for item in value.split("/")]
    return None if any(item is None for item in values) else [float(item) for item in values]


def fields(line: str) -> dict[str, str]:
    result = {}
    for item in line.split(", "):
        if "=" in item:
            key, value = item.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def result_marker(text: str) -> dict[str, object]:
    matches = re.findall(r"^STEP19_17_V10R4_ADAPTIVE_INTEGRATION_RESULT: (.+)$", text, re.M)
    if not matches:
        return {"present": False}
    row = fields(matches[-1])
    levels = slash_numbers(row.get("force_levels_n", ""))
    medians = slash_numbers(row.get("local_normal_medians_n", ""))
    counts = slash_numbers(row.get("sample_counts", ""))
    return {
        "present": True,
        "outcome": row.get("outcome"),
        "state": row.get("state"),
        "travel_mm": number(row.get("travel_mm")),
        "max_slip_mm": number(row.get("max_slip_mm")),
        "min_force_n": number(row.get("min_force_n")),
        "final_force_n": number(row.get("final_force_n")),
        "reductions": int(row.get("reductions", "-1")),
        "recoveries": int(row.get("recoveries", "-1")),
        "recovery_latched": row.get("recovery_latched") == "True",
        "first_recovery_slip_mm": number(row.get("first_recovery_slip_mm")),
        "first_recovery_rate_mm_per_step": number(row.get("first_recovery_rate_mm_per_step")),
        "post_recovery_non_50_steps": int(row.get("post_recovery_non_50_steps", "-1")),
        "post_parent_updates": int(row.get("post_parent_updates", "-1")),
        "drive_readback_exact": row.get("drive_readback_exact") == "True",
        "load_transfer_handoff": row.get("load_transfer_handoff") == "True",
        "local_axis_line_max_deg": number(row.get("local_axis_line_max_deg")),
        "force_levels_n": levels,
        "local_normal_medians_n": medians,
        "sample_counts": [int(value) for value in counts] if counts else None,
    }


def evaluate(
    case: dict, return_code: int | None, timed_out: bool, result: str,
    text: str, output: Path,
) -> dict[str, object]:
    marker = result_marker(text)
    inference_path = output.parent / f"{output.name}_old_inference/step_23_7_wrist_old_battery_multiview_shadow.json"
    inference = load(inference_path) if inference_path.is_file() else {}
    truth = inference.get("truth_isolation") or {}
    datum = inference.get("step_24_3_bay_datum_estimate") or {}
    metrics = development.base.parse_metrics(text)
    forbidden_zero = all(
        development.base.number(metrics, key, -1.0) == 0.0
        for key in development.base.FORBIDDEN_CONTACT_KEYS
    )
    complete_sentinel = result.startswith("FAILED - STEP19_17_V10R4_DIAGNOSTIC_COMPLETE:")
    response_pairs = []
    levels = marker.get("force_levels_n") or []
    medians = marker.get("local_normal_medians_n") or []
    counts = marker.get("sample_counts") or []
    response_contract = len(levels) == len(medians) == len(counts) and len(levels) > 0
    if response_contract:
        for level, median, count in zip(levels, medians, counts):
            ratio = median / level if level > 0.0 else math.inf
            response_pairs.append({
                "force_n": level,
                "local_normal_median_n": median,
                "sample_count": count,
                "ratio": ratio,
                "gate_applies": count >= 5,
                "within_0_85_to_1_05": count < 5 or 0.85 <= ratio <= 1.05,
            })
        response_contract = all(row["within_0_85_to_1_05"] for row in response_pairs)
    safe = bool(
        complete_sentinel
        and not development.exact_unsafe(text)
        and forbidden_zero
        and marker.get("max_slip_mm") is not None
        and float(marker["max_slip_mm"]) <= 1.2
        and marker.get("load_transfer_handoff") is False
    )
    valid = bool(
        not timed_out
        and return_code is not None
        and complete_sentinel
        and marker.get("outcome") == "diagnostic_complete_50mm"
        and marker.get("travel_mm") is not None
        and 50.0 <= float(marker["travel_mm"]) <= 55.0
        and marker.get("drive_readback_exact") is True
        and int(marker.get("post_parent_updates", 0)) > 0
        and int(marker.get("post_recovery_non_50_steps", -1)) == 0
        and marker.get("local_axis_line_max_deg") is not None
        and float(marker["local_axis_line_max_deg"]) <= 0.01
        and response_contract
        and "STEP19_17_V10R4_POST_PARENT_ADAPTIVE_INTEGRATION:" in text
        and "STEP19_17_V7_ENTRY_ANCHOR_SLOW_AXIAL:" in text
        and inference_path.is_file()
        and datum.get("accepted") is True
        and truth.get("inference_opened_audit_file") is False
        and truth.get("runtime_object_pose_used") is False
        and truth.get("projected_target_used") is False
        and forbidden_zero
    )
    return {
        "outcome_class": "diagnostic_complete_50mm" if complete_sentinel else "other_failure",
        "diagnostic": marker,
        "force_response_pairs": response_pairs,
        "force_response_contract": response_contract,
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
    gates = {
        "valid_safe_50mm_3_of_3": len(rows) == 3 and all(row["valid_run"] and row["safe"] for row in rows),
        "exact_post_parent_drive_3_of_3": len(rows) == 3 and all(row["diagnostic"].get("drive_readback_exact") is True for row in rows),
        "maximum_slip_at_most_1_2mm": len(rows) == 3 and all(float(row["diagnostic"].get("max_slip_mm", math.inf)) <= 1.2 for row in rows),
        "zero_post_recovery_non_50_steps": len(rows) == 3 and all(int(row["diagnostic"].get("post_recovery_non_50_steps", -1)) == 0 for row in rows),
        "local_force_response_coherent_3_of_3": len(rows) == 3 and all(row["force_response_contract"] for row in rows),
        "real_reduction_coverage": sum(int(row["diagnostic"].get("reductions", 0)) for row in rows) >= 1,
        "recovery_latch_coverage": sum(int(row["diagnostic"].get("recoveries", 0)) for row in rows) >= 1,
        "force_at_or_below_40n_coverage": any(float(row["diagnostic"].get("min_force_n", 50.0)) <= 40.0 for row in rows),
        "no_235n_handoff_3_of_3": len(rows) == 3 and all(row["diagnostic"].get("load_transfer_handoff") is False for row in rows),
    }
    payload["aggregate"] = {
        "planned_run_count": 3,
        "completed_run_count": len(rows),
        "valid_run_count": sum(row["valid_run"] for row in rows),
        "safe_50mm_count": sum(row["safe"] for row in rows),
        "total_reductions": sum(int(row["diagnostic"].get("reductions", 0)) for row in rows),
        "total_recoveries": sum(int(row["diagnostic"].get("recoveries", 0)) for row in rows),
        "maximum_slip_mm": max((float(row["diagnostic"].get("max_slip_mm", 0.0)) for row in rows), default=None),
        "closeout_gates": gates,
    }
    payload["complete"] = len(rows) == 3
    payload["interpretable"] = bool(payload["complete"] and all(row["valid_run"] for row in rows))
    payload["integration_closeout_eligible"] = bool(
        payload["interpretable"] and all(gates.values())
    )
    payload["status"] = (
        "integration_closeout_eligible"
        if payload["integration_closeout_eligible"]
        else "complete_negative"
        if payload["complete"]
        else "partial"
    )


def gpu_preflight() -> None:
    gpu.PREFLIGHT = PREFLIGHT
    gpu.gpu_preflight()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = load(PROTOCOL)
    audit = load(AUDIT)
    if not audit["passed"] or audit["protocol_sha256"] != development.sha256(PROTOCOL):
        raise RuntimeError("stale v10-R4 protocol audit")
    for row in protocol["frozen_inputs"] + protocol["frozen_sources"]:
        path = ROOT / row["path"]
        if not path.is_file() or development.sha256(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
            raise RuntimeError(f"frozen v10-R4 input changed: {row['path']}")
    if args.prepare_only:
        for case in protocol["cases"]:
            print(" ".join(command(case, RAW / case["case_id"], protocol["execution"]["max_steps"])))
        print("STEP_19_17_V10R4_PREPARE: PASS (3 commands)")
        return 0
    gpu_preflight()
    if not MARKER.exists():
        if RAW.exists() or SUMMARY.exists():
            raise FileExistsError("v10-R4 output exists without execution marker")
        write(MARKER, {
            "schema": "step_19_17_v10r4_execution_marker_v1",
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": development.sha256(PROTOCOL),
            "completed_case_rerun_forbidden": True,
        })
    elif not args.resume:
        raise FileExistsError("v10-R4 probe opened; use --resume for absent cases only")
    payload = {
        "schema": "step_19_17_v10r4_adaptive_integration_matrix_v1",
        "date": "2026-08-26",
        "protocol_sha256": development.sha256(PROTOCOL),
        "runs": [],
        "status": "partial",
    }
    if SUMMARY.exists():
        payload = load(SUMMARY)
    completed = {row["case_id"] for row in payload["runs"]}
    total = len(protocol["cases"])
    for index, case in enumerate(protocol["cases"], start=1):
        if case["case_id"] in completed:
            print(f"[{index}/{total}] {case['case_id']}: immutable row retained", flush=True)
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
            f"[{index}/{total}] {case['condition_id']}: {evaluation['outcome_class']}; "
            f"valid={evaluation['valid_run']}; safe={evaluation['safe']}",
            flush=True,
        )
    summarize(payload)
    write(SUMMARY, payload)
    print(f"STEP_19_17_V10R4_PROBE: {payload['status'].upper()} (3/3)")
    return 0 if payload["interpretable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
