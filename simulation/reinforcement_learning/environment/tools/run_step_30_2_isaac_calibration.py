#!/usr/bin/env python3
"""Run/resume three fresh full-Isaac Step-30.2 expert calibration traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ISAAC = Path("/home/roboticlab/isaacsim/python.sh")
CONTROLLER = ROOT / "pick_place_ik.py"
PROTOCOL = ROOT / "results/step_30_2_protocol.json"
RAW = ROOT / "results/step_30_2_isaac_calibration_raw"
SUMMARY = ROOT / "results/step_30_2_isaac_calibration.json"
CALIBRATION = ROOT / "results/step_30_2_tier_a_calibration.json"
REFERENCE = ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
QUALITY_MODEL = ROOT / "results/step_28_8_quality_residual_model.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def command(condition: dict[str, Any], output: Path) -> list[str]:
    result = [
        str(ISAAC), str(CONTROLLER), "--headless", "--max-steps", "40000",
        "--step-delay", "0.0",
        "--camera-audit-dir", str(output / "camera"),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir", str(REFERENCE),
        "--wrist-old-multiview-output", str(output / "old_inference"),
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output", str(output / "wrist_empty_bay_runtime.json"),
        "--enable-step28-safe-bay-datum-arbitration",
        "--enable-step28-6-late-view-preentry-fusion",
        "--enable-step28-8-quality-residual-preentry",
        "--step28-8-quality-residual-model-path", str(QUALITY_MODEL),
        "--trace-axial-force", str(output / "axial_trace.csv"),
        "--trace-contact-breakdown", str(output / "contact_trace.csv"),
        "--robustness-sample-seed", str(condition["seed"]),
    ]
    result.extend(str(item) for item in condition["arguments"])
    return result


def execute(condition: dict[str, Any], output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "console.log"
    cmd = command(condition, output)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            if "STATE:" in line or "RESULT:" in line:
                print(f"[{condition['condition_id']}] {line.strip()}", flush=True)
        return_code = process.wait()
    elapsed = time.monotonic() - started
    text = log_path.read_text(encoding="utf-8", errors="replace")
    axial = output / "axial_trace.csv"
    contact = output / "contact_trace.csv"
    accepted = bool(
        return_code == 0 and "RESULT: SUCCESS" in text
        and axial.is_file() and contact.is_file()
    )
    return {
        "condition_id": condition["condition_id"],
        "seed": condition["seed"],
        "command": cmd,
        "return_code": return_code,
        "elapsed_s": round(elapsed, 3),
        "accepted": accepted,
        "console_log": str(log_path.relative_to(ROOT)),
        "console_sha256": sha256(log_path),
        "axial_trace": str(axial.relative_to(ROOT)) if axial.is_file() else None,
        "axial_trace_sha256": sha256(axial) if axial.is_file() else None,
        "contact_trace_sha256": sha256(contact) if contact.is_file() else None,
    }


def positive_median(values: list[float], fallback: float) -> float:
    finite = [value for value in values if math.isfinite(value) and value > 1e-7]
    return statistics.median(finite) if finite else fallback


def clipped(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def derive_calibration(runs: list[dict[str, Any]]) -> dict[str, Any]:
    free_delta: list[float] = []
    near_delta: list[float] = []
    crawl_delta: list[float] = []
    peak_axial: list[float] = []
    peak_lateral: list[float] = []
    row_counts: list[int] = []
    for run in runs:
        with (ROOT / run["axial_trace"]).open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        row_counts.append(len(rows))
        peak_axial.append(max(float(row["raw_axial_force_n"]) for row in rows))
        peak_lateral.append(max(float(row["lateral_force_n"]) for row in rows))
        for previous, current in zip(rows, rows[1:]):
            before = float(previous["axial_error_mm"])
            delta_m = (before - float(current["axial_error_mm"])) / 1000.0
            force = max(float(previous["raw_axial_force_n"]), float(current["raw_axial_force_n"]))
            if force >= 0.5:
                continue
            if before > 4.0:
                free_delta.append(delta_m)
            elif before > -1.0:
                near_delta.append(delta_m)
            else:
                crawl_delta.append(delta_m)
    free_decision = clipped(6.0 * positive_median(free_delta, 0.00020), 0.00060, 0.00150)
    near_decision = clipped(6.0 * positive_median(near_delta, 0.00005), 0.00012, 0.00050)
    crawl_decision = clipped(6.0 * positive_median(crawl_delta, 0.00003), 0.00006, 0.00030)
    trace_digest = hashlib.sha256(
        "".join(str(run["axial_trace_sha256"]) for run in runs).encode("utf-8")
    ).hexdigest()
    return {
        "schema": "step_30_2_tier_a_calibration_v1",
        "date": "2026-08-22",
        "source": "fresh_step_30_full_isaac_expert_traces_and_frozen_controller_constants",
        "isaac_trace_count": len(runs),
        "calibration_sha256": trace_digest,
        "free_advance_per_decision_m": round(free_decision, 9),
        "near_seat_advance_per_decision_m": round(near_decision, 9),
        "final_crawl_per_decision_m": round(crawl_decision, 9),
        "axial_force_filter_alpha_per_frame": 0.10,
        "base_contact_stiffness_n_m": 20000.0,
        "lateral_contact_stiffness_n_m": 4500.0,
        "observed_trace_row_counts": row_counts,
        "observed_peak_axial_force_n": [round(value, 6) for value in peak_axial],
        "observed_peak_lateral_force_n": [round(value, 6) for value in peak_lateral],
        "claim_boundary": "calibrates_low_order_tier_a_only_not_high_fidelity_validation",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["controller_sha256"] != sha256(CONTROLLER):
        raise SystemExit("Controller differs from the frozen Step-30.2 protocol")
    runs: list[dict[str, Any]] = []
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and SUMMARY.is_file():
        existing = {
            row["condition_id"]: row
            for row in json.loads(SUMMARY.read_text(encoding="utf-8")).get("runs", [])
            if row.get("accepted")
        }
    for condition in protocol["isaac_calibration_conditions"]:
        condition_id = condition["condition_id"]
        if condition_id in existing:
            runs.append(existing[condition_id])
            print(f"[{condition_id}] RESUME: accepted evidence retained", flush=True)
            continue
        run = execute(condition, RAW / condition_id)
        runs.append(run)
        write_json(SUMMARY, {
            "schema": "step_30_2_isaac_calibration_runs_v1",
            "status": "partial", "runs": runs,
        })
        if not run["accepted"]:
            raise SystemExit(f"Isaac calibration failed: {condition_id}")
    calibration = derive_calibration(runs)
    write_json(CALIBRATION, calibration)
    write_json(SUMMARY, {
        "schema": "step_30_2_isaac_calibration_runs_v1",
        "date": "2026-08-22",
        "status": "accepted_3_of_3",
        "all_fresh_seed_namespace": all(int(row["seed"]) >= 300000 for row in runs),
        "zero_historical_training_data": True,
        "runs": runs,
        "calibration_path": str(CALIBRATION.relative_to(ROOT)),
        "calibration_sha256": sha256(CALIBRATION),
    })
    print(
        "STEP_30_2_ISAAC_CALIBRATION: PASS "
        f"(3/3, Tier-A free step={calibration['free_advance_per_decision_m'] * 1000:.3f} mm/decision)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
