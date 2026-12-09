#!/usr/bin/env python3
"""Analyze the immutable Step19.17-v6 command/displacement/force trace."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v6_diagnostic_protocol.json"
RESULT = ROOT / "results/step_19_17_v6_diagnostic_result.json"
OUTPUT = ROOT / "results/step_19_17_v6_diagnostic_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_bool(value: str) -> bool:
    return value == "True"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 diagnostic analysis")
    protocol = json.loads(PROTOCOL.read_text())
    result = json.loads(RESULT.read_text())
    trace_path = ROOT / result["trace"]
    with trace_path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for item in raw:
        row = dict(item)
        for key in (
            "battery_delta_x_m", "battery_delta_y_m", "flange_delta_x_m", "flange_delta_y_m",
            "y_minus_fy_n", "y_plus_fy_n", "y_minus_norm_n", "y_plus_norm_n", "wall_force_n",
            "predicted_parent_y_step_m", "reference_error_y_m",
        ):
            row[key] = float(row[key])
        row["load_transfer_active"] = as_bool(row["load_transfer_active"])
        row["axial_progress_allowed_by_force"] = as_bool(row["axial_progress_allowed_by_force"])
        rows.append(row)
    active_plus = [row for row in rows if row["y_plus_norm_n"] >= 2.0]
    negative_commands = [index for index, row in enumerate(rows[:-1]) if row["predicted_parent_y_step_m"] < 0.0]
    next_flange_dy = [rows[index + 1]["flange_delta_y_m"] for index in negative_commands]
    next_battery_dy = [rows[index + 1]["battery_delta_y_m"] for index in negative_commands]
    next_battery_dx = [rows[index + 1]["battery_delta_x_m"] for index in negative_commands]
    force_pairs = [
        (rows[index]["y_plus_norm_n"], rows[index + 1]["y_plus_norm_n"])
        for index in negative_commands
    ]
    high_contact = [row for row in rows if row["wall_force_n"] > 5.0]
    simultaneous_axial = [
        index for index in negative_commands
        if rows[index]["axial_progress_allowed_by_force"] and rows[index + 1]["battery_delta_x_m"] < -1e-7
    ]
    direction_consistent = (
        len(active_plus) >= 3
        and sum(row["y_plus_fy_n"] < 0.0 for row in active_plus) / len(active_plus) >= 0.90
    )
    flange_tracks = len(next_flange_dy) >= 3 and sum(value < 0.0 for value in next_flange_dy) / len(next_flange_dy) >= 0.60
    battery_tracks = len(next_battery_dy) >= 3 and sum(value < 0.0 for value in next_battery_dy) / len(next_battery_dy) >= 0.60
    force_decrease_fraction = (
        sum(after < before for before, after in force_pairs) / len(force_pairs)
        if force_pairs else 0.0
    )
    axial_overlap = len(simultaneous_axial) >= 3
    checks = {
        "protocol_hash": result["protocol_sha256"] == sha256(PROTOCOL),
        "diagnostic_sufficient": result["diagnostic_sufficient"] is True,
        "trace_hash": result["trace_sha256"] == sha256(trace_path),
        "minimum_rows": len(rows) >= protocol["diagnostic_sufficiency"]["minimum_finite_trace_rows"],
        "all_numeric_finite": all(
            math.isfinite(value)
            for row in rows
            for key, value in row.items()
            if isinstance(value, float)
        ),
        "y_plus_physical_force_vector_points_negative_y": direction_consistent,
        "negative_y_commands_observed": len(negative_commands) >= 3,
        "console_hash": result["console_sha256"] == sha256(ROOT / result["console_log"]),
        "control_unchanged": result["control_change"] is False,
    }
    if not all(checks.values()):
        classification = "diagnostic_invalid_or_insufficient"
        recommendation = "Do not define a v6 controller. Repair diagnostic evidence first."
    elif not direction_consistent:
        classification = "force_direction_mapping_requires_correction"
        recommendation = "Correct the physical force-vector direction contract before any controller matrix."
    elif not flange_tracks or not battery_tracks:
        classification = "lateral_command_tracking_failure"
        recommendation = "Diagnose IK/flange and grasp transmission before force-control redesign."
    elif axial_overlap:
        classification = "lateral_unload_tracks_but_competes_with_axial_extraction"
        recommendation = "Freeze axial extraction while side contact is active, retain a bounded accumulated Y bias, and probe before a full matrix."
    else:
        classification = "lateral_response_requires_force_proportional_budget"
        recommendation = "Use a force-proportional bounded Y bias with anti-windup and probe before a full matrix."
    payload = {
        "schema": "step_19_17_v6_diagnostic_analysis_v1",
        "date": "2026-08-25",
        "passed": all(checks.values()),
        "classification": classification,
        "checks": checks,
        "metrics": {
            "trace_rows": len(rows),
            "active_y_plus_rows": len(active_plus),
            "active_y_plus_negative_fy_fraction": round(sum(row["y_plus_fy_n"] < 0.0 for row in active_plus) / len(active_plus), 6) if active_plus else None,
            "negative_y_command_rows": len(negative_commands),
            "next_flange_negative_y_fraction": round(sum(value < 0.0 for value in next_flange_dy) / len(next_flange_dy), 6) if next_flange_dy else None,
            "next_battery_negative_y_fraction": round(sum(value < 0.0 for value in next_battery_dy) / len(next_battery_dy), 6) if next_battery_dy else None,
            "median_next_flange_delta_y_mm": round(statistics.median(next_flange_dy) * 1000.0, 6) if next_flange_dy else None,
            "median_next_battery_delta_y_mm": round(statistics.median(next_battery_dy) * 1000.0, 6) if next_battery_dy else None,
            "median_next_battery_delta_x_mm": round(statistics.median(next_battery_dx) * 1000.0, 6) if next_battery_dx else None,
            "next_step_y_plus_force_decrease_fraction": round(force_decrease_fraction, 6),
            "simultaneous_unload_and_axial_progress_rows": len(simultaneous_axial),
            "high_wall_contact_rows": len(high_contact),
            "maximum_wall_force_n": round(max([row["wall_force_n"] for row in rows], default=0.0), 6),
        },
        "causal_boundary": "single fresh diagnostic supports controller selection, not reliability or success-rate claims",
        "recommendation": recommendation,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_DIAGNOSTIC_ANALYSIS: {classification.upper()} ({sum(checks.values())}/{len(checks)} evidence gates)")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
