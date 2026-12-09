#!/usr/bin/env python3
"""Read-only directional diagnosis for the next Step19.17 candidate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
V1_PROTOCOL = ROOT / "results/step_19_17_development_protocol.json"
V1_MATRIX = ROOT / "results/step_19_17_development_matrix.json"
V1_ANALYSIS = ROOT / "results/step_19_17_development_analysis_v2.json"
V2_PROTOCOL = ROOT / "results/step_19_17_v2_development_protocol.json"
V2_MATRIX = ROOT / "results/step_19_17_v2_development_matrix.json"
V2_ANALYSIS = ROOT / "results/step_19_17_v2_development_analysis.json"
CONFIRMATION = ROOT / "results/step_30_9r2_confirmation_matrix.json"
SOURCE = ROOT / "pick_place_ik.py"
OUTPUT = ROOT / "results/step_19_17_v3_directional_extraction_diagnosis.json"


EXTRACTION_PATTERN = re.compile(
    r"horizontal extraction: lateral=(?P<lateral>[0-9.]+) N, battery x=(?P<x>-?[0-9.]+) m, "
    r"angle=(?P<angle>[0-9.]+) deg, wall_force=(?P<wall>[0-9.]+) N, "
    r"target_Y_error=(?P<target_y>-?[0-9.]+) mm, z_minus_force=(?P<z_force>[0-9.]+) N, "
    r"clearance_y/z=(?P<clearance_y>-?[0-9.]+|nan)/(?P<clearance_z>-?[0-9.]+|nan) mm, "
    r"clearance_guard=(?P<guard>True|False)"
)
CROSSING_PATTERN = re.compile(
    r"guide boundary during extraction: (?P<minimum>-?[0-9.]+) mm "
    r"\(y=(?P<y>-?[0-9.]+), z=(?P<z>-?[0-9.]+)\)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def extraction_rows(console_path: Path) -> list[dict]:
    rows = []
    for match in EXTRACTION_PATTERN.finditer(console_path.read_text(errors="replace")):
        row = {}
        for key, value in match.groupdict().items():
            if key == "guard":
                row[key] = value == "True"
            elif value == "nan":
                row[key] = None
            else:
                row[key] = float(value)
        rows.append(row)
    return rows


def crossing_axis(result: str) -> str | None:
    match = CROSSING_PATTERN.search(result)
    if not match:
        return None
    y = float(match.group("y"))
    z = float(match.group("z"))
    if y < 0.0 and z >= 0.0:
        return "y"
    if z < 0.0 and y >= 0.0:
        return "z"
    return "mixed"


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v3 diagnosis")
    v1_protocol = load(V1_PROTOCOL)
    v1_matrix = load(V1_MATRIX)
    v1_analysis = load(V1_ANALYSIS)
    v2_protocol = load(V2_PROTOCOL)
    v2_matrix = load(V2_MATRIX)
    v2_analysis = load(V2_ANALYSIS)
    confirmation = load(CONFIRMATION)
    source = SOURCE.read_text()

    v2_candidate = [r for r in v2_matrix["runs"] if r["physical_system"] == "step19_17_v2_candidate_r2"]
    confirmation_crossings = [r for r in confirmation["runs"] if "guide boundary during extraction" in r["result"]]
    v2_crossings = [r for r in v2_candidate if "guide boundary during extraction" in r["result"]]
    traces = []
    for row in v2_candidate:
        samples = extraction_rows(ROOT / row["console_log"])
        guarded = [sample for sample in samples if sample["guard"]]
        traces.append({
            "case_id": row["case_id"], "result": row["result"],
            "crossing_axis": crossing_axis(row["result"]),
            "sample_count": len(samples), "guard_observed": bool(guarded),
            "last_sample": samples[-1] if samples else None,
            "first_guard_sample": guarded[0] if guarded else None,
        })

    checks = {
        "v1_protocol_hash_unchanged": v1_matrix["protocol_sha256"] == sha256(V1_PROTOCOL),
        "v2_protocol_hash_unchanged": v2_matrix["protocol_sha256"] == sha256(V2_PROTOCOL),
        "v1_complete_negative": v1_analysis["classification"] == "complete_negative_v1_candidate",
        "v2_complete_negative": v2_analysis["classification"] == "complete_negative_v2_candidate",
        "v1_five_extract_timeouts": v1_analysis["failure_attribution"]["candidate_extract_old_timeouts"] == 5,
        "v2_six_extract_failures": len(v2_candidate) == 6 and all("extraction" in r["result"] for r in v2_candidate),
        "v2_five_crossings": len(v2_crossings) == 5,
        "v2_crossings_all_z_axis": len(v2_crossings) == 5 and all(crossing_axis(r["result"]) == "z" for r in v2_crossings),
        "confirmation_crossings_all_y_axis": len(confirmation_crossings) == 2 and all(crossing_axis(r["result"]) == "y" for r in confirmation_crossings),
        "v2_guard_observed_all_candidates": len(traces) == 6 and all(r["guard_observed"] for r in traces),
        "v2_guarded_samples_show_z_collapse": all(r["first_guard_sample"] and r["first_guard_sample"]["clearance_z"] < 0.48 for r in traces),
        "scalar_guard_conflates_y_and_z": "if min(clearance_y, clearance_z) < OLD_EXTRACTION_CLEARANCE_GUARD:" in source,
        "guard_recovery_is_z_only": "self.old_extraction_clearance_guard_active\n                    and clearance_z < OLD_EXTRACTION_CLEARANCE_RELEASE" in source and "target[2] += float(" in source,
        "y_trim_is_reference_not_contact_direction": "self.old_extraction_reference_position[1]\n                        - battery_position[1]" in source,
        "axial_motion_stops_while_guard_active": "not self.old_extraction_clearance_guard_active\n                and wall_force <= 4.0" in source,
        "v1_v2_seed_namespaces_disjoint": {r["seed"] for r in v1_protocol["cases"]}.isdisjoint({r["seed"] for r in v2_protocol["cases"]}),
    }
    passed = all(checks.values())
    result = {
        "schema": "step_19_17_v3_directional_extraction_diagnosis_v1", "date": "2026-08-25",
        "passed": passed, "passed_count": sum(checks.values()), "check_count": len(checks),
        "checks": checks,
        "source_hashes": {
            "pick_place_ik.py": sha256(SOURCE),
            "v1_matrix": sha256(V1_MATRIX), "v2_matrix": sha256(V2_MATRIX),
            "r2_confirmation_matrix": sha256(CONFIRMATION),
        },
        "observations": {
            "r2_confirmation_crossing_axes": [crossing_axis(r["result"]) for r in confirmation_crossings],
            "v2_crossing_axes": [crossing_axis(r["result"]) for r in v2_crossings],
            "v2_candidate_traces": traces,
        },
        "causal_boundary": {
            "supported": [
                "The original independent-confirmation geometry failure is a Y-boundary event.",
                "The v2 candidate converts the failure family into Z collapse after the reachable scalar guard becomes active.",
                "The current scalar minimum-clearance guard couples two axes, but its explicit recovery command is Z-only.",
                "Further scalar guard/release tuning on v1 or v2 evidence is not justified.",
            ],
            "not_supported": [
                "A specific directional controller has already passed Isaac Sim.",
                "The 120 N new-battery transport margin has been exercised by v2.",
                "Hard geometry or force safety thresholds should be relaxed.",
            ],
        },
        "v3_design_constraints": {
            "restore_baseline_clearance_guard_release_mm": [0.30, 0.40],
            "separate_y_and_z_handling": True,
            "permitted_direction_signal": "opposed y-minus/y-plus guide contact force and accepted visual/proprioceptive extraction reference",
            "forbidden_direction_signal": "simulated true clearance or true bay pose as new control authority",
            "retain_supported_v2_contact_close_force_n": 50.0,
            "retain_unexercised_transport_force_for_fresh_test_n": 120.0,
            "retain_release_support_unload_step_mm": 0.08,
            "hard_safety_threshold_change": False,
            "fresh_conditions_required": True,
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V3_DIRECTIONAL_DIAGNOSIS: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
