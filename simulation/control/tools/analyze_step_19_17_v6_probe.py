#!/usr/bin/env python3
"""Read-only acceptance analysis for the Step19.17-v6 viability probe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_19_17_v6_probe_protocol.json"
MATRIX = ROOT / "results/step_19_17_v6_probe_matrix.json"
OUTPUT = ROOT / "results/step_19_17_v6_probe_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v6 probe analysis")
    protocol = json.loads(PROTOCOL.read_text())
    matrix = json.loads(MATRIX.read_text())
    rows = matrix["runs"]
    completed = [row for row in rows if "max_grasp_slip_mm" in row.get("metrics", {})]
    contacts = [contact for row in rows for contact in row["contacts"]]
    texts = [(row, (ROOT / row["console_log"]).read_text(errors="replace")) for row in rows]
    checks = {
        "protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL),
        "complete_3": len(rows) == 3 and matrix["complete"],
        "success_3": len(rows) == 3 and all(row["result"] == "SUCCESS" for row in rows),
        "valid_3": len(rows) == 3 and all(row["valid_run"] for row in rows),
        "safe_3": len(rows) == 3 and all(row["safe"] for row in rows),
        "slip_at_most_2mm": len(completed) == 3 and all(float(row["metrics"]["max_grasp_slip_mm"]) <= 2.0 for row in completed),
        "contact_gap_valid": len(contacts) == 6 and all(abs(contact["signed_total_aperture_gap_mm"]) <= 0.20 for contact in contacts),
        "no_release_latch_timeout": all("release_latch' timed out" not in row["result"] for row in rows),
        "no_guide_crossing": all("guide boundary" not in row["result"] for row in rows),
        "controller_present_3": all("STEP19_17_V6_BOUNDED_FORCE_BIAS:" in text for _, text in texts),
        "transport_margin_3": all("STEP19_17_V6_NEW_TRANSPORT_MARGIN:" in text for _, text in texts),
        "console_hashes": all(sha256(ROOT / row["console_log"]) == row["console_sha256"] for row in rows),
        "v5_matrix_unchanged": next(item["sha256"] for item in protocol["frozen_inputs"] if item["path"] == "results/step_19_17_v5_development_matrix.json") == sha256(ROOT / "results/step_19_17_v5_development_matrix.json"),
    }
    passed = all(checks.values())
    payload = {
        "schema": "step_19_17_v6_probe_analysis_v1",
        "date": "2026-08-25",
        "passed": passed,
        "classification": "viability_probe_accepted" if passed else "complete_negative_v6_probe",
        "checks": checks,
        "aggregate": matrix["aggregate"],
        "decision": {
            "full_paired_matrix_allowed": passed,
            "probe_counts_as_reliability_claim": False,
            "same_probe_rerun_or_retune_allowed": False,
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V6_PROBE_ANALYSIS: {'PASS' if passed else 'COMPLETE_NEGATIVE'} ({sum(checks.values())}/{len(checks)} gates)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
