#!/usr/bin/env python3
"""Independently audit Step 30.9 sealed raw and analysis artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_30_9_protocol.json"
R = ROOT / "results/step_30_9_sealed_matrix.json"
A = ROOT / "results/step_30_9_analysis.json"
C = ROOT / "results/step_30_9_condition_level.csv"
G = ROOT / "results/step_30_9_comparison.png"
O = ROOT / "results/step_30_9_result_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if O.exists():
        raise FileExistsError("Refusing to overwrite Step-30.9 result audit")
    p = json.loads(P.read_text()); r = json.loads(R.read_text()); a = json.loads(A.read_text())
    checks = []
    def check(name, value): checks.append({"name": name, "passed": bool(value)})
    check("raw_schema", r["schema"] == "step_30_9_sealed_matrix_v1")
    check("analysis_schema", a["schema"] == "step_30_9_analysis_v1")
    check("protocol_hash_raw", r["protocol_sha256"] == sha256(P))
    check("protocol_hash_analysis", a["protocol_sha256"] == sha256(P))
    check("raw_hash_analysis", a["raw_matrix_sha256"] == sha256(R))
    check("analysis_source_hash", a["analysis_source_sha256"] == sha256(ROOT / "tools/analyze_step_30_9_sealed.py"))
    check("complete", r["complete"] and len(r["runs"]) == p["planned_sealed_run_count"] == 20)
    check("unique_cases", {x["case_id"] for x in r["runs"]} == {x["case_id"] for x in p["cases"]})
    check("completed_rerun_forbidden", r["rerun_completed_case_allowed"] is False)
    check("no_post_opening_change", r["post_opening_change"] is False and a["post_result_change"] is False)
    check("step30_8_negatives_preserved", a["step30_8_negative_h2_h3_preserved"] is True and a["performance_superiority_claimed"] is False)
    for index, row in enumerate(r["runs"]):
        case = next(x for x in p["cases"] if x["case_id"] == row["case_id"])
        check(f"case_{index}_seed", row["seed"] == case["seed"])
        check(f"case_{index}_arm", row["arm"] == case["arm"])
        check(f"case_{index}_console", (ROOT / row["console_log"]).is_file() and sha256(ROOT / row["console_log"]) == row["console_sha256"])
        check(f"case_{index}_policy", row["policy_path"] is not None and (ROOT / row["policy_path"]).is_file() and sha256(ROOT / row["policy_path"]) == row["policy_sha256"])
        check(f"case_{index}_safe", row["safe"] is True)
    with C.open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    check("csv_rows", len(csv_rows) == 8)
    check("plot_png", G.is_file() and G.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n")
    check("machine_gate_consistency", a["machine_acceptance_passed"] == all(a["acceptance_gates"].values()))
    passed = all(x["passed"] for x in checks)
    out = {
        "schema": "step_30_9_result_audit_v1", "date": "2026-08-24",
        "passed": passed, "passed_count": sum(x["passed"] for x in checks), "check_count": len(checks),
        "evidence_integrity_passed": passed, "machine_acceptance_passed": a["machine_acceptance_passed"],
        "unsafe_run_count": r["aggregate"]["unsafe_run_count"],
        "protocol_sha256": sha256(P), "raw_sha256": sha256(R), "analysis_sha256": sha256(A),
        "csv_sha256": sha256(C), "plot_sha256": sha256(G), "checks": checks,
    }
    O.write_text(json.dumps(out, indent=2) + "\n")
    print(f"STEP_30_9_RESULT_AUDIT: {'PASS' if passed else 'FAIL'} ({out['passed_count']}/{out['check_count']}, machine_acceptance={out['machine_acceptance_passed']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
