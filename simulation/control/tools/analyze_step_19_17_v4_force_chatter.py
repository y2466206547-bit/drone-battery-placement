#!/usr/bin/env python3
"""Read-only post-result diagnosis of Step19.17-v4 force-direction chatter."""

from __future__ import annotations

import hashlib, json, re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]; PROTOCOL = ROOT / "results/step_19_17_v4_development_protocol.json"; MATRIX = ROOT / "results/step_19_17_v4_development_matrix.json"; ANALYSIS = ROOT / "results/step_19_17_v4_development_analysis.json"; OUTPUT = ROOT / "results/step_19_17_v4_force_chatter_diagnosis.json"
PATTERN = re.compile(r"y_minus/y_plus_n=([0-9.]+)/([0-9.]+), direction=([^,]+)")
def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite Step19.17-v4 chatter diagnosis")
    protocol = json.loads(PROTOCOL.read_text()); matrix = json.loads(MATRIX.read_text()); analysis = json.loads(ANALYSIS.read_text()); candidate = [r for r in matrix["runs"] if r["physical_system"] == "step19_17_v4_candidate_r2"]; rows = []
    for run in candidate:
        text = (ROOT / run["console_log"]).read_text(errors="replace"); samples = [{"y_minus_n": float(a), "y_plus_n": float(b), "direction": d} for a, b, d in PATTERN.findall(text)]; transitions = sum(samples[i]["direction"] != samples[i - 1]["direction"] for i in range(1, len(samples))); rows.append({"case_id": run["case_id"], "result": run["result"], "sample_count": len(samples), "max_y_minus_n": max([s["y_minus_n"] for s in samples], default=0.0), "max_y_plus_n": max([s["y_plus_n"] for s in samples], default=0.0), "away_from_y_minus_count": sum(s["direction"] == "away_from_y_minus" for s in samples), "away_from_y_plus_count": sum(s["direction"] == "away_from_y_plus" for s in samples), "hold_count": sum(s["direction"] == "hold_y" for s in samples), "logged_direction_transition_count": transitions})
    checks = {"protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL), "complete_negative_analysis": analysis["classification"] == "complete_negative_v4_candidate", "six_candidate_rows": len(candidate) == 6, "controller_logged_all_rows": all(r["sample_count"] > 0 for r in rows), "y_minus_never_triggered": all(r["away_from_y_minus_count"] == 0 for r in rows), "y_plus_triggered_all_rows": all(r["away_from_y_plus_count"] > 0 for r in rows), "hold_and_unload_chatter_all_rows": all(r["away_from_y_plus_count"] > 0 and r["hold_count"] > 0 and r["logged_direction_transition_count"] >= 2 for r in rows), "five_sidewall_stops": sum("sustained guide contact" in r["result"] for r in candidate) == 5, "one_success": sum(r["result"] == "SUCCESS" for r in candidate) == 1, "prior_matrices_unchanged": all(next(x["sha256"] for x in protocol["frozen_inputs"] if x["path"] == rel) == sha256(ROOT / rel) for rel in ("results/step_19_17_development_matrix.json", "results/step_19_17_v2_development_matrix.json", "results/step_19_17_v3_development_matrix.json"))}
    passed = all(checks.values()); result = {"schema": "step_19_17_v4_force_chatter_diagnosis_v1", "date": "2026-08-25", "passed": passed, "passed_count": sum(checks.values()), "check_count": len(checks), "checks": checks, "rows": rows, "causal_boundary": {"supported": ["The v4 controller executed in all six candidate rows.", "Only the y-plus contact channel became dominant in this development matrix.", "The stateless 2 N activation caused repeated hold/unload switching near threshold.", "The current response did not prevent five sustained sidewall safety stops."], "not_supported": ["The y-minus physical sign has been exercised in full Isaac development.", "Reversing the sign is justified by this matrix.", "A specific hysteresis or faster-response parameter has already passed."], "next_design_requirements": ["stateful enter/exit hysteresis", "continued unloading through brief force dips", "separate controlled sign-exercise evidence", "fresh conditions and no v4 rerun"]}}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); print(f"STEP_19_17_V4_FORCE_CHATTER_DIAGNOSIS: {'PASS' if passed else 'FAIL'} ({result['passed_count']}/{result['check_count']})"); return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
