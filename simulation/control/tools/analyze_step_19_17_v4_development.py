#!/usr/bin/env python3
"""Read-only analysis of Step19.17-v4 development."""

from __future__ import annotations

import hashlib, json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]; PROTOCOL = ROOT / "results/step_19_17_v4_development_protocol.json"; MATRIX = ROOT / "results/step_19_17_v4_development_matrix.json"; OUTPUT = ROOT / "results/step_19_17_v4_development_analysis.json"
def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists(): raise FileExistsError("Refusing to overwrite Step19.17-v4 analysis")
    protocol = json.loads(PROTOCOL.read_text()); matrix = json.loads(MATRIX.read_text()); rows = matrix["runs"]; candidate = [r for r in rows if r["physical_system"] == "step19_17_v4_candidate_r2"]; completed = [r for r in candidate if "max_grasp_slip_mm" in r.get("metrics", {})]; contacts = [c for r in candidate for c in r["contacts"]]; texts = [(r, (ROOT / r["console_log"]).read_text(errors="replace")) for r in candidate]
    transport = [r for r, t in texts if "STEP19_17_V4_NEW_TRANSPORT_MARGIN:" in t]; controller = [r for r, t in texts if "STEP19_17_V4_DIRECTIONAL_UNLOAD:" in t]; minus = [r for r, t in texts if "direction=away_from_y_minus" in t]; plus = [r for r, t in texts if "direction=away_from_y_plus" in t]
    checks = {"protocol_hash": matrix["protocol_sha256"] == sha256(PROTOCOL), "complete_9": len(rows) == 9 and matrix["complete"], "candidate_6": len(candidate) == 6, "candidate_success_6": len(candidate) == 6 and all(r["result"] == "SUCCESS" for r in candidate), "candidate_valid_6": len(candidate) == 6 and all(r["valid_run"] for r in candidate), "candidate_safe_6": len(candidate) == 6 and all(r["safe"] for r in candidate), "candidate_slip_at_most_2mm": len(completed) == 6 and all(float(r["metrics"]["max_grasp_slip_mm"]) <= 2.0 for r in completed), "all_contacts_and_gap_valid": len(contacts) == 12 and all(abs(c["signed_total_aperture_gap_mm"]) <= 0.20 for c in contacts), "no_release_latch_timeout": all("release_latch' timed out" not in r["result"] for r in candidate), "no_guide_crossing": all("guide boundary" not in r["result"] for r in candidate), "new_transport_margin_6": len(transport) == 6, "directional_controller_present_6": len(controller) == 6, "both_unload_signs_observed": bool(minus) and bool(plus), "console_hashes": all(sha256(ROOT / r["console_log"]) == r["console_sha256"] for r in rows), "v1_matrix_unchanged": next(x["sha256"] for x in protocol["frozen_inputs"] if x["path"] == "results/step_19_17_development_matrix.json") == sha256(ROOT / "results/step_19_17_development_matrix.json"), "v2_matrix_unchanged": next(x["sha256"] for x in protocol["frozen_inputs"] if x["path"] == "results/step_19_17_v2_development_matrix.json") == sha256(ROOT / "results/step_19_17_v2_development_matrix.json"), "v3_matrix_unchanged": next(x["sha256"] for x in protocol["frozen_inputs"] if x["path"] == "results/step_19_17_v3_development_matrix.json") == sha256(ROOT / "results/step_19_17_v3_development_matrix.json"), "confirmation_unchanged": next(x["sha256"] for x in protocol["frozen_inputs"] if x["path"] == "results/step_30_9r2_confirmation_matrix.json") == sha256(ROOT / "results/step_30_9r2_confirmation_matrix.json")}
    passed = all(checks.values()); result = {"schema": "step_19_17_v4_development_analysis_v1", "date": "2026-08-25", "passed": passed, "classification": "development_accepted" if passed else "complete_negative_v4_candidate", "checks": checks, "aggregate": matrix["aggregate"], "decision": {"v4_adopted_for_gui_candidate": passed, "ready_for_gui_review": passed, "independent_confirmation_executed": False, "step30_complete": False, "same_matrix_retune_forbidden": True}}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n"); print(f"STEP_19_17_V4_ANALYSIS: {'PASS' if passed else 'COMPLETE_NEGATIVE'} ({sum(checks.values())}/{len(checks)} gates)"); return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
