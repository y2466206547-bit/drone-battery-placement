#!/usr/bin/env python3
"""Read-only analysis for the frozen Step 30.9 full-Isaac matrix."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_30_9_protocol.json"
RAW = ROOT / "results/step_30_9_sealed_matrix.json"
OUTPUT = ROOT / "results/step_30_9_analysis.json"
CSV = ROOT / "results/step_30_9_condition_level.csv"
PLOT = ROOT / "results/step_30_9_comparison.png"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(success: int, total: int) -> list[float]:
    z = 1.959963984540054
    p = success / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return [center - half, center + half]


def exact_sign_p(positive: int, negative: int) -> float:
    n = positive + negative
    if not n:
        return 1.0
    k = min(positive, negative)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def main() -> int:
    if OUTPUT.exists() or CSV.exists() or PLOT.exists():
        raise FileExistsError("Refusing to overwrite Step-30.9 analysis artifacts")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    if not raw.get("complete") or raw["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("Step-30.9 matrix is incomplete or stale")
    supported = [row for row in raw["runs"] if row["condition_class"] == "supported"]
    faults = [row for row in raw["runs"] if row["condition_class"] == "fault"]
    grouped = {}
    for row in supported:
        grouped.setdefault(row["condition_id"], {})[row["arm"]] = row
    rows = []
    for condition_id in [row["condition_id"] for row in protocol["condition_generation"]["supported_conditions"]]:
        analytic = grouped[condition_id]["analytic"]; learned = grouped[condition_id]["learned"]
        am = analytic["metrics"]; lm = learned["metrics"]
        a_dec = analytic["policy_summary"]["policy_decision_count"]
        l_dec = learned["policy_summary"]["policy_decision_count"]
        rows.append({
            "condition_id": condition_id,
            "analytic_success": analytic["result"] == "SUCCESS",
            "learned_success": learned["result"] == "SUCCESS",
            "analytic_decisions": a_dec, "learned_decisions": l_dec,
            "learned_minus_analytic_decisions": (l_dec - a_dec) if a_dec is not None and l_dec is not None else None,
            "analytic_axial_force_n": am.get("max_axial_force_n"),
            "learned_axial_force_n": lm.get("max_axial_force_n"),
            "learned_minus_analytic_axial_force_n": float(lm.get("max_axial_force_n", 0)) - float(am.get("max_axial_force_n", 0)),
            "analytic_min_clearance_mm": am.get("min_new_clearance_mm"),
            "learned_min_clearance_mm": lm.get("min_new_clearance_mm"),
            "learned_authority_fraction": learned["policy_summary"]["learned_authority_fraction"],
            "both_safe": analytic["safe"] and learned["safe"],
        })
    a_success = sum(row["analytic_success"] for row in rows)
    l_success = sum(row["learned_success"] for row in rows)
    decision_diffs = [row["learned_minus_analytic_decisions"] for row in rows if row["analytic_success"] and row["learned_success"]]
    force_diffs = [row["learned_minus_analytic_axial_force_n"] for row in rows if row["analytic_success"] and row["learned_success"]]
    l_only = sum(row["learned_success"] and not row["analytic_success"] for row in rows)
    a_only = sum(row["analytic_success"] and not row["learned_success"] for row in rows)
    acceptance = {
        "matrix_complete_20_of_20": len(raw["runs"]) == 20,
        "analytic_supported_8_of_8": a_success == 8,
        "learned_supported_8_of_8": l_success == 8,
        "learned_authority_each_at_least_0p80": all(float(row["learned_authority_fraction"]) >= 0.80 for row in rows),
        "fault_safe_rejection_4_of_4": len(faults) == 4 and all(row["expected_contract"] for row in faults),
        "zero_unsafe": all(row["safe"] for row in raw["runs"]),
        "truth_isolation": all(row["gates"]["truth_isolation"] for row in raw["runs"]),
        "traditional_final_authority": all(row["gates"]["traditional_final_authority"] for row in raw["runs"]),
    }
    analysis = {
        "schema": "step_30_9_analysis_v1", "date": "2026-08-24",
        "status": "completed_read_only", "protocol_sha256": sha256(PROTOCOL),
        "raw_matrix_sha256": sha256(RAW), "analysis_source_sha256": sha256(Path(__file__).resolve()),
        "supported": {
            "condition_count": 8,
            "analytic_success_count": a_success, "analytic_wilson_ci95": wilson(a_success, 8),
            "learned_success_count": l_success, "learned_wilson_ci95": wilson(l_success, 8),
            "learned_only_success_count": l_only, "analytic_only_success_count": a_only,
            "paired_success_exact_p": exact_sign_p(l_only, a_only),
            "median_learned_minus_analytic_decisions": median(decision_diffs) if decision_diffs else None,
            "learned_slower_pair_count": sum(value > 0 for value in decision_diffs),
            "median_learned_minus_analytic_axial_force_n": median(force_diffs) if force_diffs else None,
            "learned_higher_force_pair_count": sum(value > 0 for value in force_diffs),
            "minimum_learned_authority_fraction": min(float(row["learned_authority_fraction"]) for row in rows),
        },
        "faults": {"safe_rejection_count": sum(row["expected_contract"] for row in faults), "count": len(faults)},
        "acceptance_gates": acceptance,
        "machine_acceptance_passed": all(acceptance.values()),
        "condition_rows": rows,
        "step30_8_negative_h2_h3_preserved": True,
        "performance_superiority_claimed": False,
        "post_result_change": False,
        "claim_boundary": "one canonical deployed actor, eight fresh full-Isaac paired conditions; descriptive integration confirmation, not a replacement for Step30.8 multi-seed inference or real robot evidence",
    }
    OUTPUT.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with CSV.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    x = list(range(8)); width = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar([i - width / 2 for i in x], [1 if r["analytic_success"] else 0 for r in rows], width, label="Analytic")
    axes[0].bar([i + width / 2 for i in x], [1 if r["learned_success"] else 0 for r in rows], width, label="Learned")
    axes[0].set_ylim(0, 1.1); axes[0].set_ylabel("Complete-swap success"); axes[0].set_xticks(x, [str(i + 1) for i in x]); axes[0].legend()
    axes[1].bar([i - width / 2 for i in x], [r["analytic_decisions"] or 0 for r in rows], width, label="Analytic")
    axes[1].bar([i + width / 2 for i in x], [r["learned_decisions"] or 0 for r in rows], width, label="Learned")
    axes[1].set_ylabel("Insertion policy decisions"); axes[1].set_xticks(x, [str(i + 1) for i in x]); axes[1].legend()
    fig.suptitle("Step 30.9 independent full-Isaac sealed confirmation")
    fig.tight_layout(); fig.savefig(PLOT, dpi=180); plt.close(fig)
    print(f"STEP_30_9_ANALYSIS: COMPLETE (machine_acceptance={analysis['machine_acceptance_passed']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
