#!/usr/bin/env python3
"""Read-only diagnosis of Step30.9 old-visual failures with the R1 candidate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.step_30_9r1_late_route_consensus import localize_multiview_shadow


RAW = ROOT / "results/step_30_9_sealed_raw"
PROTOCOL = ROOT / "results/step_30_9_protocol.json"
MATRIX = ROOT / "results/step_30_9_sealed_matrix.json"
OUTPUT = ROOT / "results/step_30_9r1_original_readonly_diagnosis.json"
REFERENCE = (
    ROOT
    / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step30.9-R1 diagnosis")
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    rows = []
    for run in matrix["runs"]:
        if run["condition_class"] != "supported":
            continue
        inference = (
            RAW
            / f"{run['case_id']}_old_inference"
            / "step_23_7_wrist_old_battery_multiview_shadow.json"
        )
        original = json.loads(inference.read_text(encoding="utf-8"))
        candidate, _ = localize_multiview_shadow(
            REFERENCE,
            RAW / run["case_id"] / "camera",
            enable_step_24_3_bay_datum_estimate=True,
        )
        old_datum = original["step_24_3_bay_datum_estimate"]
        new_datum = candidate["step_24_3_bay_datum_estimate"]
        evidence = candidate["step_30_9r1_late_route_consensus"]
        rows.append(
            {
                "case_id": run["case_id"],
                "arm": run["arm"],
                "original_full_task_result": run["result"],
                "original_visual_accepted": old_datum["accepted"],
                "original_rejection_reasons": old_datum["rejection_reasons"],
                "candidate_visual_accepted": new_datum["accepted"],
                "candidate_rejection_reasons": new_datum["rejection_reasons"],
                "candidate_accepted_labels": evidence["accepted_labels"],
                "candidate_fused_raw_y_mm": evidence["fused_raw_y_mm"],
                "candidate_consensus_mad_mm": evidence["consensus_mad_mm"],
                "candidate_gates": evidence["gates"],
                "source_inference_sha256": sha256(inference),
            }
        )
    original_failures = [row for row in rows if not row["original_visual_accepted"]]
    recovered = [row for row in original_failures if row["candidate_visual_accepted"]]
    payload = {
        "schema": "step_30_9r1_original_readonly_diagnosis_v1",
        "date": "2026-08-25",
        "classification": "posthoc_mechanism_diagnosis_not_new_confirmation",
        "original_protocol_sha256": sha256(PROTOCOL),
        "original_matrix_sha256": sha256(MATRIX),
        "original_files_modified": False,
        "original_runs_rerun": False,
        "candidate_threshold_tuned_on_original": False,
        "rows": rows,
        "aggregate": {
            "supported_rows": len(rows),
            "original_visual_accepted": sum(
                row["original_visual_accepted"] for row in rows
            ),
            "original_visual_rejected": len(original_failures),
            "candidate_diagnostic_accepted": sum(
                row["candidate_visual_accepted"] for row in rows
            ),
            "original_rejections_diagnostically_recovered": len(recovered),
        },
        "claim_boundary": (
            "Candidate replay explains the frozen failures only; it is not a "
            "new success-rate result and cannot replace fresh development or confirmation."
        ),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    accepted = len(rows) == 16 and len(original_failures) == 3 and len(recovered) == 3
    print(
        "STEP_30_9R1_ORIGINAL_READONLY: "
        f"{'PASS' if accepted else 'FAIL'} "
        f"(original={len(rows)-len(original_failures)}/{len(rows)}, "
        f"candidate_diagnostic={sum(row['candidate_visual_accepted'] for row in rows)}/{len(rows)}, "
        f"recovered={len(recovered)}/{len(original_failures)})"
    )
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
