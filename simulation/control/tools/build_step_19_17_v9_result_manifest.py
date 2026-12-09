#!/usr/bin/env python3
"""Build the Step19.17-v9 factorized-diagnostic result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v9_result_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 result manifest")
    files = [
        "results/step_19_17_v9_factorized_definition.md",
        "results/step_19_17_v9_factorized_isolation_audit.json",
        "results/step_19_17_v9_factorized_isolation_audit_v2.json",
        "results/step_19_17_v9_factorized_isolation_audit_v3.json",
        "results/step_19_17_v9_factorized_protocol.json",
        "results/step_19_17_v9_factorized_protocol_audit.json",
        "results/step_19_17_v9_factorized_execution_marker.json",
        "results/step_19_17_v9_factorized_matrix.json",
        "results/step_19_17_v9_factorized_analysis.json",
        "results/step_19_17_v9_factorized_analysis_v2.json",
        "results/step_19_17_v9_factorized_summary.md",
        "tools/step_19_17_v9_factorized_diagnostic.py",
        "tools/audit_step_19_17_v9_factorized_isolation.py",
        "tools/audit_step_19_17_v9_factorized_isolation_v2.py",
        "tools/audit_step_19_17_v9_factorized_isolation_v3.py",
        "tools/build_step_19_17_v9_factorized_protocol.py",
        "tools/audit_step_19_17_v9_factorized_protocol.py",
        "tools/run_step_19_17_v9_factorized.py",
        "tools/analyze_step_19_17_v9_factorized.py",
        "tools/analyze_step_19_17_v9_factorized_v2.py",
        "tools/build_step_19_17_v9_result_manifest.py",
        "tools/audit_step_19_17_v9_result_manifest.py",
        "steps/step_19_17_v9_original_bias_diagnostic.py",
        "steps/step_19_17_v9_y_neutral_diagnostic.py",
        "steps/step_19_17_v9_roll_neutral_diagnostic.py",
        "steps/step_19_17_v9_both_neutral_diagnostic.py",
        "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py",
        "results/step_19_17_v8_result_manifest.json",
        "README.md",
        "PROJECT_STATUS.md",
        "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md",
        "steps/README.md",
        "STEP_30_LOG.md",
    ]
    files += sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "results/step_19_17_v9_factorized_raw").glob("*/console.log")
    )
    if len(files) != len(set(files)):
        raise RuntimeError("duplicate v9 manifest path")
    rows = []
    for relative in files:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(relative)
        rows.append({"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size})
    payload = {
        "schema": "step_19_17_v9_result_manifest_v1",
        "date": "2026-08-26",
        "status": "complete_interpretable_no_factor_arm_advanced",
        "aggregate": {
            "isolation_audit_v1": "25/32_retained_parser_false_failure",
            "isolation_audit_v2": "34/34",
            "final_isolation_audit_v3": "24/24",
            "protocol_audit": "113/113",
            "completed_runs": "12/12",
            "original": "3/3_diagnostic_complete",
            "y_neutral": "1/3_complete_1_close_crossing_1_release_latch_timeout",
            "roll_neutral": "3/3_complete_but_max_wall_regression_0.660N",
            "both_neutral": "0/3_complete_3_close_crossing",
            "analysis_v1": "9/10_retained_missing_timeout_class",
            "analysis_v2": "12/12_interpretable_no_candidate",
        },
        "decision": {
            "original_mechanical_biases_retained": True,
            "eligible_full_task_candidate_arms": [],
            "full_task_matrix_opened": False,
            "gui_started": False,
            "video_created": False,
            "same_conditions_rerun_or_retune_allowed": False,
            "next_requires_user_decision_on_adaptive_grip_force": True,
            "counts_as_step30_machine_learning_contribution": False,
        },
        "files": rows,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V9_RESULT_MANIFEST: WRITTEN ({len(rows)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
