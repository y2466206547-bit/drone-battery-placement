#!/usr/bin/env python3
"""Build the Step19.17-v8 frozen negative-result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v8_result_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v8 result manifest")
    files = [
        "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py",
        "steps/step_19_17_v8_neutral_grasp_bias_reliability.py",
        "tools/step_19_17_v7_entry_anchor_control.py",
        "tools/audit_step_19_17_v8_neutral_bias_isolation.py",
        "tools/build_step_19_17_v8_bias_pair_protocol.py",
        "tools/audit_step_19_17_v8_bias_pair_protocol.py",
        "tools/run_step_19_17_v8_bias_pair.py",
        "tools/analyze_step_19_17_v8_bias_pair.py",
        "tools/audit_step_19_17_v8_negative_conclusion.py",
        "tools/build_step_19_17_v8_result_manifest.py",
        "tools/audit_step_19_17_v8_result_manifest.py",
        "results/step_19_17_v8_neutral_bias_isolation_audit.json",
        "results/step_19_17_v8_bias_pair_definition.md",
        "results/step_19_17_v8_bias_pair_protocol.json",
        "results/step_19_17_v8_bias_pair_protocol_audit.json",
        "results/step_19_17_v8_bias_pair_execution_marker.json",
        "results/step_19_17_v8_bias_pair_matrix.json",
        "results/step_19_17_v8_bias_pair_analysis.json",
        "results/step_19_17_v8_negative_conclusion_audit.json",
        "results/step_19_17_v8_bias_pair_summary.md",
        "results/step_19_17_v7_probe_matrix.json",
        "results/step_30_9r2_confirmation_matrix.json",
        "README.md",
        "PROJECT_STATUS.md",
        "PAPER_LOGIC.md",
        "RESEARCH_ROADMAP.md",
        "steps/README.md",
        "STEP_30_LOG.md",
    ]
    files += sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "results/step_19_17_v8_bias_pair_raw").glob("*/console.log")
    )
    if len(files) != len(set(files)):
        raise RuntimeError("duplicate manifest path")
    rows = []
    for relative in files:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(relative)
        rows.append({"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size})
    payload = {
        "schema": "step_19_17_v8_result_manifest_v1",
        "date": "2026-08-26",
        "status": "complete_negative_neutral_combined_bias_not_adopted",
        "aggregate": {
            "isolation_audit": "15/15",
            "protocol_audit": "76/76",
            "completed_paired_runs": "6/6",
            "original_success": "1/3",
            "original_extract_reached": "3/3",
            "original_old_extraction_completed": "2/3",
            "neutral_success": "0/3",
            "neutral_extract_reached": "0/3",
            "neutral_contact_close_guide_crossing": "3/3",
            "preregistered_adoption_analysis": "7/16",
            "negative_conclusion_audit": "15/15",
        },
        "decision": {
            "neutral_combined_bias_adopted": False,
            "full_reliability_matrix_opened": False,
            "gui_started": False,
            "video_created": False,
            "same_conditions_rerun_or_retune_allowed": False,
            "next_requires_user_decision_on_factorized_y_roll_diagnostic": True,
            "counts_as_step30_machine_learning_contribution": False,
        },
        "files": rows,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V8_RESULT_MANIFEST: WRITTEN ({len(rows)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
