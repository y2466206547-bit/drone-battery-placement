#!/usr/bin/env python3
"""Build the immutable Step19.17-v5 result manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_19_17_v5_result_manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v5 result manifest")
    roles = {
        "results/step_19_17_v5_hysteresis_control_audit.json": "28/28 controlled state/sign and truth-isolation audit",
        "results/step_19_17_v5_definition.md": "v5 hypothesis and immutable safety boundary",
        "results/step_19_17_v5_development_protocol.json": "frozen fresh nine-run protocol",
        "results/step_19_17_v5_development_protocol_audit.json": "92/92 pre-execution audit",
        "results/step_19_17_v5_development_execution_marker.json": "one-opening execution marker",
        "results/step_19_17_v5_development_matrix.json": "immutable complete-negative nine-row matrix",
        "results/step_19_17_v5_development_analysis.json": "read-only 13/19 negative analysis",
        "results/step_19_17_v5_hysteresis_diagnosis.json": "10/10 post-result hysteresis diagnosis",
        "results/step_19_17_v5_summary.md": "human-readable complete-negative conclusion",
        "steps/step_19_17_v5_hysteretic_side_force_reliability.py": "non-adopted v5 candidate",
        "tools/step_19_17_v5_hysteresis_force_control.py": "pure stateful force decision logic",
        "tools/audit_step_19_17_v5_hysteresis_control.py": "controlled dual-sign logic auditor",
        "tools/build_step_19_17_v5_development_protocol.py": "protocol freezer",
        "tools/audit_step_19_17_v5_development_protocol.py": "protocol integrity auditor",
        "tools/run_step_19_17_v5_development_matrix.py": "resume-only-absent Isaac matrix runner",
        "tools/analyze_step_19_17_v5_development.py": "strict acceptance analyzer",
        "tools/analyze_step_19_17_v5_hysteresis_diagnosis.py": "read-only behavior diagnosis",
        "tools/build_step_19_17_v5_result_manifest.py": "result manifest builder",
        "README.md": "root current stop synchronization",
        "PROJECT_STATUS.md": "project status and next-session synchronization",
        "PAPER_LOGIC.md": "paper claim-boundary synchronization",
        "RESEARCH_ROADMAP.md": "research timeline synchronization",
        "steps/README.md": "code and result index synchronization",
        "STEP_30_LOG.md": "Step30 unified status synchronization",
        "results/step_19_17_development_matrix.json": "frozen v1 negative matrix",
        "results/step_19_17_v2_development_matrix.json": "frozen v2 negative matrix",
        "results/step_19_17_v3_development_matrix.json": "frozen v3 negative matrix",
        "results/step_19_17_v4_development_matrix.json": "frozen v4 negative matrix",
        "results/step_30_9r2_confirmation_matrix.json": "frozen R2 confirmation matrix",
    }
    files = []
    for relative, role in roles.items():
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(relative)
        files.append({"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size, "role": role})
    payload = {
        "schema": "step_19_17_v5_result_manifest_v1",
        "date": "2026-08-25",
        "status": "complete_negative_not_adopted",
        "classification": "stateful_hysteresis_delays_but_does_not_eliminate_side_force_cycles",
        "aggregate": {
            "hysteresis_control_audit": "28/28",
            "protocol_audit": "92/92",
            "planned_completed": "9/9",
            "current_baseline_success": "3/3",
            "candidate_success": "3/6",
            "candidate_valid_safe": "3/6",
            "candidate_unsafe": 3,
            "candidate_sidewall_contact_stop": 3,
            "candidate_controller_present": "6/6",
            "candidate_away_from_y_minus_rows": 0,
            "candidate_away_from_y_plus_rows": 6,
            "candidate_new_transport_margin_executed": "3/6",
            "analysis_gates": "13/19",
            "hysteresis_diagnosis": "10/10",
            "successful_candidate_max_slip_mm": 0.49,
            "candidate_observed_contact_max_abs_gap_mm": 0.16,
        },
        "decision": {
            "v5_adopted": False,
            "hysteresis_executed_all_candidates": True,
            "both_controlled_logic_signs_exercised": True,
            "both_physical_signs_exercised": False,
            "sign_reversal_supported": False,
            "safety_threshold_relaxation_supported": False,
            "same_matrix_retune_or_rerun_allowed": False,
            "v6_requires_command_displacement_force_trace_before_matrix": True,
            "step30_status_changed": False,
            "video_created": False,
            "gui_started": False,
        },
        "files": files,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V5_RESULT_MANIFEST: WRITTEN ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
