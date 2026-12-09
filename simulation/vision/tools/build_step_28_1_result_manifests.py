#!/usr/bin/env python3
"""Build the synchronized Step-28 diagnostic, candidate, and protocol manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "PROJECT_STATUS.md",
    "PAPER_LOGIC.md",
    "RESEARCH_ROADMAP.md",
    "steps/README.md",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(relative: str) -> dict[str, str]:
    path = ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": relative, "sha256": sha256(path)}


def tree_record(relative: str) -> dict[str, Any]:
    root = ROOT / relative
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "path": relative,
        "sha256": digest.hexdigest(),
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
    }


def write(relative: str, value: dict[str, Any]) -> None:
    (ROOT / relative).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    v1 = json.loads(
        (ROOT / (
            "results/development_archive/step_28_1_protocol_v1_unsafe_no_old_visual_control/"
            "preflight_supported_001_validation.json"
        )).read_text(encoding="utf-8")
    )
    v2 = json.loads(
        (ROOT / (
            "results/development_archive/step_28_1_protocol_v2_safe_pair_preflight/"
            "validation.json"
        )).read_text(encoding="utf-8")
    )
    preflight = json.loads(
        (ROOT / (
            "results/development_archive/step_28_2_safe_datum_candidate_preflight/"
            "validation.json"
        )).read_text(encoding="utf-8")
    )
    replay = json.loads(
        (ROOT / (
            "results/development_archive/step_28_2_safe_datum_candidate_preflight/"
            "historical_step_27_replay.json"
        )).read_text(encoding="utf-8")
    )
    protocol = json.loads(
        (ROOT / "results/step_28_3_fresh_confirmation_protocol.json").read_text(
            encoding="utf-8"
        )
    )
    protocol_audit = json.loads(
        (ROOT / "results/step_28_3_fresh_confirmation_protocol_audit.json").read_text(
            encoding="utf-8"
        )
    )
    step_28_5_protocol = json.loads(
        (ROOT / "results/step_28_5_fresh_confirmation_protocol.json").read_text(
            encoding="utf-8"
        )
    )
    step_28_5_protocol_audit = json.loads(
        (
            ROOT / "results/step_28_5_fresh_confirmation_protocol_audit.json"
        ).read_text(encoding="utf-8")
    )
    attribution = json.loads(
        (ROOT / "results/step_28_4_failure_attribution.json").read_text(
            encoding="utf-8"
        )
    )
    step_28_4_development = json.loads(
        (ROOT / "results/step_28_4_candidate_development_validation.json").read_text(
            encoding="utf-8"
        )
    )
    step_28_4_wider_v3 = json.loads(
        (ROOT / "results/step_28_4_wider_candidate_development_validation_v3.json").read_text(encoding="utf-8")
    )
    step_28_4_revised_v5 = json.loads(
        (ROOT / "results/step_28_4_revised_wider_development_validation_v5.json").read_text(encoding="utf-8")
    )
    step_28_4_terminal_replay = json.loads(
        (ROOT / "results/step_28_4_terminal_anchor_replay.json").read_text(
            encoding="utf-8"
        )
    )
    step_28_4_terminal_development = json.loads(
        (
            ROOT
            / "results/step_28_4_terminal_anchor_development_validation.json"
        ).read_text(encoding="utf-8")
    )
    step_28_4_terminal_wider = json.loads(
        (
            ROOT
            / "results/step_28_4_terminal_anchor_wider_adoption_validation.json"
        ).read_text(encoding="utf-8")
    )
    step_28_4_fallback_regression = json.loads(
        (
            ROOT
            / "results/step_28_4_terminal_anchor_fallback_regression_validation.json"
        ).read_text(encoding="utf-8")
    )
    step_28_4_adoption = json.loads(
        (
            ROOT / "results/step_28_4_terminal_anchor_adoption_evidence.json"
        ).read_text(encoding="utf-8")
    )
    if (
        v1.get("accepted") is not False
        or v2.get("accepted") is not False
        or preflight.get("accepted_for_fresh_confirmation_design") is not True
        or replay.get("accepted_for_fresh_confirmation_design") is not True
    ):
        raise AssertionError("Step-28 diagnostic/candidate evidence differs")
    candidate = ROOT / "steps/experiments/step_28_2_safe_bay_datum_arbitration_candidate.py"
    confirmation_baseline = (
        ROOT / "steps/experiments/step_28_3_fresh_confirmation_baseline.py"
    )
    if candidate.read_bytes() != confirmation_baseline.read_bytes():
        raise AssertionError("Step-28.2/28.3 historical source locks differ")
    adopted = ROOT / "steps/experiments/step_28_4_terminal_anchor_adopted.py"
    candidate_v6 = ROOT / "steps/experiments/step_28_4_reliability_candidate_v6.py"
    step_28_5_baseline = ROOT / "steps/experiments/step_28_5_fresh_confirmation_baseline.py"
    step_28_6_candidate = ROOT / "steps/experiments/step_28_6_late_view_preentry_fusion_candidate.py"
    step_28_6_adopted_source = ROOT / "steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"
    step_28_8_candidate_source = ROOT / "steps/experiments/step_28_8_quality_residual_preentry_candidate.py"
    if not (
        adopted.read_bytes() == candidate_v6.read_bytes() == step_28_5_baseline.read_bytes()
        and step_28_6_candidate.read_bytes() == step_28_6_adopted_source.read_bytes()
        and (ROOT / "steps/experiments/step_28_8_quality_residual_preentry_adopted.py").read_bytes() == step_28_8_candidate_source.read_bytes()
    ):
        raise AssertionError("Historical adopted locks or current Step-28.8 candidate differs")
    if (
        protocol.get("schema") != "step_28_3_fresh_paired_confirmation_protocol_v1"
        or protocol.get("sampling_contract", {}).get("sampling_seed") != 283001
        or protocol.get("sampling_contract", {}).get("planned_run_count") != 128
        or protocol_audit.get("accepted") is not True
        or protocol_audit.get("check_count") != 92
        or protocol_audit.get("expanded_command_sha256")
        != "2409e08d335f607c5ef506bcaa2ae4566c10c54e50de6ed9d38646ed8787c02c"
        or step_28_5_protocol.get("schema")
        != "step_28_5_fresh_paired_confirmation_protocol_v1"
        or step_28_5_protocol.get("sampling_contract", {}).get("sampling_seed")
        != 285001
        or step_28_5_protocol.get("sampling_contract", {}).get(
            "planned_run_count"
        )
        != 128
        or step_28_5_protocol_audit.get("accepted") is not True
        or step_28_5_protocol_audit.get("check_count") != 105
        or step_28_5_protocol_audit.get("expanded_command_sha256")
        != "3fc3d30cc6f511334329357044cef0646af7c60ce2af79009ec5f0cb3121184f"
        or attribution.get("schema") != "step_28_4_failure_attribution_v1"
        or attribution.get("candidate_supported_failure_count") != 7
        or not all(attribution.get("assertions", {}).values())
        or step_28_4_development.get("schema")
        != "step_28_4_candidate_development_validation_v1"
        or step_28_4_development.get("complete") is not True
        or step_28_4_development.get("accepted") is not True
        or step_28_4_development.get("statistics", {}).get("completed_run_count") != 4
        or step_28_4_development.get("statistics", {}).get("supported_success_count") != 2
        or step_28_4_development.get("statistics", {}).get(
            "fault_precontact_rejection_count"
        )
        != 2
        or len(step_28_4_wider_v3.get("runs", [])) != 8
        or sum(row.get("result") == "SUCCESS" for row in step_28_4_wider_v3["runs"]) != 7
        or "pre-contact control gate" not in step_28_4_wider_v3["runs"][-1].get("result", "")
        or len(step_28_4_revised_v5.get("runs", [])) != 7
        or sum(row.get("result") == "SUCCESS" for row in step_28_4_revised_v5["runs"]) != 6
        or "pre-contact control gate" not in step_28_4_revised_v5["runs"][-1].get("result", "")
        or step_28_4_terminal_replay.get("case_count") != 19
        or step_28_4_terminal_replay.get(
            "accepted_for_fresh_targeted_development"
        )
        is not True
        or step_28_4_terminal_replay.get("statistics", {}).get(
            "known_false_rejections_recovered"
        )
        != 2
        or step_28_4_terminal_replay.get("statistics", {}).get(
            "known_calibration_faults_retained"
        )
        != 2
        or step_28_4_terminal_development.get("complete") is not True
        or step_28_4_terminal_development.get(
            "accepted_for_wider_adoption_development"
        )
        is not True
        or step_28_4_terminal_development.get("statistics", {}).get(
            "completed_run_count"
        )
        != 12
        or step_28_4_terminal_development.get("statistics", {}).get(
            "supported_success_count"
        )
        != 8
        or step_28_4_terminal_development.get("statistics", {}).get(
            "fault_precontact_rejection_count"
        )
        != 4
        or step_28_4_terminal_development.get("accepted_for_candidate_adoption")
        is not False
        or step_28_4_terminal_development.get("candidate_adopted") is not False
        or step_28_4_terminal_wider.get("complete") is not True
        or step_28_4_terminal_wider.get("accepted_for_candidate_adoption") is not True
        or step_28_4_terminal_wider.get("statistics", {}).get("completed_run_count")
        != 20
        or step_28_4_terminal_wider.get("statistics", {}).get(
            "supported_success_count"
        )
        != 12
        or step_28_4_terminal_wider.get("statistics", {}).get(
            "fault_precontact_rejection_count"
        )
        != 8
        or step_28_4_fallback_regression.get("result") != "SUCCESS"
        or step_28_4_fallback_regression.get("accepted") is not False
        or step_28_4_fallback_regression.get("terminal_anchor_evidence", {}).get(
            "quality_anchor_source"
        )
        != "terminal_pregrasp"
        or step_28_4_adoption.get("accepted_for_candidate_adoption") is not True
        or not all(step_28_4_adoption.get("gates", {}).values())
    ):
        raise AssertionError("Step-28.3/28.4 frozen evidence differs")
    if (ROOT / "results/step_28_statistical_formal_raw").exists() or (
        ROOT / "results/step_28_statistical_validation.json"
    ).exists():
        raise AssertionError("A formal Step-28 matrix was opened before fresh confirmation")

    formal_validation = ROOT / "results/step_28_3_fresh_confirmation_validation.json"
    formal_opened = formal_validation.is_file()
    formal_summary = (
        json.loads(formal_validation.read_text(encoding="utf-8"))
        if formal_opened
        else None
    )
    formal_statistics = (
        formal_summary.get("statistics", {}) if formal_summary is not None else {}
    )
    formal_complete = bool(
        formal_summary is not None
        and formal_summary.get("complete") is True
        and formal_statistics.get("completed_run_count") == 128
    )
    formal_accepted = bool(
        formal_complete and formal_summary.get("accepted") is True
    )
    step_28_5_validation = (
        ROOT / "results/step_28_5_fresh_confirmation_validation.json"
    )
    step_28_5_opened = step_28_5_validation.is_file()
    step_28_5_summary = (
        json.loads(step_28_5_validation.read_text(encoding="utf-8"))
        if step_28_5_opened
        else None
    )
    step_28_5_statistics = (
        step_28_5_summary.get("statistics", {})
        if step_28_5_summary is not None
        else {}
    )
    step_28_5_complete = bool(
        step_28_5_summary is not None
        and step_28_5_summary.get("complete") is True
        and step_28_5_statistics.get("completed_run_count") == 128
    )
    step_28_5_accepted = bool(
        step_28_5_complete and step_28_5_summary.get("accepted") is True
    )
    step_28_6_validation_path = ROOT / "results/step_28_6_late_view_fusion_development_validation.json"
    step_28_6_summary = (
        json.loads(step_28_6_validation_path.read_text(encoding="utf-8"))
        if step_28_6_validation_path.is_file()
        else {}
    )
    step_28_6_statistics = step_28_6_summary.get("statistics", {})
    step_28_6_targeted_complete = bool(
        step_28_6_summary.get("complete") is True
        and step_28_6_statistics.get("completed_run_count") == 8
    )
    step_28_6_targeted_accepted = bool(
        step_28_6_targeted_complete
        and step_28_6_summary.get("accepted_for_wider_development") is True
    )
    step_28_6_wider_validation_path = (
        ROOT / "results/step_28_6_late_view_fusion_wider_adoption_validation.json"
    )
    step_28_6_wider = json.loads(
        step_28_6_wider_validation_path.read_text(encoding="utf-8")
    )
    step_28_6_wider_statistics = step_28_6_wider.get("statistics", {})
    step_28_6_wider_accepted = bool(
        step_28_6_wider.get("complete") is True
        and step_28_6_wider.get("accepted_for_candidate_adoption") is True
        and step_28_6_wider_statistics.get("completed_run_count") == 20
        and all(step_28_6_wider.get("acceptance_gates", {}).values())
    )
    step_28_6_adoption = json.loads(
        (
            ROOT / "results/step_28_6_late_view_fusion_adoption_evidence.json"
        ).read_text(encoding="utf-8")
    )
    step_28_6_adopted = bool(
        step_28_6_wider_accepted
        and step_28_6_adoption.get("candidate_adopted") is True
        and step_28_6_adoption.get("step_28_6_complete") is True
    )
    step_28_7_protocol_path = ROOT / "results/step_28_7_fresh_confirmation_protocol.json"
    step_28_7_protocol = json.loads(step_28_7_protocol_path.read_text(encoding="utf-8"))
    step_28_7_audit = json.loads(
        (ROOT / "results/step_28_7_fresh_confirmation_protocol_audit.json").read_text(
            encoding="utf-8"
        )
    )
    step_28_7_validation_path = ROOT / "results/step_28_7_fresh_confirmation_validation.json"
    step_28_7_validation = json.loads(
        step_28_7_validation_path.read_text(encoding="utf-8")
    )
    step_28_7_statistics = step_28_7_validation.get("statistics", {})
    step_28_7_complete = bool(
        step_28_7_validation.get("complete") is True
        and step_28_7_statistics.get("completed_run_count") == 128
    )
    step_28_8_shadow = json.loads(
        (ROOT / "results/step_28_8_quality_residual_shadow_evaluation.json").read_text(encoding="utf-8")
    )
    step_28_8_protocol_path = ROOT / "results/step_28_8_quality_residual_development_protocol.json"
    step_28_8_protocol = json.loads(step_28_8_protocol_path.read_text(encoding="utf-8"))
    step_28_8_audit = json.loads(
        (ROOT / "results/step_28_8_quality_residual_development_protocol_audit.json").read_text(encoding="utf-8")
    )
    step_28_8_validation = json.loads(
        (ROOT / "results/step_28_8_quality_residual_development_validation.json").read_text(encoding="utf-8")
    )
    step_28_8_statistics = step_28_8_validation.get("statistics", {})
    step_28_8_targeted_accepted = bool(
        step_28_8_validation.get("complete") is True
        and step_28_8_validation.get("accepted_for_wider_development") is True
        and step_28_8_statistics.get("completed_run_count") == 12
        and all(step_28_8_validation.get("acceptance_gates", {}).values())
    )
    step_28_8_wider_protocol_path = (
        ROOT / "results/step_28_8_quality_residual_wider_adoption_protocol.json"
    )
    step_28_8_wider_protocol = json.loads(
        step_28_8_wider_protocol_path.read_text(encoding="utf-8")
    )
    step_28_8_wider_audit = json.loads(
        (
            ROOT
            / "results/step_28_8_quality_residual_wider_adoption_protocol_audit.json"
        ).read_text(encoding="utf-8")
    )
    step_28_8_wider_validation = json.loads(
        (
            ROOT / "results/step_28_8_quality_residual_wider_adoption_validation.json"
        ).read_text(encoding="utf-8")
    )
    step_28_8_wider_statistics = step_28_8_wider_validation.get("statistics", {})
    step_28_8_wider_accepted = bool(
        step_28_8_wider_validation.get("complete") is True
        and step_28_8_wider_validation.get("accepted_for_candidate_adoption") is True
        and step_28_8_wider_statistics.get("completed_run_count") == 32
        and all(step_28_8_wider_validation.get("acceptance_gates", {}).values())
    )
    step_28_8_adoption = json.loads(
        (
            ROOT / "results/step_28_8_quality_residual_adoption_evidence.json"
        ).read_text(encoding="utf-8")
    )
    step_28_8_adopted = bool(
        step_28_8_targeted_accepted
        and step_28_8_wider_accepted
        and step_28_8_adoption.get("candidate_adopted") is True
        and step_28_8_adoption.get("step_28_8_complete") is True
        and all(step_28_8_adoption.get("gates", {}).values())
    )
    step_28_9_protocol_path = ROOT / "results/step_28_9_fresh_confirmation_protocol.json"
    step_28_9_protocol = json.loads(step_28_9_protocol_path.read_text(encoding="utf-8"))
    step_28_9_audit = json.loads(
        (ROOT / "results/step_28_9_fresh_confirmation_protocol_audit.json").read_text(encoding="utf-8")
    )
    step_28_9_protocol_frozen = bool(
        step_28_9_audit.get("accepted") is True
        and step_28_9_audit.get("protocol_sha256") == sha256(step_28_9_protocol_path)
        and step_28_9_protocol.get("sampling_contract", {}).get("planned_run_count") == 128
    )
    step_28_9_validation_path = ROOT / "results/step_28_9_fresh_confirmation_validation.json"
    step_28_9_validation = json.loads(step_28_9_validation_path.read_text(encoding="utf-8"))
    step_28_9_statistics = step_28_9_validation.get("statistics", {})
    step_28_9_complete = bool(
        step_28_9_validation.get("complete") is True
        and step_28_9_statistics.get("completed_run_count") == 128
    )
    formal_candidate_run_count = (
        sum(
            row.get("condition_class") == "supported_joint"
            and row.get("arm_id") == "safe_bay_datum_candidate"
            for row in formal_summary.get("runs", [])
        )
        if formal_summary is not None
        else 0
    )
    formal_candidate_maximum_possible_success_count = (
        int(formal_statistics.get("candidate_success_count", 0))
        + 48
        - formal_candidate_run_count
    )
    formal_candidate_success_gate_mathematically_unreachable = (
        formal_opened and formal_candidate_maximum_possible_success_count < 45
    )
    wider_evidence = {
        "step_28_4_wider_progress_summary": record("results/step_28_4_wider_development_progress_summary.md"),
        "step_28_4_dense_consensus_v2": record("tools/step_28_4_wrist_old_battery_dense_consensus_v2.py"),
        "step_28_4_current_candidate_v5": record("steps/experiments/step_28_4_reliability_candidate_v5.py"),
        "step_28_4_full_candidate_v4": record("steps/experiments/step_28_4_reliability_candidate_v4.py"),
        "step_28_4_wrapper_candidate_v2": record("steps/experiments/step_28_4_reliability_candidate_v2.py"),
        "step_28_4_wrapper_candidate_v3": record("steps/experiments/step_28_4_reliability_candidate_v3.py"),
        "step_28_4_wider_protocol_v3": record("results/step_28_4_wider_candidate_development_protocol_v3.json"),
        "step_28_4_wider_protocol_audit_v3": record("results/step_28_4_wider_candidate_development_protocol_audit_v3.json"),
        "step_28_4_wider_validation_v3": record("results/step_28_4_wider_candidate_development_validation_v3.json"),
        "step_28_4_wider_raw_v3": tree_record("results/development_archive/step_28_4_wider_candidate_development_v3_raw"),
        "step_28_4_revised_protocol_v5": record("results/step_28_4_revised_wider_development_protocol_v5.json"),
        "step_28_4_revised_protocol_audit_v5": record("results/step_28_4_revised_wider_development_protocol_audit_v5.json"),
        "step_28_4_revised_validation_v5": record("results/step_28_4_revised_wider_development_validation_v5.json"),
        "step_28_4_revised_raw_v5": tree_record("results/development_archive/step_28_4_revised_wider_development_v5_raw"),
        "step_28_4_import_failure_validation": record("results/step_28_4_revised_wider_development_validation.json"),
        "step_28_4_duplicate_torch_validation": record("results/step_28_4_revised_wider_development_validation_v2.json"),
        "step_28_4_force_band_evaluator_rejection": record("results/step_28_4_revised_wider_development_validation_v4.json"),
        "step_28_4_revised_protocol_v3_failed_audit": record("results/step_28_4_revised_wider_development_protocol_v3_failed_audit.json"),
        "step_28_4_wider_protocol_v1_failed_audit": record("results/step_28_4_wider_candidate_development_protocol_v1_failed_audit.json"),
        "step_28_4_wider_protocol_v2_failed_audit": record("results/step_28_4_wider_candidate_development_protocol_v2_failed_audit.json"),
        "step_28_4_terminal_anchor_summary": record("results/step_28_4_terminal_anchor_development_summary.md"),
        "step_28_4_terminal_anchor_localizer": record("tools/step_28_4_wrist_old_battery_terminal_anchor_consensus.py"),
        "step_28_4_terminal_anchor_replay_tool": record("tools/evaluate_step_28_4_terminal_anchor_replay.py"),
        "step_28_4_terminal_anchor_replay": record("results/step_28_4_terminal_anchor_replay.json"),
        "step_28_4_terminal_anchor_candidate_v6": record("steps/experiments/step_28_4_reliability_candidate_v6.py"),
        "step_28_4_terminal_anchor_protocol": record("results/step_28_4_terminal_anchor_development_protocol.json"),
        "step_28_4_terminal_anchor_protocol_audit": record("results/step_28_4_terminal_anchor_development_protocol_audit.json"),
        "step_28_4_terminal_anchor_protocol_v1_failed_audit": record("results/step_28_4_terminal_anchor_development_protocol_v1_failed_audit.json"),
        "step_28_4_terminal_anchor_validation": record("results/step_28_4_terminal_anchor_development_validation.json"),
        "step_28_4_terminal_anchor_raw": tree_record("results/development_archive/step_28_4_terminal_anchor_development_raw"),
        "step_28_4_terminal_anchor_protocol_builder": record("tools/build_step_28_4_terminal_anchor_development_protocol.py"),
        "step_28_4_terminal_anchor_protocol_auditor": record("tools/audit_step_28_4_terminal_anchor_development_protocol.py"),
        "step_28_4_terminal_anchor_runner": record("tools/run_step_28_4_terminal_anchor_development.py"),
        "step_28_4_closeout_summary": record("results/step_28_4_closeout_summary.md"),
        "step_28_4_adopted_source_lock": record("steps/experiments/step_28_4_terminal_anchor_adopted.py"),
        "step_28_4_wider_adoption_protocol": record("results/step_28_4_terminal_anchor_wider_adoption_protocol.json"),
        "step_28_4_wider_adoption_protocol_audit": record("results/step_28_4_terminal_anchor_wider_adoption_protocol_audit.json"),
        "step_28_4_wider_adoption_validation": record("results/step_28_4_terminal_anchor_wider_adoption_validation.json"),
        "step_28_4_wider_adoption_raw": tree_record("results/development_archive/step_28_4_terminal_anchor_wider_adoption_raw"),
        "step_28_4_wider_adoption_protocol_builder": record("tools/build_step_28_4_terminal_anchor_wider_adoption_protocol.py"),
        "step_28_4_wider_adoption_protocol_auditor": record("tools/audit_step_28_4_terminal_anchor_wider_adoption_protocol.py"),
        "step_28_4_wider_adoption_runner": record("tools/run_step_28_4_terminal_anchor_wider_adoption.py"),
        "step_28_4_fallback_regression_protocol": record("results/step_28_4_terminal_anchor_fallback_regression_protocol.json"),
        "step_28_4_fallback_regression_protocol_audit": record("results/step_28_4_terminal_anchor_fallback_regression_protocol_audit.json"),
        "step_28_4_fallback_regression_validation": record("results/step_28_4_terminal_anchor_fallback_regression_validation.json"),
        "step_28_4_fallback_regression_raw": tree_record("results/development_archive/step_28_4_terminal_anchor_fallback_regression_raw"),
        "step_28_4_fallback_regression_protocol_builder": record("tools/build_step_28_4_terminal_anchor_fallback_regression_protocol.py"),
        "step_28_4_fallback_regression_protocol_auditor": record("tools/audit_step_28_4_terminal_anchor_fallback_regression_protocol.py"),
        "step_28_4_fallback_regression_runner": record("tools/run_step_28_4_terminal_anchor_fallback_regression.py"),
        "step_28_4_adoption_evidence": record("results/step_28_4_terminal_anchor_adoption_evidence.json"),
        "step_28_4_adoption_evaluator": record("tools/evaluate_step_28_4_terminal_anchor_adoption_evidence.py"),
        "step_28_5_confirmation_source_lock": record("steps/experiments/step_28_5_fresh_confirmation_baseline.py"),
        "step_28_5_protocol": record("results/step_28_5_fresh_confirmation_protocol.json"),
        "step_28_5_protocol_audit": record("results/step_28_5_fresh_confirmation_protocol_audit.json"),
        "step_28_5_protocol_summary": record("results/step_28_5_fresh_confirmation_protocol_summary.md"),
        "step_28_5_progress_summary": record("results/step_28_5_fresh_confirmation_progress_summary.md"),
        "step_28_5_closeout_summary": record("results/step_28_5_fresh_confirmation_closeout_summary.md"),
        "step_28_5_tail_failure_attribution": record("results/step_28_5_tail_failure_attribution.json"),
        "step_28_5_tail_failure_analyzer": record("tools/analyze_step_28_5_tail_failure.py"),
        "step_28_5_protocol_builder": record("tools/build_step_28_5_fresh_confirmation_protocol.py"),
        "step_28_5_protocol_auditor": record("tools/audit_step_28_5_fresh_confirmation_protocol.py"),
        "step_28_5_runner": record("tools/run_step_28_5_fresh_confirmation_matrix.py"),
        "step_28_6_candidate": record("steps/experiments/step_28_6_late_view_preentry_fusion_candidate.py"),
        "step_28_6_adopted": record("steps/experiments/step_28_6_late_view_preentry_fusion_adopted.py"),
        "step_28_6_shadow_evaluation": record("results/step_28_6_late_view_fusion_shadow_evaluation.json"),
        "step_28_6_shadow_evaluator": record("tools/evaluate_step_28_6_late_view_fusion_shadow.py"),
        "step_28_6_development_protocol": record("results/step_28_6_late_view_fusion_development_protocol.json"),
        "step_28_6_development_protocol_audit": record("results/step_28_6_late_view_fusion_development_protocol_audit.json"),
        "step_28_6_development_summary": record("results/step_28_6_late_view_fusion_development_summary.md"),
        "step_28_6_protocol_builder": record("tools/build_step_28_6_late_view_fusion_development_protocol.py"),
        "step_28_6_protocol_auditor": record("tools/audit_step_28_6_late_view_fusion_development_protocol.py"),
        "step_28_6_runner": record("tools/run_step_28_6_late_view_fusion_development.py"),
        "step_28_6_wider_protocol": record("results/step_28_6_late_view_fusion_wider_adoption_protocol.json"),
        "step_28_6_wider_protocol_audit": record("results/step_28_6_late_view_fusion_wider_adoption_protocol_audit.json"),
        "step_28_6_wider_protocol_builder": record("tools/build_step_28_6_late_view_fusion_wider_adoption_protocol.py"),
        "step_28_6_wider_protocol_auditor": record("tools/audit_step_28_6_late_view_fusion_wider_adoption_protocol.py"),
        "step_28_6_wider_runner": record("tools/run_step_28_6_late_view_fusion_wider_adoption.py"),
        "step_28_6_wider_validation": record("results/step_28_6_late_view_fusion_wider_adoption_validation.json"),
        "step_28_6_adoption_evidence": record("results/step_28_6_late_view_fusion_adoption_evidence.json"),
        "step_28_6_adoption_evaluator": record("tools/evaluate_step_28_6_late_view_fusion_adoption.py"),
        "step_28_7_confirmation_source_lock": record("steps/experiments/step_28_7_fresh_confirmation_baseline.py"),
        "step_28_7_protocol": record("results/step_28_7_fresh_confirmation_protocol.json"),
        "step_28_7_protocol_audit": record("results/step_28_7_fresh_confirmation_protocol_audit.json"),
        "step_28_7_protocol_summary": record("results/step_28_7_fresh_confirmation_protocol_summary.md"),
        "step_28_7_protocol_builder": record("tools/build_step_28_7_fresh_confirmation_protocol.py"),
        "step_28_7_protocol_auditor": record("tools/audit_step_28_7_fresh_confirmation_protocol.py"),
        "step_28_7_runner": record("tools/run_step_28_7_fresh_confirmation_matrix.py"),
        "step_28_7_validation": record("results/step_28_7_fresh_confirmation_validation.json"),
        "step_28_7_closeout_summary": record("results/step_28_7_fresh_confirmation_closeout_summary.md"),
        "step_28_7_attribution": record("results/step_28_7_fresh_confirmation_attribution.json"),
        "step_28_7_attribution_analyzer": record("tools/analyze_step_28_7_fresh_confirmation_result.py"),
        "step_28_8_candidate": record("steps/experiments/step_28_8_quality_residual_preentry_candidate.py"),
        "step_28_8_model": record("results/step_28_8_quality_residual_model.json"),
        "step_28_8_shadow_evaluation": record("results/step_28_8_quality_residual_shadow_evaluation.json"),
        "step_28_8_shadow_evaluator": record("tools/evaluate_step_28_8_quality_residual_shadow.py"),
        "step_28_8_protocol": record("results/step_28_8_quality_residual_development_protocol.json"),
        "step_28_8_protocol_audit": record("results/step_28_8_quality_residual_development_protocol_audit.json"),
        "step_28_8_protocol_builder": record("tools/build_step_28_8_quality_residual_development_protocol.py"),
        "step_28_8_protocol_auditor": record("tools/audit_step_28_8_quality_residual_development_protocol.py"),
        "step_28_8_runner": record("tools/run_step_28_8_quality_residual_development.py"),
        "step_28_8_validation": record("results/step_28_8_quality_residual_development_validation.json"),
        "step_28_8_summary": record("results/step_28_8_quality_residual_development_summary.md"),
        "step_28_8_adopted": record("steps/experiments/step_28_8_quality_residual_preentry_adopted.py"),
        "step_28_8_wider_protocol": record("results/step_28_8_quality_residual_wider_adoption_protocol.json"),
        "step_28_8_wider_protocol_audit": record("results/step_28_8_quality_residual_wider_adoption_protocol_audit.json"),
        "step_28_8_wider_protocol_builder": record("tools/build_step_28_8_quality_residual_wider_adoption_protocol.py"),
        "step_28_8_wider_protocol_auditor": record("tools/audit_step_28_8_quality_residual_wider_adoption_protocol.py"),
        "step_28_8_wider_runner": record("tools/run_step_28_8_quality_residual_wider_adoption.py"),
        "step_28_8_wider_validation": record("results/step_28_8_quality_residual_wider_adoption_validation.json"),
        "step_28_8_adoption_evidence": record("results/step_28_8_quality_residual_adoption_evidence.json"),
        "step_28_8_adoption_evaluator": record("tools/evaluate_step_28_8_quality_residual_adoption.py"),
        "step_28_9_protocol": record("results/step_28_9_fresh_confirmation_protocol.json"),
        "step_28_9_protocol_audit": record("results/step_28_9_fresh_confirmation_protocol_audit.json"),
        "step_28_9_protocol_builder": record("tools/build_step_28_9_fresh_confirmation_protocol.py"),
        "step_28_9_protocol_auditor": record("tools/audit_step_28_9_fresh_confirmation_protocol.py"),
        "step_28_9_runner": record("tools/run_step_28_9_fresh_confirmation_matrix.py"),
        "step_28_9_validation": record("results/step_28_9_fresh_confirmation_validation.json"),
        "step_28_9_attribution": record("results/step_28_9_fresh_confirmation_attribution.json"),
        "step_28_9_attribution_analyzer": record("tools/analyze_step_28_9_fresh_confirmation_result.py"),
        "step_28_9_closeout_summary": record("results/step_28_9_fresh_confirmation_closeout_summary.md"),
    }
    definition = {
        "schema": "step_28_definition_manifest_v17",
        "date": "2026-08-13",
        "status": (
            "complete_formal_accepted"
            if step_28_5_accepted
            else "complete_mixed_confirmation_result"
            if step_28_9_complete
            else "in_progress_after_28_9_protocol_freeze"
            if step_28_9_protocol_frozen
            else "in_progress_after_28_8_adoption"
            if step_28_8_adopted
            else "in_progress_after_28_8_targeted_development_pass"
            if step_28_8_targeted_accepted
            else "in_progress_after_28_7_formal_negative"
            if step_28_7_complete
            else "in_progress_after_28_7_protocol_freeze"
            if step_28_6_adopted
            else "in_progress_after_28_6_wider_protocol_freeze"
            if step_28_6_targeted_accepted
            else "in_progress_after_28_6_protocol_freeze"
            if step_28_5_complete
            else "in_progress_during_28_5_formal_execution"
            if step_28_5_opened
            else "in_progress_after_28_5_protocol_freeze"
        ),
        "user_authorized_step_28": True,
        "step_28_1_preflight_diagnostic_complete": True,
        "step_28_2_safe_datum_candidate_complete": True,
        "step_28_3_fresh_confirmation_protocol_frozen": True,
        "step_28_3_formal_execution_complete": formal_complete,
        "step_28_4_failure_attribution_complete": True,
        "step_28_4_candidate_built": True,
        "step_28_4_candidate_development_matrix_complete": True,
        "step_28_4_candidate_development_matrix_accepted": True,
        "step_28_4_candidate_adopted": True,
        "step_28_4_complete": True,
        "step_28_5_fresh_confirmation_protocol_frozen": True,
        "step_28_5_protocol_audit_accepted": True,
        "step_28_5_protocol_audit_check_count": 105,
        "step_28_5_planned_run_count": 128,
        "step_28_5_formal_execution_opened": step_28_5_opened,
        "step_28_5_formal_execution_complete": step_28_5_complete,
        "step_28_5_completed_run_count": step_28_5_statistics.get(
            "completed_run_count", 0
        ),
        "step_28_5_unsafe_run_count": step_28_5_statistics.get(
            "unsafe_run_count", 0
        ),
        "step_28_6_shadow_complete": True,
        "step_28_6_shadow_eligible_for_gpu_development": True,
        "step_28_6_development_protocol_frozen": True,
        "step_28_6_development_protocol_audit_check_count": 20,
        "step_28_6_development_planned_run_count": 8,
        "step_28_6_targeted_development_complete": step_28_6_targeted_complete,
        "step_28_6_targeted_development_accepted": step_28_6_targeted_accepted,
        "step_28_6_targeted_completed_run_count": step_28_6_statistics.get("completed_run_count", 0),
        "step_28_6_wider_protocol_frozen": True,
        "step_28_6_wider_protocol_audit_check_count": 21,
        "step_28_6_wider_planned_run_count": 20,
        "step_28_6_wider_execution_complete": step_28_6_wider.get("complete") is True,
        "step_28_6_wider_execution_accepted": step_28_6_wider_accepted,
        "step_28_6_wider_completed_run_count": step_28_6_wider_statistics.get("completed_run_count", 0),
        "step_28_6_wider_supported_success_count": step_28_6_wider_statistics.get("supported_success_count", 0),
        "step_28_6_wider_fault_precontact_rejection_count": step_28_6_wider_statistics.get("fault_precontact_rejection_count", 0),
        "step_28_6_candidate_adopted": step_28_6_adopted,
        "step_28_6_complete": step_28_6_adopted,
        "step_28_7_protocol_frozen": True,
        "step_28_7_protocol_audit_accepted": step_28_7_audit.get("accepted") is True,
        "step_28_7_protocol_audit_check_count": step_28_7_audit.get("check_count"),
        "step_28_7_planned_run_count": step_28_7_protocol.get("sampling_contract", {}).get("planned_run_count"),
        "step_28_7_formal_execution_opened": step_28_7_validation_path.is_file(),
        "step_28_7_formal_execution_complete": step_28_7_complete,
        "step_28_7_formal_result_accepted": step_28_7_validation.get("accepted") is True,
        "step_28_7_completed_run_count": step_28_7_statistics.get("completed_run_count", 0),
        "step_28_7_unsafe_run_count": step_28_7_statistics.get("unsafe_run_count", 0),
        "step_28_8_shadow_complete": step_28_8_shadow.get("eligible_for_fresh_targeted_gpu_development") is True,
        "step_28_8_protocol_frozen": True,
        "step_28_8_protocol_audit_check_count": step_28_8_audit.get("check_count"),
        "step_28_8_planned_run_count": step_28_8_protocol.get("sampling_contract", {}).get("planned_run_count"),
        "step_28_8_targeted_development_complete": step_28_8_validation.get("complete") is True,
        "step_28_8_targeted_development_accepted": step_28_8_targeted_accepted,
        "step_28_8_targeted_completed_run_count": step_28_8_statistics.get("completed_run_count", 0),
        "step_28_8_wider_protocol_frozen": True,
        "step_28_8_wider_protocol_audit_check_count": step_28_8_wider_audit.get("check_count"),
        "step_28_8_wider_planned_run_count": step_28_8_wider_protocol.get("sampling_contract", {}).get("planned_run_count"),
        "step_28_8_wider_execution_complete": step_28_8_wider_validation.get("complete") is True,
        "step_28_8_wider_execution_accepted": step_28_8_wider_accepted,
        "step_28_8_wider_completed_run_count": step_28_8_wider_statistics.get("completed_run_count", 0),
        "step_28_8_wider_candidate_supported_success_count": step_28_8_wider_statistics.get("candidate_supported_success_count", 0),
        "step_28_8_wider_control_supported_success_count": step_28_8_wider_statistics.get("control_supported_success_count", 0),
        "step_28_8_wider_fault_precontact_rejection_count": step_28_8_wider_statistics.get("fault_precontact_rejection_count", 0),
        "step_28_8_candidate_adopted": step_28_8_adopted,
        "step_28_8_complete": step_28_8_adopted,
        "step_28_9_protocol_frozen": step_28_9_protocol_frozen,
        "step_28_9_protocol_audit_check_count": step_28_9_audit.get("check_count"),
        "step_28_9_planned_run_count": step_28_9_protocol.get("sampling_contract", {}).get("planned_run_count"),
        "step_28_9_formal_execution_opened": step_28_9_validation_path.is_file(),
        "step_28_9_formal_execution_complete": step_28_9_complete,
        "step_28_9_formal_result_accepted": step_28_9_validation.get("accepted") is True,
        "step_28_9_completed_run_count": step_28_9_statistics.get("completed_run_count", 0),
        "step_28_9_unsafe_run_count": step_28_9_statistics.get("unsafe_run_count", 0),
        "step_28_9_passed_gate_count": sum(step_28_9_validation.get("acceptance_gates", {}).values()),
        "step_28_9_total_gate_count": len(step_28_9_validation.get("acceptance_gates", {})),
        "step_28_4_wider_negative_results_retained": True,
        "step_28_4_first_wider_supported_success_count": 7,
        "step_28_4_revised_wider_supported_success_count": 6,
        "step_28_4_current_candidate_adoption_eligible": True,
        "step_28_4_terminal_anchor_replay_complete": True,
        "step_28_4_terminal_anchor_replay_case_count": 19,
        "step_28_4_terminal_anchor_known_false_rejections_recovered": 2,
        "step_28_4_terminal_anchor_known_fault_rejections_retained": 2,
        "step_28_4_terminal_anchor_targeted_development_complete": True,
        "step_28_4_terminal_anchor_targeted_run_count": 12,
        "step_28_4_terminal_anchor_supported_success_count": 8,
        "step_28_4_terminal_anchor_fault_rejection_count": 4,
        "step_28_4_terminal_anchor_eligible_for_wider_development": True,
        "step_28_4_terminal_anchor_wider_adoption_complete": True,
        "step_28_4_terminal_anchor_wider_run_count": 20,
        "step_28_4_terminal_anchor_wider_supported_success_count": 12,
        "step_28_4_terminal_anchor_wider_fault_rejection_count": 8,
        "step_28_4_fallback_regression_mechanical_success": True,
        "step_28_4_fallback_regression_branch_triggered": False,
        "step_28_4_fallback_regression_retained_as_negative": True,
        "step_28_4_compositional_adoption_evidence_accepted": True,
        "step_28_3_formal_completed_run_count": formal_statistics.get(
            "completed_run_count", 0
        ),
        "step_28_3_candidate_success_gate_mathematically_unreachable": (
            formal_candidate_success_gate_mathematically_unreachable
        ),
        "step_28_complete": step_28_9_complete,
        "step_28_formal_result_accepted": step_28_9_validation.get("accepted") is True,
        "next_substep": (
            "define_step_29_before_execution"
            if step_28_9_complete
            else "execute_step_28_9_fresh_post_adoption_confirmation_matrix"
            if step_28_9_protocol_frozen
            else "freeze_step_28_8_fresh_post_adoption_confirmation_protocol"
            if step_28_8_adopted
            else "freeze_step_28_8_independent_wider_adoption_protocol"
            if step_28_8_targeted_accepted
            else "decide_step_28_closeout_or_new_tail_estimator_cycle"
            if step_28_7_complete
            else "execute_28.7_fresh_post_adoption_confirmation_matrix"
            if step_28_6_adopted
            else "execute_28.6_independent_wider_adoption_matrix"
            if step_28_6_targeted_accepted
            else "execute_28.6_fresh_gpu_targeted_development"
            if step_28_5_complete
            else "28.5_fresh_confirmation_matrix_execution"
            if step_28_5_opened
            else "28.5_fresh_confirmation_matrix_execution"
        ),
        "video_created": False,
        "hashes": {
            "definition": record("results/step_28_definition.md"),
            "step_27_controller_baseline": record(
                "steps/experiments/step_28_1_statistical_protocol_baseline.py"
            ),
            "current_controller": record("pick_place_ik.py"),
            "step_28_2_candidate": record(
                "steps/experiments/step_28_2_safe_bay_datum_arbitration_candidate.py"
            ),
            "step_28_3_confirmation_source_lock": record(
                "steps/experiments/step_28_3_fresh_confirmation_baseline.py"
            ),
            "step_28_3_protocol": record(
                "results/step_28_3_fresh_confirmation_protocol.json"
            ),
            "step_28_3_protocol_audit": record(
                "results/step_28_3_fresh_confirmation_protocol_audit.json"
            ),
            "step_28_3_protocol_summary": record(
                "results/step_28_3_fresh_confirmation_protocol_summary.md"
            ),
            "step_28_3_progress_summary": record(
                "results/step_28_3_fresh_confirmation_progress_summary.md"
            ),
            "step_28_4_failure_attribution": record(
                "results/step_28_4_failure_attribution.json"
            ),
            "step_28_4_failure_attribution_summary": record(
                "results/step_28_4_failure_attribution_summary.md"
            ),
            "step_28_4_failure_attribution_tool": record(
                "tools/analyze_step_28_4_failure_attribution.py"
            ),
            "step_28_4_candidate_source_lock": record(
                "steps/experiments/step_28_4_reliability_candidate.py"
            ),
            "step_28_4_dense_consensus_localizer": record(
                "tools/step_28_4_wrist_old_battery_dense_consensus.py"
            ),
            "step_28_4_candidate_development_protocol": record(
                "results/step_28_4_candidate_development_protocol.json"
            ),
            "step_28_4_candidate_development_validation": record(
                "results/step_28_4_candidate_development_validation.json"
            ),
            "step_28_4_candidate_development_summary": record(
                "results/step_28_4_candidate_development_summary.md"
            ),
            "step_28_4_candidate_development_protocol_builder": record(
                "tools/build_step_28_4_candidate_development_protocol.py"
            ),
            "step_28_4_candidate_development_runner": record(
                "tools/run_step_28_4_candidate_development.py"
            ),
            "step_28_4_candidate_development_raw_tree": tree_record(
                "results/development_archive/step_28_4_candidate_development_raw"
            ),
            "step_28_4_dense_reference_tree": tree_record(
                "results/development_archive/step_28_4_dense_reference_seed_284001"
            ),
            **wider_evidence,
            "step_28_3_infrastructure_archive": tree_record(
                "results/development_archive/step_28_3_infrastructure_attempt_01_sandbox_no_gpu"
            ),
            "step_27_closeout": record("results/step_27_closeout_manifest.json"),
        },
    }
    if step_28_5_opened:
        definition["hashes"]["step_28_5_validation"] = record(
            "results/step_28_5_fresh_confirmation_validation.json"
        )
        definition["hashes"]["step_28_5_raw_tree"] = tree_record(
            "results/step_28_5_fresh_confirmation_formal_raw"
        )
    if step_28_6_validation_path.is_file():
        definition["hashes"]["step_28_6_development_validation"] = record(
            "results/step_28_6_late_view_fusion_development_validation.json"
        )
        definition["hashes"]["step_28_6_development_raw_tree"] = tree_record(
            "results/development_archive/step_28_6_late_view_fusion_development_raw"
        )
    definition["hashes"]["step_28_6_wider_raw_tree"] = tree_record(
        "results/development_archive/step_28_6_late_view_fusion_wider_adoption_raw"
    )
    definition["hashes"]["step_28_7_formal_raw_tree"] = tree_record(
        "results/step_28_7_fresh_confirmation_formal_raw"
    )
    definition["hashes"]["step_28_7_infrastructure_archive"] = tree_record(
        "results/development_archive/step_28_7_infrastructure_attempt_01_sandbox_no_gpu"
    )
    definition["hashes"]["step_28_8_targeted_raw_tree"] = tree_record(
        "results/development_archive/step_28_8_quality_residual_development_raw"
    )
    definition["hashes"]["step_28_8_wider_raw_tree"] = tree_record(
        "results/development_archive/step_28_8_quality_residual_wider_adoption_raw"
    )
    definition["hashes"]["step_28_8_infrastructure_archive"] = tree_record(
        "results/development_archive/step_28_8_infrastructure_attempt_01_sandbox_no_gpu"
    )
    definition["hashes"]["step_28_9_formal_raw_tree"] = tree_record(
        "results/step_28_9_fresh_confirmation_formal_raw"
    )
    write("results/step_28_definition_manifest.json", definition)

    diagnostic = {
        "schema": "step_28_1_result_manifest_v2",
        "date": "2026-08-10",
        "status": "preflight_negative_results_retained",
        "step_28_1_diagnostic_complete": True,
        "formal_gpu_matrix_started": False,
        "statistical_result_available": False,
        "v1_accepted": False,
        "v1_negative_clearance_mm": -0.093,
        "v2_accepted": False,
        "v2_both_runs_safe_and_complete": True,
        "v2_full_visual_preentry_error_mm": 1.062,
        "v2_control_preentry_error_mm": 0.3463,
        "video_created": False,
        "evidence": {
            "definition_manifest": record("results/step_28_definition_manifest.json"),
            "summary": record("results/step_28_1_statistical_protocol_summary.md"),
            "baseline_source_lock": record(
                "steps/experiments/step_28_1_statistical_protocol_baseline.py"
            ),
            "v1_archive": tree_record(
                "results/development_archive/step_28_1_protocol_v1_unsafe_no_old_visual_control"
            ),
            "v2_archive": tree_record(
                "results/development_archive/step_28_1_protocol_v2_safe_pair_preflight"
            ),
            "historical_protocol_builder": record(
                "tools/build_step_28_1_statistical_protocol.py"
            ),
            "historical_runner": record("tools/run_step_28_paired_statistical_matrix.py"),
            "historical_auditor": record(
                "tools/audit_step_28_1_statistical_protocol.py"
            ),
        },
    }
    write("results/step_28_1_result_manifest.json", diagnostic)

    candidate_manifest = {
        "schema": "step_28_2_result_manifest_v2",
        "date": "2026-08-10",
        "status": (
            "formal_confirmation_complete_accepted"
            if formal_accepted
            else "formal_confirmation_complete_failed"
            if formal_complete
            else "accepted_for_fresh_confirmation_design"
        ),
        "accepted_for_fresh_confirmation_design": True,
        "fresh_confirmation_protocol_frozen": True,
        "fresh_confirmation_protocol_audit_check_count": 92,
        "fresh_confirmation_planned_run_count": 128,
        "step_28_5_confirmation_protocol_frozen": True,
        "step_28_5_protocol_audit_check_count": 105,
        "step_28_5_planned_run_count": 128,
        "step_28_5_formal_confirmation_opened": step_28_5_opened,
        "step_28_5_formal_confirmation_complete": step_28_5_complete,
        "step_28_5_formal_confirmation_accepted": step_28_5_accepted,
        "step_28_5_completed_run_count": step_28_5_statistics.get(
            "completed_run_count", 0
        ),
        "step_28_5_unsafe_run_count": step_28_5_statistics.get(
            "unsafe_run_count", 0
        ),
        "formal_confirmation_opened": formal_opened,
        "formal_confirmation_status": (
            formal_summary.get("status") if formal_summary is not None else "unopened"
        ),
        "formal_confirmation_complete": formal_complete,
        "formal_confirmation_accepted": formal_accepted,
        "formal_acceptance_gates": (
            formal_summary.get("acceptance_gates", {})
            if formal_summary is not None
            else {}
        ),
        "formal_completed_run_count": formal_statistics.get("completed_run_count", 0),
        "formal_unsafe_run_count": formal_statistics.get("unsafe_run_count", 0),
        "formal_candidate_success_count": formal_statistics.get(
            "candidate_success_count", 0
        ),
        "formal_control_success_count": formal_statistics.get("control_success_count", 0),
        "formal_comparable_pair_count": formal_statistics.get("comparable_pair_count", 0),
        "formal_candidate_success_wilson_95": formal_statistics.get(
            "candidate_success_wilson_95", []
        ),
        "formal_candidate_median_preentry_error_mm": formal_statistics.get(
            "candidate_median_preentry_error_mm", 0
        ),
        "formal_candidate_p95_preentry_error_mm": formal_statistics.get(
            "candidate_p95_preentry_error_mm", 0
        ),
        "formal_median_paired_preentry_improvement_mm": formal_statistics.get(
            "median_paired_preentry_improvement_mm", 0
        ),
        "formal_candidate_fault_precontact_rejection_count": formal_statistics.get(
            "candidate_fault_precontact_rejection_count", 0
        ),
        "formal_control_fault_precontact_rejection_count": formal_statistics.get(
            "control_fault_precontact_rejection_count", 0
        ),
        "formal_candidate_maximum_possible_success_count": (
            formal_candidate_maximum_possible_success_count
        ),
        "formal_candidate_success_gate_mathematically_unreachable": (
            formal_candidate_success_gate_mathematically_unreachable
        ),
        "historical_replay_run_count": 9,
        "historical_arbitration_accept_count": 9,
        "historical_candidate_median_error_mm": 0.10412,
        "historical_candidate_max_error_mm": 0.121155,
        "gpu_candidate_error_mm": 0.0547,
        "gpu_control_error_mm": 0.3453,
        "gpu_candidate_improvement_mm": 0.2906,
        "gpu_pair_all_safety_gates_passed": True,
        "video_created": False,
        "documentation_sync": {
            relative: record(relative) for relative in DOCUMENTS
        },
        "evidence": {
            "definition_manifest": record("results/step_28_definition_manifest.json"),
            "step_28_1_manifest": record("results/step_28_1_result_manifest.json"),
            "summary": record("results/step_28_2_safe_bay_datum_arbitration_summary.md"),
            "current_controller": record("pick_place_ik.py"),
            "candidate_source_lock": record(
                "steps/experiments/step_28_2_safe_bay_datum_arbitration_candidate.py"
            ),
            "gpu_preflight": record(
                "results/development_archive/step_28_2_safe_datum_candidate_preflight/validation.json"
            ),
            "gpu_preflight_tree": tree_record(
                "results/development_archive/step_28_2_safe_datum_candidate_preflight/supported_001"
            ),
            "historical_replay": record(
                "results/development_archive/step_28_2_safe_datum_candidate_preflight/historical_step_27_replay.json"
            ),
            "gpu_preflight_runner": record(
                "tools/run_step_28_2_safe_datum_development_preflight.py"
            ),
            "historical_replay_evaluator": record(
                "tools/evaluate_step_28_2_historical_datum_arbitration.py"
            ),
            "fresh_confirmation_source_lock": record(
                "steps/experiments/step_28_3_fresh_confirmation_baseline.py"
            ),
            "fresh_confirmation_protocol": record(
                "results/step_28_3_fresh_confirmation_protocol.json"
            ),
            "fresh_confirmation_protocol_audit": record(
                "results/step_28_3_fresh_confirmation_protocol_audit.json"
            ),
            "fresh_confirmation_protocol_summary": record(
                "results/step_28_3_fresh_confirmation_protocol_summary.md"
            ),
            "fresh_confirmation_progress_summary": record(
                "results/step_28_3_fresh_confirmation_progress_summary.md"
            ),
            "step_28_4_failure_attribution": record(
                "results/step_28_4_failure_attribution.json"
            ),
            "step_28_4_failure_attribution_summary": record(
                "results/step_28_4_failure_attribution_summary.md"
            ),
            "step_28_4_failure_attribution_tool": record(
                "tools/analyze_step_28_4_failure_attribution.py"
            ),
            "step_28_4_candidate_source_lock": record(
                "steps/experiments/step_28_4_reliability_candidate.py"
            ),
            "step_28_4_dense_consensus_localizer": record(
                "tools/step_28_4_wrist_old_battery_dense_consensus.py"
            ),
            "step_28_4_candidate_development_protocol": record(
                "results/step_28_4_candidate_development_protocol.json"
            ),
            "step_28_4_candidate_development_validation": record(
                "results/step_28_4_candidate_development_validation.json"
            ),
            "step_28_4_candidate_development_summary": record(
                "results/step_28_4_candidate_development_summary.md"
            ),
            "step_28_4_candidate_development_protocol_builder": record(
                "tools/build_step_28_4_candidate_development_protocol.py"
            ),
            "step_28_4_candidate_development_runner": record(
                "tools/run_step_28_4_candidate_development.py"
            ),
            "step_28_4_candidate_development_raw_tree": tree_record(
                "results/development_archive/step_28_4_candidate_development_raw"
            ),
            "step_28_4_dense_reference_tree": tree_record(
                "results/development_archive/step_28_4_dense_reference_seed_284001"
            ),
            **wider_evidence,
            "infrastructure_attempt_archive": tree_record(
                "results/development_archive/step_28_3_infrastructure_attempt_01_sandbox_no_gpu"
            ),
            "fresh_confirmation_protocol_builder": record(
                "tools/build_step_28_3_fresh_confirmation_protocol.py"
            ),
            "fresh_confirmation_runner": record(
                "tools/run_step_28_3_fresh_confirmation_matrix.py"
            ),
            "fresh_confirmation_protocol_auditor": record(
                "tools/audit_step_28_3_fresh_confirmation_protocol.py"
            ),
            "manifest_builder": record("tools/build_step_28_1_result_manifests.py"),
            "project_sync_audit": record("tools/audit_current_project_sync.py"),
            "maintenance_history": record("results/project_maintenance_history.md"),
            "frozen_reusable_work_index": record(
                "results/frozen_reusable_work_index.md"
            ),
        },
    }
    if formal_opened:
        candidate_manifest["evidence"]["fresh_confirmation_validation"] = record(
            "results/step_28_3_fresh_confirmation_validation.json"
        )
        candidate_manifest["evidence"]["fresh_confirmation_raw_tree"] = tree_record(
            "results/step_28_3_fresh_confirmation_formal_raw"
        )
    if step_28_5_opened:
        candidate_manifest["evidence"]["step_28_5_validation"] = record(
            "results/step_28_5_fresh_confirmation_validation.json"
        )
        candidate_manifest["evidence"]["step_28_5_raw_tree"] = tree_record(
            "results/step_28_5_fresh_confirmation_formal_raw"
        )
    write("results/step_28_2_result_manifest.json", candidate_manifest)
    print(
        "STEP_28_MANIFEST_BUILD: PASS "
        "(28.1-28.8 diagnostics, adoption, formal results, and current "
        "decision boundary synchronized)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
