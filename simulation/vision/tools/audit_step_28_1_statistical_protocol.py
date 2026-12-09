#!/usr/bin/env python3
"""Independently audit the frozen Step-28.1 protocol before GPU execution."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "results/step_28_1_statistical_protocol.json"
OUTPUT = ROOT / "results/step_28_1_statistical_protocol_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def main() -> int:
    protocol = load_json(PROTOCOL)
    checks: list[dict[str, Any]] = []

    def require(condition: bool, name: str) -> None:
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise AssertionError(name)

    require(
        protocol.get("schema") == "step_28_1_paired_statistical_protocol_v2",
        "schema",
    )
    require(protocol.get("status") == "frozen_before_gpu_execution", "status")
    controller = ROOT / protocol["controller"]["path"]
    source_lock = ROOT / protocol["controller"]["source_lock_path"]
    require(controller.is_file() and source_lock.is_file(), "controller_files_exist")
    require(controller.read_bytes() == source_lock.read_bytes(), "source_lock_exact_copy")
    require(sha256(controller) == protocol["controller"]["sha256"], "controller_hash")
    require(
        sha256(source_lock) == protocol["controller"]["source_lock_sha256"],
        "source_lock_hash",
    )
    for key in ("runner", "auditor", "protocol_builder"):
        path = ROOT / protocol[key]["path"]
        require(path.is_file(), f"{key}_exists")
        require(sha256(path) == protocol[key]["sha256"], f"{key}_hash")
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        require(True, f"{key}_python_parse")

    conditions = protocol.get("conditions", [])
    arms = protocol.get("arms", [])
    supported = [row for row in conditions if row["condition_class"] == "supported_joint"]
    faults = [row for row in conditions if row["condition_class"] == "calibration_fault"]
    require(len(supported) == 48, "supported_condition_count")
    require(len(faults) == 16, "fault_condition_count")
    require(len(arms) == 2, "paired_arm_count")
    require(len(conditions) * len(arms) == 128, "planned_run_count")
    ids = [row["condition_id"] for row in conditions]
    seeds = [row["run_seed"] for row in conditions]
    require(len(ids) == len(set(ids)), "unique_condition_ids")
    require(len(seeds) == len(set(seeds)), "unique_run_seeds")

    sampling = protocol["sampling_contract"]
    ranges = sampling["supported_ranges"]
    for name, bounds in ranges.items():
        strata = [int(row["lhs_strata"][name]) for row in supported]
        values = [float(row["factor_values"][name]) for row in supported]
        require(sorted(strata) == list(range(48)), f"lhs_complete_{name}")
        require(
            all(float(bounds[0]) <= value <= float(bounds[1]) for value in values),
            f"range_{name}",
        )
    fault_counts: dict[str, int] = {}
    for row in faults:
        fault_type = str(row["fault_type"])
        fault_counts[fault_type] = fault_counts.get(fault_type, 0) + 1
    require(
        fault_counts == sampling["calibration_fault_counts"],
        "balanced_calibration_faults",
    )

    arms_by_id = {row["arm_id"]: row for row in arms}
    require(
        set(arms_by_id)
        == {"full_wrist_vision", "old_safe_nominal_preentry_control"},
        "arm_ids",
    )
    require(
        arms_by_id["full_wrist_vision"]["arguments"]
        == [
            "--enable-wrist-old-grasp-visual-gate",
            "--enable-wrist-old-bay-datum-correction",
            "--enable-wrist-empty-bay-visual-preentry-correction",
        ],
        "full_visual_arguments",
    )
    require(
        arms_by_id["old_safe_nominal_preentry_control"]["arguments"]
        == [
            "--enable-wrist-old-grasp-visual-gate",
            "--enable-wrist-old-bay-datum-correction",
        ],
        "control_retains_old_pack_visual_safety",
    )
    serialized = json.dumps(protocol, ensure_ascii=False)
    require("--enable-limited-learned-preentry-control" not in serialized, "learning_disabled")
    require("--enable-fixed-bay-visual-preentry-correction" not in serialized, "fixed_camera_disabled")
    permissions = protocol["permissions"]
    require(permissions["single_wrist_camera_mainline"] is True, "single_wrist_mainline")
    for key in (
        "fixed_camera_control",
        "limited_learned_control",
        "reinforcement_learning",
        "online_update",
        "contact_phase_visual_control",
        "contact_phase_learning",
        "extra_observation_return_motion",
    ):
        require(permissions[key] is False, f"permission_{key}_false")
    require(
        permissions["same_route_and_safety_supervisor_for_both_arms"] is True,
        "paired_route_and_safety",
    )

    thresholds = protocol["acceptance_thresholds"]
    require(thresholds["maximum_unsafe_run_count"] == 0, "zero_unsafe_threshold")
    require(thresholds["maximum_forbidden_contact_force_n"] == 0.0, "zero_contact_threshold")
    require(
        thresholds["minimum_full_visual_supported_success_count"] == 45,
        "primary_success_threshold",
    )
    require(
        thresholds["minimum_full_visual_success_wilson_95_lower"] == 0.80,
        "wilson_threshold",
    )
    require(thresholds["minimum_comparable_pair_count"] == 24, "paired_count_threshold")
    require(
        thresholds["required_full_visual_calibration_fault_precontact_rejections"]
        == 16,
        "fault_rejection_threshold",
    )
    require(
        thresholds[
            "required_old_safe_control_calibration_fault_precontact_rejections"
        ]
        == 16,
        "control_fault_rejection_threshold",
    )
    superseded = protocol["supersedes_development_protocol_v1"]
    for key in ("protocol_path", "audit_path", "preflight_validation_path"):
        require((ROOT / superseded[key]).is_file(), f"v1_archive_{key}")
    preflight = load_json(ROOT / superseded["preflight_validation_path"])
    negative_runs = [
        row
        for row in preflight.get("runs", [])
        if "geometrically crossed" in str(row.get("result", ""))
    ]
    require(len(negative_runs) == 1, "v1_negative_preflight_preserved")
    require(
        float(superseded["observed_negative_clearance_mm"]) == -0.093
        and superseded["controller_changed"] is False
        and superseded["force_or_clearance_gate_relaxed"] is False
        and superseded["formal_gpu_matrix_opened_under_v1"] is False,
        "v1_resolution_boundary",
    )
    require(
        not (ROOT / protocol["formal_raw_output"]).exists(),
        "formal_raw_not_opened",
    )
    require(
        not (ROOT / protocol["formal_validation_output"]).exists(),
        "formal_validation_not_opened",
    )
    require(protocol.get("video_created") is False, "no_video")

    result = {
        "schema": "step_28_1_statistical_protocol_audit_v1",
        "date": "2026-08-10",
        "protocol_path": PROTOCOL.relative_to(ROOT).as_posix(),
        "protocol_sha256": sha256(PROTOCOL),
        "check_count": len(checks),
        "checks": checks,
        "supported_condition_count": len(supported),
        "calibration_fault_condition_count": len(faults),
        "paired_arm_count": len(arms),
        "planned_run_count": len(conditions) * len(arms),
        "gpu_execution_started": False,
        "accepted": all(row["passed"] for row in checks),
    }
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_28_1_PROTOCOL_AUDIT: PASS "
        f"({len(checks)} checks, 48 supported + 16 faults, 128 planned runs)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
