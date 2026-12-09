#!/usr/bin/env python3
"""Freeze the Step-19.16 visible physical friction-grasp protocol."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/step_19_16_protocol.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    if OUT.exists():
        raise FileExistsError("Refusing to overwrite frozen Step-19.16 protocol")
    cases = [
        {
            "case_id": "nominal_visible_friction",
            "battery_mass_kg": 0.366,
            "friction_scale": 1.0,
            "old_battery_xy_mm": [0.0, 0.0],
            "new_battery_xy_mm": [0.0, 0.0],
        },
        {
            "case_id": "heavy_lower_friction_visible_friction",
            "battery_mass_kg": 0.50,
            "friction_scale": 0.85,
            "old_battery_xy_mm": [0.0, 0.35],
            "new_battery_xy_mm": [0.0, -0.35],
        },
    ]
    payload = {
        "schema": "step_19_16_visible_physical_friction_protocol_v1",
        "date": "2026-08-25",
        "status": "frozen_unexecuted",
        "classification": "physical_gripper_baseline_correction_not_machine_learning",
        "definition": {
            "path": "results/step_19_16_definition.md",
            "sha256": sha(ROOT / "results/step_19_16_definition.md"),
        },
        "candidate": {
            "path": "steps/step_19_16_visible_physical_friction_grasp.py",
            "sha256": sha(ROOT / "steps/step_19_16_visible_physical_friction_grasp.py"),
        },
        "frozen_parent": {
            "path": "pick_place_ik.py",
            "sha256": sha(ROOT / "pick_place_ik.py"),
        },
        "cases": cases,
        "machine_gates": {
            "completed_case_count": 2,
            "success_count": 2,
            "minimum_normal_force_each_pad_n": 5.0,
            "maximum_absolute_contact_surface_gap_mm": 0.20,
            "maximum_grasp_slip_mm": 6.0,
            "forbidden_contact_force_n": 0.0,
            "visible_surface_is_collision_prim": True,
            "imported_decorative_pad_hidden": True,
            "fixed_transport_joint_created_count": 0,
            "surface_gripper_or_attachment_allowed": False,
        },
        "gui_gate": {
            "required_after_machine_pass": True,
            "performance_denominator": False,
            "video_created": False,
            "human_review_required": True,
        },
        "learning_boundary": {
            "model_change_allowed": False,
            "training_allowed": False,
            "reward_or_learning_gate_change_allowed": False,
            "counts_as_step30_machine_learning_result": False,
        },
        "outputs": {
            "development": "results/step_19_16_development.json",
            "audit": "results/step_19_16_result_audit.json",
            "summary": "results/step_19_16_summary.md",
            "manifest": "results/step_19_16_manifest.json",
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_19_16_PROTOCOL_BUILD: PASS (2 cases, GUI user gate required, not ML)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

