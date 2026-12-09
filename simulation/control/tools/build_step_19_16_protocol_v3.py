#!/usr/bin/env python3
"""Retain the v2 measurement negative and freeze Step-19.16 v3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V2_RESULT = ROOT / "results/step_19_16_development_v2.json"
V2_FAILURE = ROOT / "results/step_19_16_v2_measurement_failure.json"
OUT = ROOT / "results/step_19_16_protocol_v3.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item(relative: str) -> dict[str, object]:
    path = ROOT / relative
    return {"path": relative, "sha256": sha(path), "bytes": path.stat().st_size}


def main() -> int:
    if V2_FAILURE.exists() or OUT.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v2/v3 evidence")
    v2 = json.loads(V2_RESULT.read_text(encoding="utf-8"))
    if not v2["complete"] or v2["accepted"]:
        raise RuntimeError("Expected a complete retained v2 negative")
    if any(not row["gates"]["result_success"] for row in v2["runs"]):
        raise RuntimeError("v2 did not complete the physical task successfully")
    failed_gates = sorted(
        {
            name
            for row in v2["runs"]
            for name, passed in row["gates"].items()
            if not passed
        }
    )
    if failed_gates != ["contact_surface_gap"]:
        raise RuntimeError(f"Unexpected v2 failed gates: {failed_gates}")

    failure = {
        "schema": "step_19_16_v2_measurement_failure_v1",
        "date": "2026-08-25",
        "status": "retained_complete_negative",
        "development": item("results/step_19_16_development_v2.json"),
        "frozen_v2_source": item(
            "results/development_archive/step_19_16_v2_visible_friction/"
            "frozen_step_19_16_visible_physical_friction_grasp_v2.py"
        ),
        "case_count": len(v2["runs"]),
        "physical_task_success_count": sum(row["result"] == "SUCCESS" for row in v2["runs"]),
        "accepted_count": sum(bool(row["accepted"]) for row in v2["runs"]),
        "failed_gates": failed_gates,
        "fixed_transport_joint_created_count": v2["fixed_transport_joint_created_count"],
        "diagnosis": (
            "The v2 gap calculation used the line between the two dynamic pad centres as "
            "the contact normal. Differential X/Z pad deflection tilted that line and "
            "projected part of the 165.6 mm battery length into the apparent gap. The line "
            "is not the normal of either rendered collision face."
        ),
        "v3_change": (
            "Measure each side independently along that pad collision prim's local-Y face "
            "normal. Keep the frozen absolute 0.20 mm gate, visible physical pads, forces, "
            "controller and friction-only transport unchanged."
        ),
        "gate_relaxed": False,
    }
    V2_FAILURE.write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    payload = {
        "schema": "step_19_16_visible_physical_friction_protocol_v3",
        "date": "2026-08-25",
        "status": "frozen_unexecuted",
        "change_from_v2": "correct contact-plane measurement axis only; no physical or controller change",
        "v2_failure": item("results/step_19_16_v2_measurement_failure.json"),
        "definition": item("results/step_19_16_definition.md"),
        "physical_correction_and_measurement": item(
            "steps/step_19_16_visible_physical_friction_grasp.py"
        ),
        "launcher": item("steps/step_19_16_current_system_check.py"),
        "frozen_parent": item("pick_place_ik.py"),
        "cases": [row["case"] for row in v2["runs"]],
        "measurement_contract": {
            "surface": "each visible collision pad local-Y face",
            "signed_gap": "positive_air_gap_negative_physx_contact_compression",
            "maximum_absolute_gap_mm": 0.20,
            "gate_relaxed_from_v2": False,
        },
        "common_controller_contract": {
            "step30_7_mode": "analytic",
            "wrist_old_visual_gate": True,
            "wrist_old_bay_datum_correction": True,
            "wrist_empty_bay_route_observation": True,
            "step28_safe_bay_datum_arbitration": True,
            "step28_6_late_view_preentry_fusion": True,
            "step28_8_quality_residual_preentry": True,
            "learning_action_authority": False,
        },
        "machine_gates": {
            "completed_case_count": 2,
            "success_count": 2,
            "minimum_normal_force_each_pad_n": 5.0,
            "maximum_absolute_contact_surface_gap_mm": 0.20,
            "maximum_grasp_slip_mm": 6.0,
            "all_six_forbidden_contacts_zero": True,
            "visible_surface_is_collision_prim": True,
            "imported_decorative_pad_hidden": True,
            "fixed_transport_joint_created_count": 0,
            "new_battery_seated": True,
        },
        "gui_gate": {
            "required_after_machine_pass": True,
            "performance_denominator": False,
            "video_created": False,
            "human_review_required": True,
        },
        "outputs": {
            "raw_dir": "results/development_archive/step_19_16_v3_visible_friction",
            "development": "results/step_19_16_development_v3.json",
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("STEP_19_16_PROTOCOL_V3_BUILD: PASS (v2 negative retained; 0.20 mm gate unchanged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

