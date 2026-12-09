#!/usr/bin/env python3
"""Run the two frozen Step-19.16 v2 full-Isaac development cases once."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results/step_19_16_protocol_v2.json"
RAW = ROOT / "results/development_archive/step_19_16_v2_visible_friction"
OUT = ROOT / "results/step_19_16_development_v2.json"
ISAAC = Path("/home/roboticlab/isaacsim/python.sh")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def result_metrics(text: str) -> dict[str, float | str]:
    matches = re.findall(r"^RESULT_METRICS\s+(.+)$", text, re.MULTILINE)
    if not matches:
        return {}
    values: dict[str, float | str] = {}
    for token in matches[-1].split():
        if "=" not in token:
            continue
        key, raw = token.split("=", 1)
        try:
            values[key] = float(raw)
        except ValueError:
            values[key] = raw
    return values


def command(case: dict, case_dir: Path) -> list[str]:
    return [
        str(ISAAC),
        str(ROOT / "steps/step_19_16_current_system_check.py"),
        "--headless", "--max-steps", "40000", "--step-delay", "0.0",
        "--battery-mass", str(case["battery_mass_kg"]),
        "--friction-scale", str(case["friction_scale"]),
        "--old-battery-xy-mm", *[str(x) for x in case["old_battery_xy_mm"]],
        "--new-battery-xy-mm", *[str(x) for x in case["new_battery_xy_mm"]],
        "--camera-audit-dir", str(case_dir / "camera"),
        "--capture-wrist-old-approach-stream",
        "--wrist-old-nominal-reference-dir",
        str(ROOT / "results/development_archive/step_28_4_dense_reference_seed_284001/run_001"),
        "--wrist-old-multiview-output", str(case_dir / "old_inference"),
        "--enable-wrist-old-grasp-visual-gate",
        "--enable-wrist-old-bay-datum-correction",
        "--enable-wrist-empty-bay-route-observation",
        "--wrist-empty-bay-runtime-output", str(case_dir / "wrist_empty_bay_runtime.json"),
        "--enable-step28-safe-bay-datum-arbitration",
        "--enable-step28-6-late-view-preentry-fusion",
        "--enable-step28-8-quality-residual-preentry",
        "--step28-8-quality-residual-model-path", str(ROOT / "results/step_28_8_quality_residual_model.json"),
        "--trace-axial-force", str(case_dir / "axial_trace.csv"),
        "--trace-contact-breakdown", str(case_dir / "contact_trace.csv"),
        "--step30-7-mode", "analytic",
        "--step30-7-policy-log", str(case_dir / "policy_runtime.json"),
    ]


def parse_case(case: dict, case_dir: Path, cmd: list[str], return_code: int, text: str) -> dict:
    results = re.findall(r"^RESULT:\s+(.+)$", text, re.MULTILINE)
    result = results[-1] if results else "MISSING"
    contacts = [
        {
            "left_normal_n": float(left),
            "right_normal_n": float(right),
            "measured_inner_width_mm": float(width),
            "total_pad_compression_mm": float(compression),
        }
        for left, right, width, compression in re.findall(
            r"real friction contact: normal_left/right=([0-9.]+)/([0-9.]+) N, "
            r"measured_inner_width=([0-9.]+) mm, total_pad_compression=([0-9.]+) mm",
            text,
        )
    ]
    surfaces = {
        label: {"left_gap_mm": float(left), "right_gap_mm": float(right)}
        for label, left, right in re.findall(
            r"STEP19_16_CONTACT_SURFACE (old|new): left_gap_mm=([-0-9.]+), "
            r"right_gap_mm=([-0-9.]+), visible_surface_is_collision_prim=True",
            text,
        )
    }
    metrics = result_metrics(text)
    forbidden_keys = (
        "max_gripper_bay_force_n", "max_battery_carrier_force_n",
        "max_gripper_carrier_force_n", "max_robot_carrier_force_n",
        "max_gripper_workcell_force_n", "max_robot_workcell_force_n",
    )
    gates = {
        "return_code_zero": return_code == 0,
        "result_success": result == "SUCCESS",
        "visible_physical_baseline": "physical_collision_pads_visible=True" in text and "visible_surface_is_collision_prim=True" in text,
        "decorative_pads_hidden": "imported_decorative_pads_hidden=True" in text,
        "surface_gripper_false": "surface_gripper=False" in text,
        "two_contact_reports": len(contacts) == 2,
        "two_sided_normal_force": len(contacts) == 2 and all(min(row["left_normal_n"], row["right_normal_n"]) > 5.0 for row in contacts),
        "old_new_surface_reports": set(surfaces) == {"old", "new"},
        "contact_surface_gap": set(surfaces) == {"old", "new"} and all(abs(value) <= 0.20 for row in surfaces.values() for value in row.values()),
        "friction_only_transport": text.count("STEP19_16_FRICTION_ONLY_TRANSPORT:") == 1,
        "no_fixed_transport_log": "verified closed-grasp transport lock engaged" not in text,
        "no_attachment_failure": "forbidden old-battery transport attachment" not in text,
        "grasp_slip": float(metrics.get("max_grasp_slip_mm", 1e9)) < 6.0,
        "six_forbidden_contacts_zero": all(float(metrics.get(key, 1e9)) == 0.0 for key in forbidden_keys),
        "new_battery_seated": float(metrics.get("new_battery_seated", 0.0)) == 1.0,
    }
    log = case_dir / "console.log"
    return {
        "case_id": case["case_id"],
        "case": case,
        "command": cmd,
        "return_code": return_code,
        "result": result,
        "console_log": log.relative_to(ROOT).as_posix(),
        "console_sha256": sha(log),
        "contacts": contacts,
        "contact_surfaces": surfaces,
        "metrics": metrics,
        "gates": gates,
        "accepted": all(gates.values()),
    }


def main() -> int:
    if RAW.exists() or OUT.exists():
        raise FileExistsError("Refusing to overwrite Step-19.16 v2 development evidence")
    protocol = json.loads(P.read_text(encoding="utf-8"))
    if protocol["status"] != "frozen_unexecuted":
        raise RuntimeError("Step-19.16 v2 protocol not frozen")
    RAW.mkdir(parents=True)
    rows = []
    for index, case in enumerate(protocol["cases"], start=1):
        case_dir = RAW / case["case_id"]
        case_dir.mkdir()
        cmd = command(case, case_dir)
        print(f"STEP19_16_V2_CASE_START {index}/2 {case['case_id']}", flush=True)
        log_path = case_dir / "console.log"
        lines: list[str] = []
        with log_path.open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                lines.append(line)
            return_code = process.wait()
        rows.append(parse_case(case, case_dir, cmd, return_code, "".join(lines)))
        print(f"STEP19_16_V2_CASE_END {case['case_id']} accepted={rows[-1]['accepted']}", flush=True)
    accepted = len(rows) == 2 and all(row["accepted"] for row in rows)
    payload = {
        "schema": "step_19_16_development_v2",
        "date": "2026-08-25",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha(P),
        "complete": len(rows) == 2,
        "accepted": accepted,
        "classification": "physical_gripper_baseline_correction_not_machine_learning",
        "fixed_transport_joint_created_count": 0 if all(row["gates"]["friction_only_transport"] for row in rows) else None,
        "video_created": False,
        "gui_human_review": "not_opened_pending_machine_acceptance",
        "runs": rows,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_19_16_DEVELOPMENT_V2: {'PASS' if accepted else 'NEGATIVE'} ({sum(row['accepted'] for row in rows)}/2)")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())

