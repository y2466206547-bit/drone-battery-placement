#!/usr/bin/env python3
"""Audit that Step19.17-v8 changes only the two old-grasp bias constants."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V7 = ROOT / "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"
V8 = ROOT / "steps/step_19_17_v8_neutral_grasp_bias_reliability.py"
BASE = ROOT / "pick_place_ik.py"
V7_PROTOCOL = ROOT / "results/step_19_17_v7_probe_protocol.json"
OUTPUT = ROOT / "results/step_19_17_v8_neutral_bias_isolation_audit.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assignment_targets(tree: ast.AST) -> list[str]:
    targets: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Attribute):
                if isinstance(target.value.value, ast.Name):
                    targets.append(
                        f"{target.value.value.id}.{target.value.attr}.{target.attr}"
                    )
            elif isinstance(target, ast.Name):
                targets.append(target.id)
    return targets


def literal_assignment(tree: ast.AST, attribute: str) -> float | None:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id == "v7"
            and target.value.attr == "base"
            and target.attr == attribute
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, (int, float))
        ):
            return float(node.value.value)
    return None


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite Step19.17-v8 isolation audit")
    v7_protocol = json.loads(V7_PROTOCOL.read_text())
    frozen_v7 = next(
        row for row in v7_protocol["frozen_inputs"]
        if row["path"] == "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"
    )
    base_text = BASE.read_text()
    v8_text = V8.read_text()
    tree = ast.parse(v8_text)
    targets = assignment_targets(tree)
    allowed_runtime = {
        "v7.base.OLD_GRASP_MECHANICAL_Y_BIAS",
        "v7.base.OLD_GRASP_MECHANICAL_ROLL_BIAS",
    }
    runtime_targets = {target for target in targets if target.startswith("v7.base.")}
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("v7_frozen_hash", sha256(V7) == frozen_v7["sha256"])
    check("v7_frozen_size", V7.stat().st_size == frozen_v7["bytes"])
    check("v8_syntax", tree is not None)
    check("imports_only_frozen_v7", "from steps import step_19_17_v7_entry_anchor_slow_axial_reliability as v7" in v8_text)
    check("only_allowed_v7_runtime_targets", runtime_targets == allowed_runtime)
    check("neutral_y_literal", literal_assignment(tree, "OLD_GRASP_MECHANICAL_Y_BIAS") == 0.0)
    check("neutral_roll_literal", literal_assignment(tree, "OLD_GRASP_MECHANICAL_ROLL_BIAS") == 0.0)
    check("delegates_to_v7_main", "return v7.main()" in v8_text)
    check("original_y_bias_present", "OLD_GRASP_MECHANICAL_Y_BIAS = -0.0030" in base_text)
    check("original_roll_bias_present", "OLD_GRASP_MECHANICAL_ROLL_BIAS = np.deg2rad(-0.45)" in base_text)
    check("no_threshold_assignment", not any("SAFE" in target for target in runtime_targets))
    check("no_visual_assignment", not any("visual" in target.lower() for target in runtime_targets))
    check("no_learning_assignment", not any("learn" in target.lower() or "model" in target.lower() for target in runtime_targets))
    check("no_attachment", "FixedJoint" not in v8_text and "attachment=False" in v8_text)
    check("isolation_marker", "STEP19_17_V8_NEUTRAL_GRASP_BIAS:" in v8_text)
    passed = all(bool(row["passed"]) for row in checks)
    payload = {
        "schema": "step_19_17_v8_neutral_bias_isolation_audit_v1",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "causal_change": {
            "original_y_bias_mm": -3.0,
            "neutral_y_bias_mm": 0.0,
            "original_roll_bias_deg": -0.45,
            "neutral_roll_bias_deg": 0.0,
            "other_v7_runtime_changes": [],
        },
        "hashes": {"base": sha256(BASE), "v7": sha256(V7), "v8": sha256(V8)},
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"STEP_19_17_V8_NEUTRAL_BIAS_ISOLATION_AUDIT: "
        f"{'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
