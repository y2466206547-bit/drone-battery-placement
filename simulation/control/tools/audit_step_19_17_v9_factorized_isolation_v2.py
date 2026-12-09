#!/usr/bin/env python3
"""Corrected v2 audit for Step19.17-v9 factorized bias isolation."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V8_PROTOCOL = ROOT / "results/step_19_17_v8_bias_pair_protocol.json"
HARNESS = ROOT / "tools/step_19_17_v9_factorized_diagnostic.py"
V1_AUDIT = ROOT / "results/step_19_17_v9_factorized_isolation_audit.json"
OUTPUT = ROOT / "results/step_19_17_v9_factorized_isolation_audit_v2.json"
WRAPPERS = {
    "original": ("steps/step_19_17_v9_original_bias_diagnostic.py", -0.003, math.radians(-0.45)),
    "y_neutral": ("steps/step_19_17_v9_y_neutral_diagnostic.py", 0.0, math.radians(-0.45)),
    "roll_neutral": ("steps/step_19_17_v9_roll_neutral_diagnostic.py", -0.003, 0.0),
    "both_neutral": ("steps/step_19_17_v9_both_neutral_diagnostic.py", 0.0, 0.0),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_literal(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return -float(node.operand.value)
    return None


def runtime_assignments(tree: ast.AST) -> dict[str, float]:
    values: dict[str, float] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and isinstance(target.value.value, ast.Attribute)
            and isinstance(target.value.value.value, ast.Name)
            and target.value.value.value.id == "diagnostic"
            and target.value.value.attr == "v7"
            and target.value.attr == "base"
        ):
            continue
        value = numeric_literal(node.value)
        if value is not None:
            values[target.attr] = value
    return values


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 isolation audit v2")
    harness_text = HARNESS.read_text()
    harness_tree = ast.parse(harness_text)
    protocol = json.loads(V8_PROTOCOL.read_text())
    v1 = json.loads(V1_AUDIT.read_text())
    frozen_v7 = next(
        row for row in protocol["frozen_inputs"]
        if row["path"] == "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"
    )
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    v7_path = ROOT / frozen_v7["path"]
    check("v1_failure_retained", v1["passed"] is False and v1["passed_count"] == 25 and v1["check_count"] == 32)
    check("v1_failure_is_negative_literal_parser_scope", all(
        row["passed"] or row["name"] in {
            "only_two_bias_assignments:original", "y_value:original", "roll_value:original",
            "only_two_bias_assignments:y_neutral", "roll_value:y_neutral",
            "only_two_bias_assignments:roll_neutral", "y_value:roll_neutral",
        }
        for row in v1["checks"]
    ))
    check("frozen_v7_hash", sha256(v7_path) == frozen_v7["sha256"])
    check("frozen_v7_size", v7_path.stat().st_size == frozen_v7["bytes"])
    check("harness_syntax", harness_tree is not None)
    check("diagnostic_travel_50mm", "DIAGNOSTIC_TRAVEL_M = 0.050" in harness_text)
    check("measured_battery_travel", "self.step19_17_v9_extract_start_x - battery_position[0]" in harness_text)
    check("stop_after_parent_safety", harness_text.index("ParentController.step(self)") < harness_text.index("STEP19_17_V9_DIAGNOSTIC_COMPLETE"))
    check("sentinel_is_failure_not_success", "self._fail(" in harness_text and "full_task_success_claim=False" in harness_text)
    check("samples_both_y_sides", "force_matrix[3]" in harness_text and "force_matrix[4]" in harness_text)
    check("no_safety_threshold_assignment", not any(isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and "SAFE" in target.id for target in node.targets) for node in ast.walk(harness_tree)))
    check("no_attachment", "FixedJoint" not in harness_text and "attachment=False" in harness_text)
    check("no_learning_change", "learning_change=False" in harness_text)
    check("delegates_frozen_v7_main", "return v7.main()" in harness_text)
    expected_attributes = {"OLD_GRASP_MECHANICAL_Y_BIAS", "OLD_GRASP_MECHANICAL_ROLL_BIAS"}
    wrapper_hashes = {}
    for arm, (relative, expected_y, expected_roll) in WRAPPERS.items():
        path = ROOT / relative
        text = path.read_text()
        tree = ast.parse(text)
        values = runtime_assignments(tree)
        check(f"wrapper_syntax:{arm}", tree is not None)
        check(f"only_two_bias_assignments:{arm}", set(values) == expected_attributes)
        check(f"y_value:{arm}", math.isclose(values.get("OLD_GRASP_MECHANICAL_Y_BIAS", math.nan), expected_y, abs_tol=1e-15))
        check(f"roll_value:{arm}", math.isclose(values.get("OLD_GRASP_MECHANICAL_ROLL_BIAS", math.nan), expected_roll, abs_tol=1e-15))
        check(f"arm_identity:{arm}", f'diagnostic.main("{arm}"' in text)
        wrapper_hashes[arm] = sha256(path)
    passed = all(bool(row["passed"]) for row in checks)
    payload = {
        "schema": "step_19_17_v9_factorized_isolation_audit_v2",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(bool(row["passed"]) for row in checks),
        "check_count": len(checks),
        "correction": "v1 retained; v2 adds signed numeric literal support and changes no experiment source",
        "diagnostic_travel_mm": 50.0,
        "factor_arms": {
            arm: {"y_bias_mm": expected_y * 1000.0, "roll_bias_deg": math.degrees(expected_roll)}
            for arm, (_, expected_y, expected_roll) in WRAPPERS.items()
        },
        "hashes": {"harness": sha256(HARNESS), "v7": sha256(v7_path), "wrappers": wrapper_hashes, "v1_audit": sha256(V1_AUDIT)},
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"STEP_19_17_V9_FACTORIZED_ISOLATION_AUDIT_V2: "
        f"{'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
