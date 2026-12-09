#!/usr/bin/env python3
"""Final pre-protocol audit of Step19.17-v9 factorized instrumentation."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tools/step_19_17_v9_factorized_diagnostic.py"
V7 = ROOT / "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py"
V8_PROTOCOL = ROOT / "results/step_19_17_v8_bias_pair_protocol.json"
V1 = ROOT / "results/step_19_17_v9_factorized_isolation_audit.json"
V2 = ROOT / "results/step_19_17_v9_factorized_isolation_audit_v2.json"
OUTPUT = ROOT / "results/step_19_17_v9_factorized_isolation_audit_v3.json"
WRAPPERS = {
    "original": ("steps/step_19_17_v9_original_bias_diagnostic.py", -0.003, math.radians(-0.45)),
    "y_neutral": ("steps/step_19_17_v9_y_neutral_diagnostic.py", 0.0, math.radians(-0.45)),
    "roll_neutral": ("steps/step_19_17_v9_roll_neutral_diagnostic.py", -0.003, 0.0),
    "both_neutral": ("steps/step_19_17_v9_both_neutral_diagnostic.py", 0.0, 0.0),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = numeric(node.operand)
        return None if value is None else -value
    return None


def assignments(tree: ast.AST) -> dict[str, float]:
    result = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and isinstance(target.value.value, ast.Attribute)
            and isinstance(target.value.value.value, ast.Name)
            and target.value.value.value.id == "diagnostic"
            and target.value.value.attr == "v7"
            and target.value.attr == "base"
        ):
            value = numeric(node.value)
            if value is not None:
                result[target.attr] = value
    return result


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite v9 isolation audit v3")
    harness_text = HARNESS.read_text()
    tree = ast.parse(harness_text)
    v8 = json.loads(V8_PROTOCOL.read_text())
    frozen_v7 = next(row for row in v8["frozen_inputs"] if row["path"] == "steps/step_19_17_v7_entry_anchor_slow_axial_reliability.py")
    v1 = json.loads(V1.read_text())
    v2 = json.loads(V2.read_text())
    checks = []

    def check(name: str, passed: bool) -> None:
        checks.append({"name": name, "passed": bool(passed)})

    check("v1_failure_retained", v1["passed"] is False)
    check("v2_signed_literal_correction_retained", v2["passed"] is True)
    check("v2_harness_preinstrumentation_hash_differs", v2["hashes"]["harness"] != sha256(HARNESS))
    check("frozen_v7_unchanged", sha256(V7) == frozen_v7["sha256"] and V7.stat().st_size == frozen_v7["bytes"])
    check("harness_syntax", tree is not None)
    check("travel_50mm", "DIAGNOSTIC_TRAVEL_M = 0.050" in harness_text)
    check("parent_safety_precedes_sentinel", harness_text.index("ParentController.step(self)") < harness_text.index("STEP19_17_V9_DIAGNOSTIC_COMPLETE"))
    check("signed_side_force_observed", "force_matrix[3]" in harness_text and "force_matrix[4]" in harness_text)
    check("grasp_slip_observed", "max_grasp_slip_mm={self.max_grasp_slip * 1000.0:.3f}" in harness_text)
    check("sentinel_not_success", "full_task_success_claim=False" in harness_text and "self._fail(" in harness_text)
    check("no_safety_assignment", not any(isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and "SAFE" in target.id for target in node.targets) for node in ast.walk(tree)))
    check("no_attachment_or_learning", "FixedJoint" not in harness_text and "attachment=False" in harness_text and "learning_change=False" in harness_text)
    expected = {"OLD_GRASP_MECHANICAL_Y_BIAS", "OLD_GRASP_MECHANICAL_ROLL_BIAS"}
    wrapper_hashes = {}
    for arm, (relative, expected_y, expected_roll) in WRAPPERS.items():
        path = ROOT / relative
        wrapper_tree = ast.parse(path.read_text())
        values = assignments(wrapper_tree)
        check(f"two_assignments:{arm}", set(values) == expected)
        check(f"y:{arm}", math.isclose(values.get("OLD_GRASP_MECHANICAL_Y_BIAS", math.nan), expected_y, abs_tol=1e-15))
        check(f"roll:{arm}", math.isclose(values.get("OLD_GRASP_MECHANICAL_ROLL_BIAS", math.nan), expected_roll, abs_tol=1e-15))
        wrapper_hashes[arm] = sha256(path)
    passed = all(row["passed"] for row in checks)
    payload = {
        "schema": "step_19_17_v9_factorized_isolation_audit_v3",
        "date": "2026-08-26",
        "passed": passed,
        "passed_count": sum(row["passed"] for row in checks),
        "check_count": len(checks),
        "correction_history": {
            "v1": "retained AST negative-literal parser false failure",
            "v2": "signed literals corrected on pre-instrumentation harness",
            "v3": "final pre-protocol harness adds read-only grasp-slip field; no controller or threshold change",
        },
        "hashes": {"harness": sha256(HARNESS), "v7": sha256(V7), "wrappers": wrapper_hashes, "v1": sha256(V1), "v2": sha256(V2)},
        "checks": checks,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"STEP_19_17_V9_FACTORIZED_ISOLATION_AUDIT_V3: {'PASS' if passed else 'FAIL'} ({payload['passed_count']}/{payload['check_count']})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
