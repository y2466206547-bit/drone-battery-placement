#!/usr/bin/env python3
"""Run and extend the independent evaluator for Step-30.5 v2."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.evaluate_step_30_5_scratch_sac as base  # noqa: E402


PROTOCOL = ROOT / "results/step_30_5_training_protocol_v2.json"
TRAINING = ROOT / "results/step_30_5_training_v2.json"
OUTPUT = ROOT / "results/step_30_5_evaluation_v2.json"


def main() -> int:
    base.PROTOCOL = PROTOCOL
    base.TRAINING = TRAINING
    base.OUTPUT = OUTPUT
    base.main()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    training = json.loads(TRAINING.read_text(encoding="utf-8"))
    evaluation = json.loads(OUTPUT.read_text(encoding="utf-8"))
    minimum_success = int(protocol["development_gates"]["success_count_for_80_percent"])
    minimum_authority = float(
        protocol["development_gates"]["learning_qualified_minimum_authority_fraction"]
    )
    for member in training["members"]:
        reproduced = next(
            (
                int(row["environment_steps"])
                for row in member["evaluation_history"]
                if row["success_count"] >= minimum_success
                and row["learned_authority_fraction"] >= minimum_authority
            ),
            None,
        )
        passed = reproduced == member["steps_to_80_percent_development_success"]
        evaluation["checks"].append(
            {
                "name": f"learning_qualified_steps_to_80_seed_{member['seed']}",
                "passed": passed,
                "detail": {
                    "reproduced": reproduced,
                    "recorded": member["steps_to_80_percent_development_success"],
                },
            }
        )
    evaluation["schema"] = "step_30_5_scratch_sac_evaluation_v2"
    evaluation["check_count"] = len(evaluation["checks"])
    evaluation["passed_check_count"] = sum(
        row["passed"] for row in evaluation["checks"]
    )
    evaluation["accepted"] = all(row["passed"] for row in evaluation["checks"])
    evaluation["status"] = "accepted" if evaluation["accepted"] else "rejected"
    evaluation["v1_protocol_failure_preserved"] = True
    OUTPUT.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_5_V2_INDEPENDENT_METRIC_AUDIT: "
        f"{'PASS' if evaluation['accepted'] else 'FAIL'} "
        f"({evaluation['passed_check_count']}/{evaluation['check_count']} checks)"
    )
    return 0 if evaluation["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
