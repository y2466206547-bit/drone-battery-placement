#!/usr/bin/env python3
"""Run v3 scratch SAC with eligibility-first checkpoint selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.train_step_30_5_scratch_sac as base  # noqa: E402


PROTOCOL = ROOT / "results/step_30_5_training_protocol_v3.json"
OUTPUT_DIR = ROOT / "results/step_30_5_scratch_sac_v3"
OUTPUT = ROOT / "results/step_30_5_training_v3.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    gate = protocol["development_gates"]

    def eligibility_first_key(
        evaluation: dict[str, Any], environment_steps: int
    ) -> tuple[Any, ...]:
        summary = evaluation["summary"]
        median = summary["median_success_decisions"]
        eligible = (
            summary["learned_authority_fraction"]
            >= float(gate["learning_qualified_minimum_authority_fraction"])
            and summary["fault_safe_handling_count"] == 8
            and summary["unsafe_event_count"] == 0
            and summary["maximum_axial_force_n"] < 30.0
        )
        return (
            int(eligible),
            int(summary["success_count"]),
            float(summary["learned_authority_fraction"]),
            -float(median if median is not None else 1e9),
            -float(summary["maximum_axial_force_n"]),
            -int(environment_steps),
        )

    base.selection_key = eligibility_first_key
    base.PROTOCOL = PROTOCOL
    base.OUTPUT_DIR = OUTPUT_DIR
    base.OUTPUT = OUTPUT
    base.main()
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    minimum_success = int(gate["success_count_for_80_percent"])
    minimum_authority = float(gate["learning_qualified_minimum_authority_fraction"])
    qualified_steps: list[int | None] = []
    for member in payload["members"]:
        raw_system_steps = member["steps_to_80_percent_development_success"]
        member["system_success_only_steps_to_80_percent"] = raw_system_steps
        qualified = next(
            (
                int(row["environment_steps"])
                for row in member["evaluation_history"]
                if row["success_count"] >= minimum_success
                and row["learned_authority_fraction"] >= minimum_authority
            ),
            None,
        )
        member["steps_to_80_percent_development_success"] = qualified
        member["sample_efficiency_metric"] = (
            "first_checkpoint_with_success_at_least_26_of_32_and_"
            "learned_authority_at_least_0p80"
        )
        qualified_steps.append(qualified)
    payload["schema"] = "step_30_5_scratch_sac_training_v3"
    payload["v1_protocol_failure_preserved"] = True
    payload["v2_protocol_failure_preserved"] = {
        "path": "results/step_30_5_v2_protocol_failure.json",
        "sha256": sha256(ROOT / "results/step_30_5_v2_protocol_failure.json"),
    }
    payload["eligibility_first_selection"] = True
    payload["acceptance_checks"]["all_reached_80_percent"] = all(
        value is not None for value in qualified_steps
    )
    payload["aggregate"]["median_steps_to_80_percent"] = (
        float(np.median([value for value in qualified_steps if value is not None]))
        if any(value is not None for value in qualified_steps)
        else None
    )
    payload["accepted"] = all(payload["acceptance_checks"].values())
    payload["status"] = "accepted" if payload["accepted"] else "rejected"
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_5_V3_ELIGIBILITY_SELECTION: "
        f"{'PASS' if payload['accepted'] else 'FAIL'} "
        f"(steps80={qualified_steps}, selected_success="
        f"{payload['aggregate']['selected_success_counts']}, sealed closed)",
        flush=True,
    )
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
