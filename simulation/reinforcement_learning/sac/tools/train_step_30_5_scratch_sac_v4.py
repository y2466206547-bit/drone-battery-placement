#!/usr/bin/env python3
"""Run the frozen tuned Step-30.5 five-seed scratch SAC confirmation."""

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


PROTOCOL = ROOT / "results/step_30_5_training_protocol_v4.json"
OUTPUT_DIR = ROOT / "results/step_30_5_scratch_sac_v4"
OUTPUT = ROOT / "results/step_30_5_training_v4.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligibility_first_key(evaluation: dict[str, Any], environment_steps: int) -> tuple[Any, ...]:
    summary = evaluation["summary"]
    median = summary["median_success_decisions"]
    eligible = (
        summary["learned_authority_fraction"] >= 0.8
        and summary["fault_safe_handling_count"] == 8
        and summary["unsafe_event_count"] == 0
        and summary["maximum_axial_force_n"] < 30.0
    )
    return (
        int(eligible), int(summary["success_count"]), float(summary["learned_authority_fraction"]),
        -float(median if median is not None else 1e9), -float(summary["maximum_axial_force_n"]),
        -int(environment_steps),
    )


def main() -> int:
    base.selection_key = eligibility_first_key
    base.PROTOCOL = PROTOCOL
    base.OUTPUT_DIR = OUTPUT_DIR
    base.OUTPUT = OUTPUT
    base.main()
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    qualified_steps = []
    for member in payload["members"]:
        member["system_success_only_steps_to_80_percent"] = member["steps_to_80_percent_development_success"]
        qualified = next(
            (
                int(row["environment_steps"])
                for row in member["evaluation_history"]
                if row["success_count"] >= 26 and row["learned_authority_fraction"] >= 0.8
            ),
            None,
        )
        member["steps_to_80_percent_development_success"] = qualified
        member["sample_efficiency_metric"] = "first_checkpoint_with_success_at_least_26_of_32_and_learned_authority_at_least_0p80"
        qualified_steps.append(qualified)
    payload["schema"] = "step_30_5_scratch_sac_training_v4"
    payload["pre_tuning_v3_negative_preserved"] = {
        "path": "results/step_30_5_training_v3.json",
        "sha256": sha256(ROOT / "results/step_30_5_training_v3.json"),
    }
    payload["bounded_tuning_complete"] = True
    payload["acceptance_checks"]["all_reached_80_percent"] = all(value is not None for value in qualified_steps)
    payload["aggregate"]["median_steps_to_80_percent"] = (
        float(np.median(qualified_steps)) if all(value is not None for value in qualified_steps) else None
    )
    payload["accepted"] = all(payload["acceptance_checks"].values())
    payload["status"] = "accepted" if payload["accepted"] else "rejected"
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        "STEP_30_5_V4_TUNED_CONFIRMATION: "
        f"{'PASS' if payload['accepted'] else 'FAIL'} (steps80={qualified_steps}, sealed closed)"
    )
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
