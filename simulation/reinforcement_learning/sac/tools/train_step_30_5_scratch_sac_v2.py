#!/usr/bin/env python3
"""Run v2 scratch SAC and correct the learning-qualified sample metric."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.train_step_30_5_scratch_sac as base  # noqa: E402


PROTOCOL = ROOT / "results/step_30_5_training_protocol_v2.json"
OUTPUT_DIR = ROOT / "results/step_30_5_scratch_sac_v2"
OUTPUT = ROOT / "results/step_30_5_training_v2.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    base.PROTOCOL = PROTOCOL
    base.OUTPUT_DIR = OUTPUT_DIR
    base.OUTPUT = OUTPUT
    base.main()
    payload = json.loads(OUTPUT.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    minimum_success = int(protocol["development_gates"]["success_count_for_80_percent"])
    minimum_authority = float(
        protocol["development_gates"]["learning_qualified_minimum_authority_fraction"]
    )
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
    payload["schema"] = "step_30_5_scratch_sac_training_v2"
    payload["v1_protocol_failure_preserved"] = {
        "path": "results/step_30_5_v1_protocol_failure.json",
        "sha256": sha256(ROOT / "results/step_30_5_v1_protocol_failure.json"),
    }
    payload["sample_efficiency_metric_corrected_before_model_freeze"] = True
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
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_5_V2_QUALIFIED_METRIC: "
        f"{'PASS' if payload['accepted'] else 'FAIL'} "
        f"(steps80={qualified_steps}, sealed closed)",
        flush=True,
    )
    return 0 if payload["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
