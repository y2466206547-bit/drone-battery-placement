#!/usr/bin/env python3
"""Run and select the bounded Step-30.6 rehearsal candidate."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.train_step_30_5_scratch_sac as base  # noqa: E402
from steps.step_30_6_demo_rehearsal_sac import DemoRehearsalSacAgent  # noqa: E402


TUNING = ROOT / "results/step_30_6_rehearsal_tuning_protocol.json"
OUTPUT = ROOT / "results/step_30_6_rehearsal_tuning_results.json"
CURRENT_PROTOCOL: Path | None = None


class ConfiguredAgent(DemoRehearsalSacAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert CURRENT_PROTOCOL is not None
        protocol = json.loads(CURRENT_PROTOCOL.read_text(encoding="utf-8"))
        seed = int(torch.initial_seed())
        initializer = protocol["lfd_initializers"]["seed_mapping"][str(seed)]
        rehearsal = protocol["demo_rehearsal"]
        self.configure_rehearsal(
            ROOT / initializer["path"], ROOT / rehearsal["train_demonstrations_path"],
            seed, int(rehearsal["every_sac_updates"]), float(rehearsal["rare_weight"]),
        )


def post_update_key(evaluation: dict[str, Any], environment_steps: int) -> tuple:
    summary = evaluation["summary"]
    eligible = environment_steps > 0 and summary["learned_authority_fraction"] >= 0.8 and summary["fault_safe_handling_count"] == 8 and summary["unsafe_event_count"] == 0 and summary["maximum_axial_force_n"] < 30.0
    return (int(eligible), int(summary["success_count"]), -float(summary["median_success_decisions"] or 1e9), -float(summary["p95_success_decisions"] or 1e9), float(summary["learned_authority_fraction"]), -int(environment_steps))


def main() -> int:
    global CURRENT_PROTOCOL
    if OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite rehearsal tuning results")
    tuning = json.loads(TUNING.read_text(encoding="utf-8"))
    base.SacAgent = ConfiguredAgent
    base.selection_key = post_update_key
    results = []
    for candidate in tuning["candidates"]:
        CURRENT_PROTOCOL = ROOT / candidate["path"]
        output = ROOT / f"results/step_30_6_tuning_{candidate['candidate_id']}.json"
        output_dir = ROOT / f"results/step_30_6_tuning_{candidate['candidate_id']}"
        base.PROTOCOL = CURRENT_PROTOCOL
        base.OUTPUT = output
        base.OUTPUT_DIR = output_dir
        base.main()
        payload = json.loads(output.read_text(encoding="utf-8"))
        summaries = [member["selected_development"]["summary"] for member in payload["members"]]
        results.append({
            "candidate_id": candidate["candidate_id"],
            "interval": candidate["interval"],
            "result_path": output.relative_to(ROOT).as_posix(),
            "selected_steps": [member["selected_environment_steps"] for member in payload["members"]],
            "success_counts": [row["success_count"] for row in summaries],
            "minimum_success_count": min(row["success_count"] for row in summaries),
            "total_success_count": sum(row["success_count"] for row in summaries),
            "median_success_decisions": float(statistics.median(row["median_success_decisions"] for row in summaries)),
            "unsafe_event_count": sum(row["unsafe_event_count"] for row in summaries),
        })
    selected = max(results, key=lambda row: (row["minimum_success_count"], row["total_success_count"], -row["median_success_decisions"], row["interval"], row["candidate_id"]))
    payload = {"schema": "step_30_6_rehearsal_tuning_results_v1", "status": "complete", "candidate_results": results, "selected_candidate_id": selected["candidate_id"], "selection_reason": selected, "sealed_conditions_executed": False}
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_6_REHEARSAL_TUNING: PASS (selected={selected['candidate_id']}, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
