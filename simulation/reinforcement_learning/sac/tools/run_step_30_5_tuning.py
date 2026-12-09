#!/usr/bin/env python3
"""Execute the three frozen Step-30.5 tuning candidates."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools.train_step_30_5_scratch_sac as base  # noqa: E402


TUNING_PROTOCOL = ROOT / "results/step_30_5_tuning_protocol.json"
SUMMARY = ROOT / "results/step_30_5_tuning_results.json"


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
        int(eligible),
        int(summary["success_count"]),
        float(summary["learned_authority_fraction"]),
        -float(median if median is not None else 1e9),
        -float(summary["maximum_axial_force_n"]),
        -int(environment_steps),
    )


def qualified_step(member: dict) -> int | None:
    return next(
        (
            int(row["environment_steps"])
            for row in member["evaluation_history"]
            if row["success_count"] >= 26 and row["learned_authority_fraction"] >= 0.8
        ),
        None,
    )


def main() -> int:
    if SUMMARY.exists():
        raise FileExistsError("Refusing to overwrite Step-30.5 tuning summary")
    tuning = json.loads(TUNING_PROTOCOL.read_text(encoding="utf-8"))
    candidate_results = []
    base.selection_key = eligibility_first_key
    for candidate in tuning["candidates"]:
        candidate_id = candidate["candidate_id"]
        output = ROOT / f"results/step_30_5_tuning_{candidate_id}.json"
        output_dir = ROOT / f"results/step_30_5_tuning_{candidate_id}"
        if output.exists() or output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite tuning candidate {candidate_id}")
        base.PROTOCOL = ROOT / candidate["protocol_path"]
        base.OUTPUT = output
        base.OUTPUT_DIR = output_dir
        base.main()
        result = json.loads(output.read_text(encoding="utf-8"))
        steps = [qualified_step(member) for member in result["members"]]
        for member, step in zip(result["members"], steps):
            member["steps_to_joint_success_and_authority"] = step
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        finite = [value for value in steps if value is not None]
        selected = [member["selected_development"]["summary"] for member in result["members"]]
        candidate_results.append(
            {
                "candidate_id": candidate_id,
                "result_path": output.relative_to(ROOT).as_posix(),
                "qualified_seed_count": len(finite),
                "steps_to_qualification": steps,
                "median_steps_to_qualification": float(statistics.median(finite)) if finite else None,
                "minimum_selected_authority": min(row["learned_authority_fraction"] for row in selected),
                "total_selected_success": sum(row["success_count"] for row in selected),
                "unsafe_event_count": sum(member["training_execution"]["unsafe_event_count"] for member in result["members"]),
                "update_every_environment_steps": candidate["update_every_environment_steps"],
                "learning_rate": candidate["learning_rate"],
            }
        )
    def selection_key(row: dict) -> tuple:
        median = row["median_steps_to_qualification"]
        return (
            row["qualified_seed_count"],
            -float(median if median is not None else 1e9),
            row["minimum_selected_authority"],
            row["total_selected_success"],
            -1.0 / row["update_every_environment_steps"],
            -row["learning_rate"],
            row["candidate_id"],
        )
    selected = max(candidate_results, key=selection_key)
    payload = {
        "schema": "step_30_5_tuning_results_v1",
        "status": "complete_candidate_selected",
        "sealed_conditions_executed": False,
        "candidate_results": candidate_results,
        "selected_candidate_id": selected["candidate_id"],
        "selection_rule": tuning["selection_rule"],
        "selection_reason": selected,
    }
    SUMMARY.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"STEP_30_5_TUNING: PASS (selected={selected['candidate_id']}, sealed closed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
