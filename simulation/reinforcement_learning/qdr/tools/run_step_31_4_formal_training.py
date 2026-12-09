#!/usr/bin/env python3
"""Run the frozen five-seed Step31.4 formal training with the Step31.3 engine."""

from __future__ import annotations

import json
from pathlib import Path

import run_step_31_3_bounded_development as engine


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROTOCOL = RESULTS / "step_31_4_formal_protocol.json"
PROTOCOL_AUDIT = RESULTS / "step_31_4_formal_protocol_audit.json"
OUTPUT_DIR = RESULTS / "step_31_4_formal_models"
OUTPUT = RESULTS / "step_31_4_formal_training.json"


def main() -> int:
    if OUTPUT.exists() or OUTPUT_DIR.exists():
        raise FileExistsError("Refusing to overwrite Step31.4 formal outputs")
    protocol = json.loads(PROTOCOL.read_text())
    if [row["candidate_id"] for row in protocol["candidates"]] != ["demo_fraction_050"]:
        raise RuntimeError("Step31.4 must contain only the frozen 50% demo candidate")
    if protocol["training_seeds"] != list(range(31_200_000, 31_200_005)):
        raise RuntimeError("Step31.4 formal seed set changed")
    if protocol["online_training"]["environment_steps_per_run"] != 80_000:
        raise RuntimeError("Step31.4 full formal budget changed")
    engine.PROTOCOL = PROTOCOL
    engine.PROTOCOL_AUDIT = PROTOCOL_AUDIT
    engine.OUTPUT_DIR = OUTPUT_DIR
    engine.OUTPUT = OUTPUT
    return_code = engine.main()
    payload = json.loads(OUTPUT.read_text())
    if payload["run_count"] != 5 or payload["candidate_count"] != 1:
        raise RuntimeError("Formal execution did not produce exactly five runs")
    payload.update(
        {
            "schema": "step_31_4_formal_training_v1",
            "status": "five_seed_formal_training_complete_pending_independent_evaluation",
            "formal_configuration_source": "step31_3_frozen_selected_demo_fraction_050",
            "step31_4_formal_training_executed": True,
            "step31_5_sealed_opened": False,
        }
    )
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    aggregate = payload["aggregate_execution"]
    print(
        "STEP_31_4_FORMAL_TRAINING: COMPLETE "
        f"(runs=5, env_steps={aggregate['environment_steps_total']}, "
        f"updates={aggregate['online_gradient_updates_total']}, "
        f"unsafe={aggregate['unsafe_event_count']}, sealed closed)",
        flush=True,
    )
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
