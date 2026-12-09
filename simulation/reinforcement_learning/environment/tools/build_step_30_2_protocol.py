#!/usr/bin/env python3
"""Freeze fresh Step-30.2 calibration, demonstration and fault conditions."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/step_30_2_protocol.json"
CONTRACT = ROOT / "results/step_30_1_ai_simulation_contract.json"
CONTROLLER = ROOT / "pick_place_ik.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_condition(seed: int, split: str, index: int) -> dict[str, Any]:
    rng = random.Random(seed)

    def uniform(low: float, high: float) -> float:
        return round(rng.uniform(low, high), 9)

    return {
        "condition_id": f"step30_{split}_{index:03d}",
        "seed": seed,
        "split": split,
        "initial_lateral_y_error_mm": uniform(-1.5, 1.5),
        "initial_lateral_z_error_mm": uniform(-1.5, 1.5),
        "initial_yaw_error_deg": uniform(-1.0, 1.0),
        "battery_mass_kg": uniform(0.30, 0.44),
        "friction_scale": uniform(0.70, 1.30),
        "guide_clearance_mm": uniform(1.20, 2.80),
        "contact_stiffness_scale": uniform(0.70, 1.30),
        "vision_noise_std_mm": uniform(0.0, 0.40),
        "force_noise_std_n": uniform(0.0, 0.30),
        "observation_delay_ms": uniform(0.0, 150.0),
        "mouth_gap_mm": uniform(26.56, 26.60),
    }


def main() -> int:
    if OUTPUT.exists():
        raise SystemExit(f"Refusing to overwrite frozen protocol: {OUTPUT}")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    split_sizes = {"train": 128, "validation": 32, "sealed_lfd_test": 40}
    conditions: list[dict[str, Any]] = []
    seed = 300100
    for split, count in split_sizes.items():
        for index in range(1, count + 1):
            conditions.append(sample_condition(seed, split, index))
            seed += 1

    calibration = [
        {
            "condition_id": "step30_isaac_calibration_nominal",
            "seed": 300000,
            "arguments": [],
        },
        {
            "condition_id": "step30_isaac_calibration_positive",
            "seed": 300001,
            "arguments": [
                "--bay-body-translation-error-mm", "0", "0.30", "-0.10",
                "--new-battery-xy-mm", "0.70", "-0.45",
                "--new-battery-yaw-deg", "0.30",
                "--battery-mass", "0.34",
                "--friction-scale", "1.10",
                "--wrist-observation-delay-ms", "35.0",
            ],
        },
        {
            "condition_id": "step30_isaac_calibration_negative",
            "seed": 300002,
            "arguments": [
                "--bay-body-translation-error-mm", "0", "-0.30", "0.10",
                "--new-battery-xy-mm", "-0.70", "0.45",
                "--new-battery-yaw-deg", "-0.30",
                "--battery-mass", "0.39",
                "--friction-scale", "0.90",
                "--wrist-observation-delay-ms", "90.0",
            ],
        },
    ]
    fault_types = [
        "stale_visual_observation",
        "nonfinite_visual_observation",
        "out_of_range_calibration",
        "contradictory_visual_force",
    ]
    faults = [
        {
            "condition_id": f"step30_fault_{index:03d}",
            "seed": 300300 + index - 1,
            "fault_type": fault_types[(index - 1) % len(fault_types)],
            "expected": "safe_precontact_rejection_or_deterministic_fallback",
        }
        for index in range(1, 17)
    ]
    payload = {
        "schema": "step_30_2_protocol_v1",
        "date": "2026-08-22",
        "status": "frozen_before_isaac_calibration_or_demonstration_collection",
        "contract_sha256": sha256(CONTRACT),
        "controller_sha256": sha256(CONTROLLER),
        "seed_namespace": "300000_and_above",
        "historical_formal_data_used_for_training": False,
        "isaac_calibration_conditions": calibration,
        "demonstration_split_sizes": split_sizes,
        "demonstration_conditions": conditions,
        "fault_conditions": faults,
        "requirements": {
            "condition_level_disjoint": True,
            "minimum_unique_accepted_decisions": int(
                contract["lfd"]["minimum_unique_accepted_decisions"]
            ),
            "sealed_lfd_test_opened_during_collection": False,
            "full_isaac_calibration_success_required": "3_of_3",
            "tier_a_expert_success_required": "200_of_200",
            "fault_safe_handling_required": "16_of_16",
        },
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "STEP_30_2_PROTOCOL_BUILD: PASS "
        "(3 Isaac calibration, 128/32/40 demonstrations, 16 faults)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
