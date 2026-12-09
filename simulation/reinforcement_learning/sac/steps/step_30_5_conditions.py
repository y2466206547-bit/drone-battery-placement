#!/usr/bin/env python3
"""Deterministic condition generation shared by Step-30.5 and Step-30.6."""

from __future__ import annotations

import random
from typing import Any


def sample_supported_condition(seed: int, split: str, index: int) -> dict[str, Any]:
    rng = random.Random(int(seed))

    def uniform(low: float, high: float) -> float:
        return round(rng.uniform(low, high), 9)

    return {
        "condition_id": f"step30_{split}_{index:04d}",
        "seed": int(seed),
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


def training_condition(seed_start: int, index: int, arm: str) -> dict[str, Any]:
    condition = sample_supported_condition(
        seed_start + index, "rl_training", index + 1
    )
    condition["condition_id"] = f"step30_{arm}_shared_training_{index + 1:04d}"
    return condition


__all__ = ["sample_supported_condition", "training_condition"]
