#!/usr/bin/env python3
"""Pure signed side-contact decision logic for Step19.17-v4."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DirectionalForceDecision:
    direction: int
    label: str
    dominant_force_n: float
    imbalance_n: float
    target_offset_m: float


ACTIVATION_FORCE_N = 2.0
IMBALANCE_DEADBAND_N = 0.50
REFERENCE_OFFSET_M = 0.00050


def decide_directional_unload(y_minus_force_n: float, y_plus_force_n: float) -> DirectionalForceDecision:
    """Move away from the dominant guide, or hold the current carried Y pose."""
    y_minus = float(y_minus_force_n)
    y_plus = float(y_plus_force_n)
    if not math.isfinite(y_minus) or not math.isfinite(y_plus):
        raise ValueError("non-finite side-guide force")
    if y_minus < 0.0 or y_plus < 0.0:
        raise ValueError("negative side-guide force norm")
    dominant = max(y_minus, y_plus)
    imbalance = y_minus - y_plus
    if dominant < ACTIVATION_FORCE_N or abs(imbalance) < IMBALANCE_DEADBAND_N:
        return DirectionalForceDecision(0, "hold_y", dominant, imbalance, 0.0)
    if imbalance > 0.0:
        return DirectionalForceDecision(1, "away_from_y_minus", dominant, imbalance, REFERENCE_OFFSET_M)
    return DirectionalForceDecision(-1, "away_from_y_plus", dominant, imbalance, -REFERENCE_OFFSET_M)
