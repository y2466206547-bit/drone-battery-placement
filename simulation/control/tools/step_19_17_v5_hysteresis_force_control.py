#!/usr/bin/env python3
"""Pure stateful side-contact hysteresis logic for Step19.17-v5."""

from __future__ import annotations

from dataclasses import dataclass
import math


ENTER_FORCE_N = 2.0
IMBALANCE_DEADBAND_N = 0.50
EXIT_FORCE_N = 0.75
EXIT_DWELL_STEPS = 8
REFERENCE_OFFSET_M = 0.00050


@dataclass(frozen=True)
class HysteresisState:
    direction: int = 0
    below_exit_steps: int = 0


@dataclass(frozen=True)
class HysteresisDecision:
    state: HysteresisState
    label: str
    dominant_force_n: float
    imbalance_n: float
    target_offset_m: float


def _validate(y_minus_force_n: float, y_plus_force_n: float, state: HysteresisState) -> tuple[float, float]:
    y_minus = float(y_minus_force_n)
    y_plus = float(y_plus_force_n)
    if not math.isfinite(y_minus) or not math.isfinite(y_plus):
        raise ValueError("non-finite side-guide force")
    if y_minus < 0.0 or y_plus < 0.0:
        raise ValueError("negative side-guide force norm")
    if state.direction not in (-1, 0, 1):
        raise ValueError("invalid hysteresis direction")
    if not isinstance(state.below_exit_steps, int) or state.below_exit_steps < 0:
        raise ValueError("invalid hysteresis dwell counter")
    return y_minus, y_plus


def update_hysteretic_unload(
    y_minus_force_n: float,
    y_plus_force_n: float,
    state: HysteresisState,
) -> HysteresisDecision:
    """Update a signed unload latch from y-minus/y-plus force norms.

    Positive direction moves away from the y-minus guide; negative direction
    moves away from the y-plus guide.  A strong opposite-side observation may
    switch the latch immediately, while release requires a sustained low force.
    """
    y_minus, y_plus = _validate(y_minus_force_n, y_plus_force_n, state)
    imbalance = y_minus - y_plus
    dominant = max(y_minus, y_plus)

    enter_minus = y_minus >= ENTER_FORCE_N and imbalance >= IMBALANCE_DEADBAND_N
    enter_plus = y_plus >= ENTER_FORCE_N and -imbalance >= IMBALANCE_DEADBAND_N
    direction = state.direction
    below = state.below_exit_steps

    if direction == 0:
        if enter_minus:
            direction, below = 1, 0
        elif enter_plus:
            direction, below = -1, 0
        else:
            below = 0
    elif direction == 1:
        if enter_plus:
            direction, below = -1, 0
        elif y_minus <= EXIT_FORCE_N:
            below += 1
            if below >= EXIT_DWELL_STEPS:
                direction, below = 0, 0
        else:
            below = 0
    else:
        if enter_minus:
            direction, below = 1, 0
        elif y_plus <= EXIT_FORCE_N:
            below += 1
            if below >= EXIT_DWELL_STEPS:
                direction, below = 0, 0
        else:
            below = 0

    next_state = HysteresisState(direction=direction, below_exit_steps=below)
    if direction == 1:
        label, offset = "away_from_y_minus", REFERENCE_OFFSET_M
    elif direction == -1:
        label, offset = "away_from_y_plus", -REFERENCE_OFFSET_M
    else:
        label, offset = "hold_y", 0.0
    return HysteresisDecision(next_state, label, dominant, imbalance, offset)
