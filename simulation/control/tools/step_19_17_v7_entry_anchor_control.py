#!/usr/bin/env python3
"""Pure entry-anchored bounded force bias for Step19.17-v7."""

from __future__ import annotations

from dataclasses import dataclass
import math


ENTER_FORCE_N = 2.0
IMBALANCE_DEADBAND_N = 0.50
EXIT_FORCE_N = 0.75
EXIT_DWELL_STEPS = 4
BIAS_TARGET_FORCE_N = 0.50
BIAS_GAIN_M_PER_N = 0.000015
MIN_BIAS_STEP_M = 0.000020
MAX_BIAS_STEP_M = 0.000080
MAX_ABS_BIAS_M = 0.00030
EXTRACT_IK_POSITION_TOLERANCE_M = 0.000010
ACTIVE_AXIAL_STEP_M = 0.000080


@dataclass(frozen=True)
class EntryAnchorState:
    direction: int = 0
    below_exit_steps: int = 0
    bias_m: float = 0.0


@dataclass(frozen=True)
class EntryAnchorDecision:
    state: EntryAnchorState
    label: str
    bias_delta_m: float
    slow_axial: bool


def update_entry_anchor_bias(
    y_minus_force_n: float,
    y_plus_force_n: float,
    state: EntryAnchorState,
) -> EntryAnchorDecision:
    y_minus = float(y_minus_force_n)
    y_plus = float(y_plus_force_n)
    if not math.isfinite(y_minus) or not math.isfinite(y_plus) or y_minus < 0.0 or y_plus < 0.0:
        raise ValueError("invalid side-guide force")
    if state.direction not in (-1, 0, 1) or not isinstance(state.below_exit_steps, int) or state.below_exit_steps < 0:
        raise ValueError("invalid entry-anchor state")
    if not math.isfinite(state.bias_m) or abs(state.bias_m) > MAX_ABS_BIAS_M + 1e-12:
        raise ValueError("invalid or out-of-budget entry-anchor bias")
    imbalance = y_minus - y_plus
    enter_minus = y_minus >= ENTER_FORCE_N and imbalance >= IMBALANCE_DEADBAND_N
    enter_plus = y_plus >= ENTER_FORCE_N and -imbalance >= IMBALANCE_DEADBAND_N
    direction = state.direction
    below = state.below_exit_steps
    if direction == 0:
        if enter_minus:
            direction, below = 1, 0
        elif enter_plus:
            direction, below = -1, 0
    elif direction == 1 and enter_plus:
        direction, below = -1, 0
    elif direction == -1 and enter_minus:
        direction, below = 1, 0
    active_force = y_minus if direction == 1 else y_plus if direction == -1 else 0.0
    delta = 0.0
    if direction != 0:
        if active_force <= EXIT_FORCE_N:
            below += 1
            if below >= EXIT_DWELL_STEPS:
                direction, below = 0, 0
        else:
            below = 0
            magnitude = max(
                MIN_BIAS_STEP_M,
                min(MAX_BIAS_STEP_M, BIAS_GAIN_M_PER_N * max(0.0, active_force - BIAS_TARGET_FORCE_N)),
            )
            requested = direction * magnitude
            bounded = max(-MAX_ABS_BIAS_M, min(MAX_ABS_BIAS_M, state.bias_m + requested))
            delta = bounded - state.bias_m
    next_state = EntryAnchorState(direction=direction, below_exit_steps=below, bias_m=state.bias_m + delta)
    label = "away_from_y_minus" if direction == 1 else "away_from_y_plus" if direction == -1 else "hold_entry_bias"
    return EntryAnchorDecision(next_state, label, delta, direction != 0)
