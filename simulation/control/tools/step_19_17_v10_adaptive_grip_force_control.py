#!/usr/bin/env python3
"""Pure bounded grip-force supervisor for Step19.17-v10.

The supervisor is deliberately independent of Isaac Sim so its state-machine
contract can be tested before any physical run is opened.  It may reduce the
old-pack clamp only after extraction starts.  A slip warning permanently
latches the conservative 50 N command for the rest of that extraction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math


NOMINAL_FORCE_N = 50.0
MINIMUM_FORCE_N = 35.0
FORCE_DECREMENT_N = 5.0
WALL_FORCE_ENTER_N = 2.0
WALL_FORCE_SUSTAIN_STEPS = 3
DECREMENT_COOLDOWN_STEPS = 30
SLIP_RECOVERY_M = 0.0010
SLIP_RATE_RECOVERY_M_PER_STEP = 0.00008


@dataclass(frozen=True)
class AdaptiveGripState:
    force_n: float = NOMINAL_FORCE_N
    high_wall_steps: int = 0
    cooldown_steps: int = 0
    previous_slip_m: float | None = None
    recovery_latched: bool = False
    reduction_count: int = 0
    recovery_count: int = 0


@dataclass(frozen=True)
class AdaptiveGripDecision:
    state: AdaptiveGripState
    command_required: bool
    reason: str
    slip_rate_m_per_step: float


def update_adaptive_grip(
    wall_force_n: float,
    slip_m: float,
    state: AdaptiveGripState,
) -> AdaptiveGripDecision:
    """Advance the fail-safe force supervisor by one extraction step."""
    wall_force_n = float(wall_force_n)
    slip_m = float(slip_m)
    if not math.isfinite(wall_force_n) or wall_force_n < 0.0:
        raise ValueError("wall force must be finite and non-negative")
    if not math.isfinite(slip_m) or slip_m < 0.0:
        raise ValueError("slip must be finite and non-negative")
    if not MINIMUM_FORCE_N <= state.force_n <= NOMINAL_FORCE_N:
        raise ValueError("adaptive grip state force is outside its frozen bounds")

    slip_rate = (
        0.0
        if state.previous_slip_m is None
        else max(0.0, slip_m - state.previous_slip_m)
    )
    slip_risk = (
        slip_m >= SLIP_RECOVERY_M
        or slip_rate >= SLIP_RATE_RECOVERY_M_PER_STEP
    )
    if state.recovery_latched or slip_risk:
        recovery_now = slip_risk and not state.recovery_latched
        next_state = replace(
            state,
            force_n=NOMINAL_FORCE_N,
            high_wall_steps=0,
            cooldown_steps=0,
            previous_slip_m=slip_m,
            recovery_latched=True,
            recovery_count=state.recovery_count + int(recovery_now),
        )
        return AdaptiveGripDecision(
            state=next_state,
            command_required=not math.isclose(state.force_n, NOMINAL_FORCE_N),
            reason="slip_recovery" if recovery_now else "recovery_latched",
            slip_rate_m_per_step=slip_rate,
        )

    high_wall_steps = state.high_wall_steps + 1 if wall_force_n >= WALL_FORCE_ENTER_N else 0
    cooldown_ready = state.cooldown_steps == 0
    cooldown_steps = max(0, state.cooldown_steps - 1)
    force_n = state.force_n
    reduction_count = state.reduction_count
    command_required = False
    reason = "hold"
    if (
        high_wall_steps >= WALL_FORCE_SUSTAIN_STEPS
        and cooldown_ready
        and force_n > MINIMUM_FORCE_N
    ):
        force_n = max(MINIMUM_FORCE_N, force_n - FORCE_DECREMENT_N)
        high_wall_steps = 0
        cooldown_steps = DECREMENT_COOLDOWN_STEPS
        reduction_count += 1
        command_required = True
        reason = "bounded_wall_unload"

    return AdaptiveGripDecision(
        state=replace(
            state,
            force_n=force_n,
            high_wall_steps=high_wall_steps,
            cooldown_steps=cooldown_steps,
            previous_slip_m=slip_m,
            reduction_count=reduction_count,
        ),
        command_required=command_required,
        reason=reason,
        slip_rate_m_per_step=slip_rate,
    )
