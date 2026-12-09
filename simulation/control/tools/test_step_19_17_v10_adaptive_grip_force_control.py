#!/usr/bin/env python3
"""Deterministic contract tests for the Step19.17-v10 supervisor."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10_adaptive_grip_force_control as control  # noqa: E402


def advance(state, wall, slip, steps=1):
    decision = None
    for _ in range(steps):
        decision = control.update_adaptive_grip(wall, slip, state)
        state = decision.state
    return decision


def main() -> int:
    checks: list[tuple[str, bool]] = []
    state = control.AdaptiveGripState()
    decision = advance(state, control.WALL_FORCE_ENTER_N - 0.01, 0.0, 100)
    checks.append(("low_wall_keeps_50n", decision.state.force_n == 50.0))

    state = control.AdaptiveGripState()
    decision = advance(state, control.WALL_FORCE_ENTER_N, 0.0, 2)
    checks.append(("sustain_required", decision.state.force_n == 50.0))
    decision = advance(decision.state, control.WALL_FORCE_ENTER_N, 0.0)
    checks.append(("third_step_reduces_to_45n", decision.state.force_n == 45.0))
    checks.append(("real_command_requested", decision.command_required))

    state = decision.state
    decision = advance(state, 3.0, 0.0, control.DECREMENT_COOLDOWN_STEPS)
    checks.append(("cooldown_blocks_repeat", decision.state.force_n == 45.0))
    decision = advance(decision.state, 3.0, 0.0, 3)
    checks.append(("second_reduction_after_cooldown", decision.state.force_n == 40.0))
    decision = advance(decision.state, 3.0, 0.0, 2 * control.DECREMENT_COOLDOWN_STEPS + 10)
    checks.append(("minimum_force_is_35n", decision.state.force_n == 35.0))

    decision = control.update_adaptive_grip(3.0, control.SLIP_RECOVERY_M, decision.state)
    checks.append(("absolute_slip_restores_50n", decision.state.force_n == 50.0))
    checks.append(("recovery_latched", decision.state.recovery_latched))
    checks.append(("recovery_command_requested", decision.command_required))
    decision = advance(decision.state, 5.0, 0.0, 200)
    checks.append(("latched_force_never_reduces", decision.state.force_n == 50.0))

    state = control.AdaptiveGripState(previous_slip_m=0.0002, force_n=40.0)
    decision = control.update_adaptive_grip(
        0.0,
        0.0002 + control.SLIP_RATE_RECOVERY_M_PER_STEP,
        state,
    )
    checks.append(("slip_rate_restores_50n", decision.state.force_n == 50.0))

    invalid_rejected = 0
    for wall, slip in ((-1.0, 0.0), (0.0, -1.0), (float("nan"), 0.0)):
        try:
            control.update_adaptive_grip(wall, slip, control.AdaptiveGripState())
        except ValueError:
            invalid_rejected += 1
    checks.append(("invalid_observations_fail_closed", invalid_rejected == 3))

    passed = all(ok for _, ok in checks)
    for name, ok in checks:
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
    print(f"STEP_19_17_V10_CONTROL_TEST: {'PASS' if passed else 'FAIL'} ({sum(ok for _, ok in checks)}/{len(checks)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

