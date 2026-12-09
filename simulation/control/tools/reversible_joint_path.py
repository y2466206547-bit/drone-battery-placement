#!/usr/bin/env python3
"""Joint-path recorder used by Step 22 to return on the same IK branch."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ReversibleJointPath:
    """Record an outbound joint path and expose it in exact reverse order."""

    minimum_record_delta_rad: float = 1.0e-7
    samples: list[np.ndarray] = field(default_factory=list)
    replay_index: int | None = None

    def begin(self, joint_positions: np.ndarray) -> None:
        sample = self._sample(joint_positions)
        self.samples = [sample]
        self.replay_index = None

    def record(self, joint_positions: np.ndarray, *, force: bool = False) -> None:
        sample = self._sample(joint_positions)
        if not self.samples:
            self.begin(sample)
            return
        if force or (
            float(np.max(np.abs(sample - self.samples[-1])))
            >= self.minimum_record_delta_rad
        ):
            if np.array_equal(sample, self.samples[-1]):
                return
            self.samples.append(sample)

    def start_replay(self, joint_positions: np.ndarray) -> None:
        self.record(joint_positions, force=True)
        if len(self.samples) < 2:
            raise RuntimeError("Cannot replay an observation path with fewer than two samples")
        self.replay_index = len(self.samples) - 1

    @property
    def replay_complete(self) -> bool:
        return self.replay_index is not None and self.replay_index < 0

    @property
    def replay_target(self) -> np.ndarray:
        if self.replay_index is None or self.replay_index < 0:
            raise RuntimeError("The reversible joint path has no active replay target")
        return self.samples[self.replay_index].copy()

    @property
    def start_positions(self) -> np.ndarray:
        if not self.samples:
            raise RuntimeError("The reversible joint path has not been recorded")
        return self.samples[0].copy()

    def acknowledge_target(self, joint_positions: np.ndarray, tolerance_rad: float) -> bool:
        if self.replay_index is None or self.replay_index < 0:
            raise RuntimeError("The reversible joint path is not replaying")
        error = float(
            np.max(
                np.abs(
                    self._sample(joint_positions)
                    - self.samples[self.replay_index]
                )
            )
        )
        if error <= tolerance_rad:
            self.replay_index -= 1
        return self.replay_complete

    def return_error(self, joint_positions: np.ndarray) -> float:
        return float(
            np.max(np.abs(self._sample(joint_positions) - self.start_positions))
        )

    @staticmethod
    def _sample(joint_positions: np.ndarray) -> np.ndarray:
        sample = np.asarray(joint_positions, dtype=float).copy()
        if sample.ndim != 1 or not len(sample) or not np.all(np.isfinite(sample)):
            raise ValueError("Joint positions must be a finite one-dimensional array")
        return sample


def _self_test() -> None:
    """Exercise recording and replay without Isaac Sim."""

    start = np.array([0.1, -0.4, 0.2, 1.0, -0.7, 0.5, -0.2])
    path = ReversibleJointPath()
    path.begin(start)
    delta = np.array([0.3, 0.1, -0.2, 0.25, 0.15, -0.1, 0.2])
    for phase in np.linspace(0.0, 1.0, 151)[1:]:
        path.record(start + phase * delta)
    current = path.samples[-1].copy()
    path.start_replay(current)
    steps = 0
    while not path.replay_complete:
        target = path.replay_target
        current += np.clip(target - current, -0.012, 0.012)
        path.acknowledge_target(current, tolerance_rad=1.0e-9)
        steps += 1
        if steps > 1000:
            raise RuntimeError("Reversible joint path self-test timed out")
    error = path.return_error(current)
    if error > 1.0e-9:
        raise RuntimeError(
            f"Reversible joint path self-test returned with {error:.3e} rad error"
        )
    print(
        "REVERSIBLE_JOINT_PATH_SELF_TEST: SUCCESS "
        f"samples={len(path.samples)} replay_steps={steps} "
        f"return_error_rad={error:.3e}"
    )


if __name__ == "__main__":
    _self_test()
