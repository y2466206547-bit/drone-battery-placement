#!/usr/bin/env python3
"""Stateful temporal safety gate for visual shadow recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TemporalShadowGate:
    """Reject unsafe timing while never applying a correction to control."""

    max_age_s: float = 0.150
    max_future_lead_s: float = 0.005
    max_consecutive_drops: int = 2
    recovery_valid_frames: int = 3
    max_suggestion_jump_m: float = 0.0015

    def __post_init__(self) -> None:
        self.last_sequence_id: int | None = None
        self.last_observation_timestamp_s: float | None = None
        self.last_valid_suggestion_yz_m: np.ndarray | None = None
        self.consecutive_drops = 0
        self.consecutive_valid = 0

    @staticmethod
    def _zero_control_contract() -> dict[str, Any]:
        return {
            "applied_to_control": False,
            "applied_control_correction_world_m": [0.0, 0.0, 0.0],
        }

    def _reject(
        self,
        *,
        state: str,
        reason: str,
        sequence_id: int,
        now_s: float,
        age_s: float | None,
    ) -> dict[str, Any]:
        self.consecutive_valid = 0
        return {
            "sequence_id": sequence_id,
            "now_s": round(float(now_s), 6),
            "observation_age_ms": (
                None if age_s is None else round(float(age_s) * 1000.0, 3)
            ),
            "state": state,
            "temporally_accepted": False,
            "would_forward_shadow_recommendation": False,
            "reason": reason,
            "consecutive_valid": self.consecutive_valid,
            "consecutive_drops": self.consecutive_drops,
            **self._zero_control_contract(),
        }

    def process(
        self,
        *,
        now_s: float,
        sequence_id: int,
        observation_timestamp_s: float | None,
        recommendation: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Process one arrival, dropout, or delayed observation."""

        if self.last_sequence_id is not None and sequence_id <= self.last_sequence_id:
            return self._reject(
                state="rejected_out_of_order_sequence",
                reason="sequence_not_strictly_increasing",
                sequence_id=sequence_id,
                now_s=now_s,
                age_s=(
                    None
                    if observation_timestamp_s is None
                    else now_s - observation_timestamp_s
                ),
            )

        self.last_sequence_id = sequence_id
        if observation_timestamp_s is None or recommendation is None:
            self.consecutive_drops += 1
            state = (
                "rejected_dropout_grace"
                if self.consecutive_drops <= self.max_consecutive_drops
                else "rejected_dropout_limit"
            )
            return self._reject(
                state=state,
                reason="observation_missing",
                sequence_id=sequence_id,
                now_s=now_s,
                age_s=None,
            )

        age_s = float(now_s - observation_timestamp_s)
        if age_s < -self.max_future_lead_s:
            self.consecutive_drops = 0
            return self._reject(
                state="rejected_future_timestamp",
                reason="observation_timestamp_in_future",
                sequence_id=sequence_id,
                now_s=now_s,
                age_s=age_s,
            )
        if age_s > self.max_age_s:
            self.consecutive_drops = 0
            return self._reject(
                state="rejected_stale",
                reason="observation_too_old",
                sequence_id=sequence_id,
                now_s=now_s,
                age_s=age_s,
            )
        if (
            self.last_observation_timestamp_s is not None
            and observation_timestamp_s <= self.last_observation_timestamp_s
        ):
            self.consecutive_drops = 0
            return self._reject(
                state="rejected_out_of_order_timestamp",
                reason="observation_timestamp_not_strictly_increasing",
                sequence_id=sequence_id,
                now_s=now_s,
                age_s=age_s,
            )
        if not isinstance(recommendation, dict) or not bool(
            recommendation.get("accepted_for_future_contact_free_use", False)
        ):
            self.consecutive_drops = 0
            return self._reject(
                state="rejected_spatial_gate",
                reason="spatial_shadow_recommendation_rejected",
                sequence_id=sequence_id,
                now_s=now_s,
                age_s=age_s,
            )

        try:
            suggestion = np.asarray(
                recommendation["suggested_correction_world_m"], dtype=float
            )
        except (KeyError, TypeError, ValueError):
            suggestion = np.asarray([])
        if suggestion.shape != (3,) or not np.all(np.isfinite(suggestion)):
            self.consecutive_drops = 0
            return self._reject(
                state="rejected_nonfinite_suggestion",
                reason="suggestion_not_finite_xyz",
                sequence_id=sequence_id,
                now_s=now_s,
                age_s=age_s,
            )
        jump_m = 0.0
        if self.last_valid_suggestion_yz_m is not None:
            jump_m = float(
                np.linalg.norm(
                    suggestion[1:] - self.last_valid_suggestion_yz_m
                )
            )
            if jump_m > self.max_suggestion_jump_m:
                if self.consecutive_valid < self.recovery_valid_frames:
                    # A renderer/camera startup sample can be an outlier.
                    # Rebase the recovery candidate but still reject this
                    # discontinuous frame; three subsequent consistent frames
                    # remain mandatory before anything may be forwarded.
                    self.last_observation_timestamp_s = float(
                        observation_timestamp_s
                    )
                    self.last_valid_suggestion_yz_m = suggestion[1:].copy()
                self.consecutive_drops = 0
                return self._reject(
                    state="rejected_suggestion_jump",
                    reason="suggestion_jump_exceeds_limit",
                    sequence_id=sequence_id,
                    now_s=now_s,
                    age_s=age_s,
                )

        self.last_observation_timestamp_s = float(observation_timestamp_s)
        self.last_valid_suggestion_yz_m = suggestion[1:].copy()
        self.consecutive_drops = 0
        self.consecutive_valid += 1
        recovered = self.consecutive_valid >= self.recovery_valid_frames
        state = "tracking_shadow" if recovered else "recovering_shadow"
        return {
            "sequence_id": sequence_id,
            "now_s": round(float(now_s), 6),
            "observation_age_ms": round(age_s * 1000.0, 3),
            "state": state,
            "temporally_accepted": recovered,
            "would_forward_shadow_recommendation": recovered,
            "reason": (
                "temporal_gates_passed"
                if recovered
                else "waiting_for_consecutive_valid_frames"
            ),
            "suggestion_jump_mm": round(jump_m * 1000.0, 4),
            "consecutive_valid": self.consecutive_valid,
            "consecutive_drops": self.consecutive_drops,
            **self._zero_control_contract(),
        }
