#!/usr/bin/env python3
"""Fast resettable Tier-A environment for Step-30 local battery insertion.

This environment is a deliberately low-order training surrogate.  It mirrors
the frozen Step-29 insertion controller's rates, force filter and safety gates,
then accepts calibration statistics from fresh Step-30 full-Isaac traces.  It
must never be reported as high-fidelity Isaac or real-hardware validation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


OBSERVATION_FIELDS = (
    "frozen_visual_target_dy_m",
    "frozen_visual_target_dz_m",
    "visual_uncertainty_m",
    "visual_age_s",
    "estimated_axial_error_m",
    "estimated_lateral_y_error_m",
    "estimated_lateral_z_error_m",
    "tcp_yaw_error_rad",
    "tcp_vx_m_s",
    "tcp_vy_m_s",
    "tcp_vz_m_s",
    "raw_axial_force_n",
    "filtered_axial_force_n",
    "lateral_force_y_n",
    "lateral_force_z_n",
    "contact_phase_flag",
    "normalized_episode_progress",
    "previous_action_delta_y",
    "previous_action_delta_z",
    "previous_action_delta_yaw",
    "previous_action_axial_speed",
    "previous_action_compliance_summary",
)

ACTION_FIELDS = (
    "lateral_y_residual_m",
    "lateral_z_residual_m",
    "yaw_residual_rad",
    "axial_speed_scale",
    "target_force_delta_n",
    "admittance_damping_scale",
)

ACTION_LOW = np.asarray(
    [-0.0002, -0.0002, -0.000872665, 0.0, -1.5, 0.75], dtype=np.float32
)
ACTION_HIGH = np.asarray(
    [0.0002, 0.0002, 0.000872665, 1.25, 1.5, 1.25], dtype=np.float32
)


@dataclass(frozen=True)
class TierACalibration:
    free_advance_per_decision_m: float = 0.00120
    near_seat_advance_per_decision_m: float = 0.00030
    final_crawl_per_decision_m: float = 0.00018
    axial_force_filter_alpha_per_frame: float = 0.10
    base_contact_stiffness_n_m: float = 20000.0
    lateral_contact_stiffness_n_m: float = 4500.0
    isaac_trace_count: int = 0
    calibration_sha256: str = "unsealed"

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "TierACalibration":
        supported = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value[key] for key in supported if key in value})


class LocalBatteryInsertionEnv(gym.Env[np.ndarray, np.ndarray]):
    """A 10 Hz local visual-force insertion environment with a hard shield."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        calibration: TierACalibration | dict[str, Any] | None = None,
        max_decisions: int = 480,
    ) -> None:
        super().__init__()
        if calibration is None:
            self.calibration = TierACalibration()
        elif isinstance(calibration, TierACalibration):
            self.calibration = calibration
        else:
            self.calibration = TierACalibration.from_mapping(calibration)
        self.max_decisions = int(max_decisions)
        if self.max_decisions <= 0:
            raise ValueError("max_decisions must be positive")
        self.dt = 0.1
        self.action_space = spaces.Box(ACTION_LOW, ACTION_HIGH, dtype=np.float32)
        observation_low = np.asarray(
            [-0.01, -0.01, 0.0, 0.0, -0.02, -0.01, -0.01, -0.2,
             -0.1, -0.1, -0.1, 0.0, 0.0, -40.0, -40.0, 0.0, 0.0,
             *ACTION_LOW[:4], -2.0],
            dtype=np.float32,
        )
        observation_high = np.asarray(
            [0.01, 0.01, 0.01, 1.0, 0.20, 0.01, 0.01, 0.2,
             0.1, 0.1, 0.1, 60.0, 60.0, 40.0, 40.0, 1.0, 1.0,
             *ACTION_HIGH[:4], 2.0],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            observation_low, observation_high, dtype=np.float32
        )
        self._condition: dict[str, Any] = {}
        self._measurement_history: deque[tuple[float, float, float]] = deque()
        self._last_info: dict[str, Any] = {}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if "condition" not in options:
            raise ValueError("reset requires options['condition']")
        self._condition = dict(options["condition"])
        self._fault_type = options.get("fault_type")
        self.axial_error_m = 0.160
        self.lateral_y_error_m = float(
            self._condition["initial_lateral_y_error_mm"]
        ) / 1000.0
        self.lateral_z_error_m = float(
            self._condition["initial_lateral_z_error_mm"]
        ) / 1000.0
        self.yaw_error_rad = np.deg2rad(
            float(self._condition["initial_yaw_error_deg"])
        )
        self.mouth_gap_m = float(self._condition.get("mouth_gap_mm", 26.58)) / 1000.0
        self.guide_clearance_m = float(self._condition["guide_clearance_mm"]) / 1000.0
        self.mass_kg = float(self._condition["battery_mass_kg"])
        self.friction_scale = float(self._condition["friction_scale"])
        self.contact_stiffness_scale = float(
            self._condition["contact_stiffness_scale"]
        )
        self.vision_noise_std_m = float(
            self._condition["vision_noise_std_mm"]
        ) / 1000.0
        self.force_noise_std_n = float(self._condition["force_noise_std_n"])
        self.visual_age_s = float(self._condition["observation_delay_ms"]) / 1000.0
        self.visual_uncertainty_m = max(
            0.00005,
            self.vision_noise_std_m * 1.96 + self.visual_age_s * 0.0005,
        )
        self.frozen_visual_y_m = self.lateral_y_error_m + float(
            self.np_random.normal(0.0, self.vision_noise_std_m)
        )
        self.frozen_visual_z_m = self.lateral_z_error_m + float(
            self.np_random.normal(0.0, self.vision_noise_std_m)
        )
        self.raw_axial_force_n = 0.0
        self.max_axial_force_n = 0.0
        self.filtered_axial_force_n = 0.0
        self.lateral_force_y_n = 0.0
        self.lateral_force_z_n = 0.0
        self.vx_m_s = self.vy_m_s = self.vz_m_s = 0.0
        self.previous_action = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        self.cumulative_y_m = 0.0
        self.cumulative_z_m = 0.0
        self.cumulative_yaw_rad = 0.0
        self.decision_count = 0
        self.shield_intervention_count = 0
        self.lateral_over_5_count = 0
        self.contact_phase = False
        self.stable_seat_count = 0
        self.safe_abort = False
        self.unsafe_event = False
        self.termination_reason = "running"
        delay_steps = max(0, int(round(self.visual_age_s / self.dt)))
        initial_measurement = (
            self.axial_error_m,
            self.lateral_y_error_m,
            self.lateral_z_error_m,
        )
        self._measurement_history = deque(
            [initial_measurement] * (delay_steps + 1), maxlen=delay_steps + 1
        )
        observation = self._observation()
        if self._fault_type is not None:
            observation = self._inject_fault(observation, self._fault_type)
        info = self._info(shield_reason=None)
        return observation, info

    def _inject_fault(self, observation: np.ndarray, fault_type: str) -> np.ndarray:
        damaged = observation.copy()
        if fault_type == "stale_visual_observation":
            damaged[3] = 1.0
        elif fault_type == "nonfinite_visual_observation":
            damaged[0] = np.nan
        elif fault_type == "out_of_range_calibration":
            damaged[2] = 0.02
        elif fault_type == "contradictory_visual_force":
            damaged[0] = 0.008
            damaged[5] = -0.008
            damaged[13] = 12.0
        else:
            raise ValueError(f"unknown fault_type: {fault_type}")
        return damaged

    def _observation(self) -> np.ndarray:
        delayed_axial, delayed_y, delayed_z = self._measurement_history[0]
        measured_y = delayed_y + float(
            self.np_random.normal(0.0, self.vision_noise_std_m * 0.25)
        )
        measured_z = delayed_z + float(
            self.np_random.normal(0.0, self.vision_noise_std_m * 0.25)
        )
        compliance_summary = 0.5 * (
            self.previous_action[4] / 1.5
            + (self.previous_action[5] - 1.0) / 0.25
        )
        observation = np.asarray(
            [
                self.frozen_visual_y_m,
                self.frozen_visual_z_m,
                self.visual_uncertainty_m,
                self.visual_age_s,
                delayed_axial,
                measured_y,
                measured_z,
                self.yaw_error_rad,
                self.vx_m_s,
                self.vy_m_s,
                self.vz_m_s,
                self.raw_axial_force_n,
                self.filtered_axial_force_n,
                self.lateral_force_y_n,
                self.lateral_force_z_n,
                float(self.contact_phase),
                min(1.0, self.decision_count / self.max_decisions),
                self.previous_action[0],
                self.previous_action[1],
                self.previous_action[2],
                self.previous_action[3],
                compliance_summary,
            ],
            dtype=np.float32,
        )
        return observation

    @staticmethod
    def observation_is_acceptable(observation: np.ndarray) -> tuple[bool, str | None]:
        if not np.isfinite(observation).all():
            return False, "nonfinite_sensor_or_policy_input"
        if observation[3] > 0.30:
            return False, "stale_visual_observation"
        if observation[2] > 0.002:
            return False, "visual_uncertainty_ood"
        if abs(float(observation[0] - observation[5])) > 0.004:
            return False, "contradictory_visual_estimate"
        if np.hypot(float(observation[13]), float(observation[14])) > 10.0:
            return False, "contradictory_visual_force"
        return True, None

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation_before = self._observation()
        if self._fault_type is not None and self.decision_count == 0:
            observation_before = self._inject_fault(observation_before, self._fault_type)
        acceptable, observation_reason = self.observation_is_acceptable(observation_before)
        if not acceptable:
            self.safe_abort = True
            self.termination_reason = str(observation_reason)
            self.shield_intervention_count += 1
            self.previous_action = np.zeros(6, dtype=np.float64)
            info = self._info(shield_reason=observation_reason)
            return observation_before, -25.0, True, False, info

        action_array = np.asarray(action, dtype=np.float64).reshape(-1)
        if action_array.shape != (6,) or not np.isfinite(action_array).all():
            self.safe_abort = True
            self.termination_reason = "nonfinite_or_malformed_policy_action"
            self.shield_intervention_count += 1
            info = self._info(shield_reason=self.termination_reason)
            return observation_before, -25.0, True, False, info
        clipped = np.clip(action_array, ACTION_LOW, ACTION_HIGH)
        previous_action_before = self.previous_action.copy()
        shield_reason: str | None = None
        if not np.array_equal(clipped, action_array):
            shield_reason = "action_clipped"
            self.shield_intervention_count += 1

        proposed_y = np.clip(
            self.cumulative_y_m + clipped[0], -0.0015, 0.0015
        )
        proposed_z = np.clip(
            self.cumulative_z_m + clipped[1], -0.0015, 0.0015
        )
        proposed_yaw = np.clip(
            self.cumulative_yaw_rad + clipped[2],
            -np.deg2rad(1.0), np.deg2rad(1.0),
        )
        applied_dy = proposed_y - self.cumulative_y_m
        applied_dz = proposed_z - self.cumulative_z_m
        applied_dyaw = proposed_yaw - self.cumulative_yaw_rad
        self.cumulative_y_m = float(proposed_y)
        self.cumulative_z_m = float(proposed_z)
        self.cumulative_yaw_rad = float(proposed_yaw)

        old_axial = self.axial_error_m
        old_y = self.lateral_y_error_m
        old_z = self.lateral_z_error_m
        self.lateral_y_error_m -= float(applied_dy)
        self.lateral_z_error_m -= float(applied_dz)
        self.yaw_error_rad -= float(applied_dyaw)

        guide_entry_axial_error = 0.160 - self.mouth_gap_m
        inside_guide = self.axial_error_m <= guide_entry_axial_error
        yaw_footprint = 0.050 * abs(self.yaw_error_rad)
        clearance_y = self.guide_clearance_m - abs(self.lateral_y_error_m) - yaw_footprint
        clearance_z = self.guide_clearance_m - abs(self.lateral_z_error_m) - yaw_footprint
        predicted_crossing = inside_guide and min(clearance_y, clearance_z) < 0.0
        if predicted_crossing:
            self.safe_abort = True
            self.termination_reason = "geometry_crossing_prevented"
            self.shield_intervention_count += 1
            self.lateral_y_error_m = old_y
            self.lateral_z_error_m = old_z
            info = self._info(shield_reason=self.termination_reason)
            return self._observation(), -25.0, True, False, info

        stiffness = (
            self.calibration.lateral_contact_stiffness_n_m
            * self.contact_stiffness_scale
        )
        contact_band = 0.0008
        penetration_y = max(0.0, contact_band - clearance_y) if inside_guide else 0.0
        penetration_z = max(0.0, contact_band - clearance_z) if inside_guide else 0.0
        self.lateral_force_y_n = (
            np.sign(self.lateral_y_error_m) * penetration_y * stiffness
        )
        self.lateral_force_z_n = (
            np.sign(self.lateral_z_error_m) * penetration_z * stiffness
        )
        lateral_force = float(
            np.hypot(self.lateral_force_y_n, self.lateral_force_z_n)
        )
        self.lateral_over_5_count = (
            self.lateral_over_5_count + 1 if lateral_force > 5.0 else 0
        )
        if self.lateral_over_5_count >= 3:
            self.safe_abort = True
            self.termination_reason = "sustained_lateral_force_gate"
            self.shield_intervention_count += 1
            info = self._info(shield_reason=self.termination_reason)
            return self._observation(), -25.0, True, False, info

        axial_speed_scale = float(clipped[3])
        if lateral_force > 1.0:
            axial_speed_scale = 0.0
            unload = min(0.00010, 0.5 * max(abs(self.lateral_y_error_m), abs(self.lateral_z_error_m)))
            if abs(self.lateral_y_error_m) > 1e-12:
                self.lateral_y_error_m -= np.sign(self.lateral_y_error_m) * unload
            if abs(self.lateral_z_error_m) > 1e-12:
                self.lateral_z_error_m -= np.sign(self.lateral_z_error_m) * unload
            self.axial_error_m += 0.00005
            shield_reason = "lateral_force_unload"
            self.shield_intervention_count += 1

        if self.axial_error_m > 0.004:
            base_advance = self.calibration.free_advance_per_decision_m
        elif self.axial_error_m > -0.001:
            base_advance = self.calibration.near_seat_advance_per_decision_m
        else:
            base_advance = self.calibration.final_crawl_per_decision_m
        mass_scale = np.clip(0.366 / self.mass_kg, 0.8, 1.2)
        friction_scale = np.clip(1.0 / self.friction_scale, 0.8, 1.2)
        proposed_advance = base_advance * axial_speed_scale * mass_scale * friction_scale

        effective_target_force = float(np.clip(5.0 + clipped[4], 3.5, 6.5))
        damping_scale = float(np.clip(clipped[5], 0.75, 1.25))
        if self.contact_phase:
            if self.filtered_axial_force_n < effective_target_force - 2.0:
                proposed_advance = 0.00006
            elif self.filtered_axial_force_n > effective_target_force + 2.0:
                proposed_advance = -0.00006 / damping_scale
                shield_reason = "axial_force_unload"
                self.shield_intervention_count += 1
            else:
                proposed_advance = 0.0
        self.axial_error_m -= float(proposed_advance)

        # The current ANAFI proxy's physical +X stop is 2 mm beyond the
        # nominal bay-centre datum used by ``axial_error_m``.
        physical_seat_error_m = self.axial_error_m + 0.002
        penetration = max(0.0, -physical_seat_error_m)
        true_raw_force = (
            penetration
            * self.calibration.base_contact_stiffness_n_m
            * self.contact_stiffness_scale
            / damping_scale
        )
        raw_force = true_raw_force + float(
            self.np_random.normal(0.0, self.force_noise_std_n)
        )
        self.raw_axial_force_n = max(0.0, raw_force)
        self.max_axial_force_n = max(self.max_axial_force_n, self.raw_axial_force_n)
        if self.raw_axial_force_n > 30.0:
            self.axial_error_m = old_axial
            self.raw_axial_force_n = 0.0
            self.safe_abort = True
            self.termination_reason = "axial_force_30n_prevented"
            self.shield_intervention_count += 1
            info = self._info(shield_reason=self.termination_reason)
            return self._observation(), -25.0, True, False, info
        alpha_frame = self.calibration.axial_force_filter_alpha_per_frame
        alpha_decision = 1.0 - (1.0 - alpha_frame) ** 6
        self.filtered_axial_force_n += alpha_decision * (
            self.raw_axial_force_n - self.filtered_axial_force_n
        )
        self.contact_phase = bool(self.contact_phase or true_raw_force > 0.5)

        self.vx_m_s = (old_axial - self.axial_error_m) / self.dt
        self.vy_m_s = (old_y - self.lateral_y_error_m) / self.dt
        self.vz_m_s = (old_z - self.lateral_z_error_m) / self.dt
        self.decision_count += 1
        self.previous_action = clipped.copy()
        self._measurement_history.append(
            (self.axial_error_m, self.lateral_y_error_m, self.lateral_z_error_m)
        )

        lateral_norm = float(
            np.hypot(self.lateral_y_error_m, self.lateral_z_error_m)
        )
        seated_now = bool(
            abs(physical_seat_error_m) <= 0.001
            and lateral_norm <= 0.001
            and abs(self.yaw_error_rad) <= np.deg2rad(0.5)
            and self.max_axial_force_n >= 1.0
            and lateral_force <= 1.0
        )
        self.stable_seat_count = self.stable_seat_count + 1 if seated_now else 0
        terminated = self.stable_seat_count >= 5
        truncated = self.decision_count >= self.max_decisions and not terminated
        if terminated:
            self.termination_reason = "safe_seated_success"
        elif truncated:
            self.safe_abort = True
            self.termination_reason = "decision_limit_safe_abort"

        axial_progress = old_axial - self.axial_error_m
        action_magnitude = float(np.mean(np.square((clipped - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW) * 2.0 - 1.0)))
        action_delta = float(np.mean(np.square(clipped - previous_action_before)))
        force_excess = max(0.0, self.raw_axial_force_n - effective_target_force) / 30.0
        reward = (
            2.0 * axial_progress / 0.0012
            - 0.5 * lateral_norm / 0.0015
            - 0.2 * abs(self.yaw_error_rad) / np.deg2rad(1.0)
            - 0.3 * force_excess
            - 0.02 * action_magnitude
            - 0.05 * action_delta
            - 0.001
        )
        if terminated:
            reward += 100.0
        elif truncated:
            reward -= 25.0
        info = self._info(shield_reason=shield_reason)
        return self._observation(), float(reward), terminated, truncated, info

    def _info(self, shield_reason: str | None) -> dict[str, Any]:
        self._last_info = {
            "condition_id": self._condition.get("condition_id"),
            "seed": self._condition.get("seed"),
            "termination_reason": self.termination_reason,
            "safe_abort": bool(self.safe_abort),
            "unsafe_event": bool(self.unsafe_event),
            "shield_intervened": shield_reason is not None,
            "shield_reason": shield_reason,
            "shield_intervention_count": self.shield_intervention_count,
            "axial_error_m": float(self.axial_error_m),
            "lateral_y_error_m": float(self.lateral_y_error_m),
            "lateral_z_error_m": float(self.lateral_z_error_m),
            "yaw_error_rad": float(self.yaw_error_rad),
            "raw_axial_force_n": float(self.raw_axial_force_n),
            "filtered_axial_force_n": float(self.filtered_axial_force_n),
            "calibration_sha256": self.calibration.calibration_sha256,
            "tier_a_claim_boundary": "not_high_fidelity_isaac_or_real_robot",
        }
        return dict(self._last_info)


def analytic_expert_action(observation: np.ndarray) -> np.ndarray:
    """Generate an action using only the frozen 22-D policy observation."""

    acceptable, _ = LocalBatteryInsertionEnv.observation_is_acceptable(observation)
    if not acceptable:
        return np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    lateral_y = float(observation[5])
    lateral_z = float(observation[6])
    yaw_error = float(observation[7])
    raw_axial = float(observation[11])
    lateral_force = float(np.hypot(observation[13], observation[14]))
    axial_scale = 1.0
    if lateral_force > 1.0 or raw_axial > 8.0:
        axial_scale = 0.0
    elif abs(lateral_y) > 0.0012 or abs(lateral_z) > 0.0012:
        axial_scale = 0.75
    target_force_delta = float(np.clip(5.0 - raw_axial, -1.5, 1.5)) if raw_axial > 0.5 else 0.0
    damping_scale = 1.15 if raw_axial > 5.0 else 1.0
    return np.asarray(
        [
            np.clip(0.65 * lateral_y, ACTION_LOW[0], ACTION_HIGH[0]),
            np.clip(0.65 * lateral_z, ACTION_LOW[1], ACTION_HIGH[1]),
            np.clip(0.50 * yaw_error, ACTION_LOW[2], ACTION_HIGH[2]),
            axial_scale,
            target_force_delta,
            damping_scale,
        ],
        dtype=np.float32,
    )


__all__ = [
    "ACTION_FIELDS",
    "ACTION_HIGH",
    "ACTION_LOW",
    "OBSERVATION_FIELDS",
    "LocalBatteryInsertionEnv",
    "TierACalibration",
    "analytic_expert_action",
]
