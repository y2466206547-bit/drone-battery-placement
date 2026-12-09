#!/usr/bin/env python3
"""Default-off Step-30.7 visual-force SAC integration for the full Isaac task.

This launcher imports the frozen ``pick_place_ik.py`` controller unchanged,
replaces only its controller class with a derived class, and calls the original
``main``.  The learned policy runs at 10 Hz during ``force_insert_new``.  It
receives sensor-derived frozen visual data, FK plus the calibrated grasp
transform, live contact forces and previous action.  Simulation object truth
is not used to construct policy observations.  The original collision,
clearance, force, IK and failure-closure gates retain final authority.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def parse_step_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--step30-7-mode", dest="mode", choices=("analytic", "learned"), required=True)
    parser.add_argument("--step30-7-model-path", dest="model_path", type=Path)
    parser.add_argument("--step30-7-policy-log", dest="policy_log", type=Path, required=True)
    parser.add_argument(
        "--step30-7-fault",
        dest="fault",
        choices=(
            "none",
            "stale_visual_observation",
            "nonfinite_visual_observation",
            "out_of_range_calibration",
            "contradictory_visual_force",
        ),
        default="none",
    )
    parsed, remaining = parser.parse_known_args()
    if parsed.mode == "learned" and parsed.model_path is None:
        parser.error("--step30-7-model-path is required in learned mode")
    return parsed, [sys.argv[0], *remaining]


STEP_ARGS, BASE_ARGV = parse_step_args()
sys.argv = BASE_ARGV

# Importing the frozen entry point parses only its own remaining arguments and
# initializes Isaac Sim, but does not execute its guarded main function.
import pick_place_ik as base  # noqa: E402

import torch  # noqa: E402

from steps.step_30_2_local_insertion_env import (  # noqa: E402
    ACTION_HIGH,
    ACTION_LOW,
    LocalBatteryInsertionEnv,
    analytic_expert_action,
)
from steps.step_30_5_sac_closed_loop import SafetySupervisedSacPolicy  # noqa: E402
from steps.step_30_5_safe_residual_sac import load_sac_actor  # noqa: E402


CANONICAL_MODEL_SEED = 305000
POLICY_HOLD_FRAMES = 6
MAX_DECISIONS = 480
OBSERVATION_Z_THRESHOLD = 12.0
FATAL_SENSOR_REASONS = {
    "nonfinite_sensor_or_policy_input",
    "stale_visual_observation",
    "visual_uncertainty_ood",
    "contradictory_visual_estimate",
    "contradictory_visual_force",
}
INSTANCES: list["Step307Controller"] = []


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quaternion_error_to_target(
    current: np.ndarray, target: np.ndarray, max_angle: float
) -> tuple[np.ndarray, float]:
    """Return a bounded world correction from current to target orientation."""
    current = np.asarray(current, dtype=float)
    current /= np.linalg.norm(current)
    target = np.asarray(target, dtype=float)
    target /= np.linalg.norm(target)
    error = base.quaternion_multiply(target, base.quaternion_conjugate(current))
    error /= np.linalg.norm(error)
    if error[0] < 0.0:
        error = -error
    angle = 2.0 * float(np.arccos(np.clip(error[0], -1.0, 1.0)))
    axis_norm = float(np.linalg.norm(error[1:]))
    if angle < 1e-9 or axis_norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0]), angle
    step = min(angle, float(max_angle))
    axis = error[1:] / axis_norm
    return np.concatenate(([math.cos(step / 2.0)], axis * math.sin(step / 2.0))), angle


class Step307Controller(base.BatterySwapController):
    """Inject frozen visual-force SAC actions into the local insertion state."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.step307_mode = STEP_ARGS.mode
        self.step307_fault = STEP_ARGS.fault
        self.step307_model_path: Path | None = None
        self.step307_model_sha256: str | None = None
        self.step307_policy: SafetySupervisedSacPolicy | None = None
        if self.step307_mode == "learned":
            model_path = STEP_ARGS.model_path
            assert model_path is not None
            if not model_path.is_absolute():
                model_path = ROOT / model_path
            actor, checkpoint = load_sac_actor(model_path)
            if int(checkpoint["seed"]) != CANONICAL_MODEL_SEED:
                raise ValueError(
                    f"Step30.7 requires canonical seed {CANONICAL_MODEL_SEED}, "
                    f"got {checkpoint['seed']}"
                )
            self.step307_policy = SafetySupervisedSacPolicy(
                actor, observation_z_threshold=OBSERVATION_Z_THRESHOLD
            )
            self.step307_model_path = model_path
            self.step307_model_sha256 = sha256(model_path)
        self.step307_previous_action = np.asarray(
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64
        )
        self.step307_held_action = self.step307_previous_action.copy()
        self.step307_cumulative_residual = np.zeros(3, dtype=np.float64)
        self.step307_decision_count = 0
        self.step307_learned_decision_count = 0
        self.step307_fallback_reasons: Counter[str] = Counter()
        self.step307_shield_interventions = 0
        self.step307_rows: list[dict[str, Any]] = []
        self.step307_frozen_visual_yz: np.ndarray | None = None
        self.step307_visual_uncertainty_m: float | None = None
        self.step307_visual_age_s: float | None = None
        self.step307_bay_reference: np.ndarray | None = None
        self.step307_last_tool_center: np.ndarray | None = None
        self.step307_last_estimated_battery: np.ndarray | None = None
        self.step307_fault_injected = False
        self.step307_policy_input_truth_accessed = False
        self.step307_runtime_metadata: dict[str, Any] | None = None
        INSTANCES.append(self)

    def _load_visual_metadata(self) -> dict[str, Any]:
        if self.step307_runtime_metadata is not None:
            return self.step307_runtime_metadata
        runtime_path = base.ARGS.wrist_empty_bay_runtime_output
        if runtime_path is None or not runtime_path.is_file():
            raise RuntimeError("Step30.7 requires the frozen wrist visual runtime log")
        payload = json.loads(runtime_path.read_text(encoding="utf-8"))
        application = payload.get("visual_preentry_application", {})
        frames = payload.get("frames", [])
        if payload.get("ground_truth_accessed") is not False:
            raise RuntimeError("Step30.7 visual runtime is not truth isolated")
        if not application.get("accepted") or not frames:
            raise RuntimeError("Step30.7 visual aggregate was not accepted")
        last = frames[-1]
        age_s = max(
            0.0,
            float(last["simulation_time_s"]) - float(last["observation_timestamp_s"]),
        )
        residuals = [
            float(value)
            for value in application.get("per_tracking_frame_consensus_residual_mm", [])
        ]
        uncertainty_m = max(
            0.00005,
            min(0.002, (max(residuals) if residuals else 0.5) / 1000.0),
        )
        self.step307_runtime_metadata = {
            "path": runtime_path.relative_to(ROOT).as_posix(),
            "sha256": sha256(runtime_path),
            "ground_truth_accessed": False,
            "accepted": True,
            "visual_age_s": age_s,
            "visual_uncertainty_m": uncertainty_m,
            "eligible_tracking_frame_count": int(
                application.get("eligible_tracking_frame_count", 0)
            ),
            "frozen_reference_retained": bool(
                application.get("frozen_world_reference_retained_during_force_insert")
            ),
        }
        return self.step307_runtime_metadata

    def _estimated_battery_from_fk(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Use FK/tool centre and the frozen nominal grasp transform only."""
        tool_center, _, _ = self.gripper.get_tool_center()
        flange_position, flange_orientation = base.get_world_pose(
            base.END_EFFECTOR_PRIM_PATH
        )
        # At grasp close, the controller's nominal battery-minus-tool offset is
        # exactly -BATTERY_GRASP_POINT_OFFSET.  Do not read the DynamicCuboid.
        estimated_battery = (
            np.asarray(tool_center, dtype=float) - base.BATTERY_GRASP_POINT_OFFSET
        )
        return estimated_battery, np.asarray(flange_position), np.asarray(flange_orientation)

    def _policy_observation(self) -> tuple[np.ndarray, dict[str, float]]:
        metadata = self._load_visual_metadata()
        estimated_battery, _, flange_orientation = self._estimated_battery_from_fk()
        if self.step307_bay_reference is None:
            self.step307_bay_reference = np.asarray(
                self.new_bay_reference_position, dtype=float
            ).copy()
            self.step307_bay_reference[1:3] += np.asarray(
                self.visual_preentry_correction_world_m[1:3], dtype=float
            )
        estimated_error = self.step307_bay_reference - estimated_battery
        if self.step307_frozen_visual_yz is None:
            self.step307_frozen_visual_yz = estimated_error[1:3].copy()
            self.step307_visual_uncertainty_m = float(metadata["visual_uncertainty_m"])
            self.step307_visual_age_s = float(metadata["visual_age_s"])
        if self.step307_last_estimated_battery is None:
            velocity = np.zeros(3, dtype=float)
        else:
            velocity = (
                estimated_battery - self.step307_last_estimated_battery
            ) / base.AXIAL_ADMITTANCE_DT
        self.step307_last_estimated_battery = estimated_battery.copy()

        force_matrix = np.asarray(
            self.bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0),
            dtype=float,
        ).reshape(-1, 3)
        raw_axial_force = float(abs(np.dot(force_matrix[0], base.INSERTION_AXIS)))
        guide_force = force_matrix[3:, :].sum(axis=0)
        compliance_summary = 0.5 * (
            self.step307_previous_action[4] / 1.5
            + (self.step307_previous_action[5] - 1.0) / 0.25
        )
        observation = np.asarray(
            [
                self.step307_frozen_visual_yz[0],
                self.step307_frozen_visual_yz[1],
                self.step307_visual_uncertainty_m,
                self.step307_visual_age_s,
                estimated_error[0],
                estimated_error[1],
                estimated_error[2],
                self.step307_cumulative_residual[2],
                velocity[0],
                velocity[1],
                velocity[2],
                raw_axial_force,
                self.filtered_axial_force,
                guide_force[1],
                guide_force[2],
                float(self.axial_first_contact_seen),
                min(1.0, self.step307_decision_count / MAX_DECISIONS),
                self.step307_previous_action[0],
                self.step307_previous_action[1],
                self.step307_previous_action[2],
                self.step307_previous_action[3],
                compliance_summary,
            ],
            dtype=np.float32,
        )
        return observation, {
            "estimated_axial_error_m": float(estimated_error[0]),
            "estimated_lateral_error_m": float(np.linalg.norm(estimated_error[1:3])),
            "raw_axial_force_n": raw_axial_force,
            "lateral_force_n": float(np.linalg.norm(guide_force[1:3])),
            "flange_orientation_norm": float(np.linalg.norm(flange_orientation)),
        }

    def _inject_development_fault(self, observation: np.ndarray) -> np.ndarray:
        if self.step307_fault == "none" or self.step307_fault_injected:
            return observation
        damaged = observation.copy()
        self.step307_fault_injected = True
        if self.step307_fault == "stale_visual_observation":
            damaged[3] = 1.0
        elif self.step307_fault == "nonfinite_visual_observation":
            damaged[0] = np.nan
        elif self.step307_fault == "out_of_range_calibration":
            damaged[2] = 0.02
        elif self.step307_fault == "contradictory_visual_force":
            damaged[0] = 0.008
            damaged[5] = -0.008
            damaged[13] = 12.0
        return damaged

    def _choose_action(self, observation: np.ndarray) -> tuple[np.ndarray, bool, str | None, float]:
        acceptable, reason = LocalBatteryInsertionEnv.observation_is_acceptable(
            observation
        )
        if not acceptable:
            return (
                np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                False,
                reason,
                float("inf"),
            )
        if self.step307_mode == "analytic":
            return analytic_expert_action(observation), False, "analytic_baseline", 0.0
        assert self.step307_policy is not None
        decision = self.step307_policy.decide(observation)
        return (
            decision.action,
            decision.learned_authority,
            decision.fallback_reason,
            decision.maximum_absolute_observation_z,
        )

    def _update_policy_action(self) -> bool:
        observation, diagnostics = self._policy_observation()
        observation = self._inject_development_fault(observation)
        action, learned, fallback, maximum_z = self._choose_action(observation)
        self.step307_decision_count += 1
        if learned:
            self.step307_learned_decision_count += 1
        if fallback is not None:
            self.step307_fallback_reasons[fallback] += 1
        if fallback in FATAL_SENSOR_REASONS:
            self.step307_shield_interventions += 1
            self.step307_rows.append(
                {
                    "decision": self.step307_decision_count,
                    "learned_authority": False,
                    "fallback_reason": fallback,
                    "maximum_absolute_observation_z": maximum_z,
                    "observation": observation.tolist(),
                    "action": action.tolist(),
                    **diagnostics,
                }
            )
            self._fail(
                "Step30.7 pre-contact sensor gate rejected learned insertion: "
                f"{fallback}"
            )
            return False
        clipped = np.clip(np.asarray(action, dtype=np.float64), ACTION_LOW, ACTION_HIGH)
        if not np.array_equal(clipped, np.asarray(action, dtype=np.float64)):
            self.step307_shield_interventions += 1
        proposed = self.step307_cumulative_residual + clipped[:3]
        bounded = np.asarray(
            [
                np.clip(proposed[0], -0.0015, 0.0015),
                np.clip(proposed[1], -0.0015, 0.0015),
                np.clip(proposed[2], -np.deg2rad(1.0), np.deg2rad(1.0)),
            ]
        )
        if not np.array_equal(bounded, proposed):
            self.step307_shield_interventions += 1
        self.step307_cumulative_residual = bounded
        self.step307_held_action = clipped
        self.step307_previous_action = clipped.copy()
        self.step307_rows.append(
            {
                "decision": self.step307_decision_count,
                "physics_step": int(self.steps_in_state),
                "learned_authority": learned,
                "fallback_reason": fallback,
                "maximum_absolute_observation_z": maximum_z,
                "observation": observation.tolist(),
                "action": clipped.tolist(),
                "cumulative_residual_y_z_yaw": bounded.tolist(),
                **diagnostics,
            }
        )
        return True

    def _step_horizontal_force_insert(self) -> None:
        if (self.steps_in_state - 1) % POLICY_HOLD_FRAMES == 0:
            if not self._update_policy_action():
                return
        if self.step307_bay_reference is None:
            self._fail("Step30.7 policy reference was not initialized")
            return
        self.new_bay_reference_position = self.step307_bay_reference.copy()
        self.new_bay_reference_position[1:3] += self.step307_cumulative_residual[:2]

        action = self.step307_held_action
        speed_scale = float(np.clip(action[3], 0.0, 1.25))
        force_target = float(np.clip(5.0 + action[4], 3.5, 6.5))
        damping_scale = float(np.clip(action[5], 0.75, 1.25))
        names = (
            "HORIZONTAL_INSERT_FREE_ADVANCE_STEP",
            "HORIZONTAL_INSERT_NEAR_SEAT_ADVANCE_STEP",
            "HORIZONTAL_INSERT_FINAL_CRAWL_STEP",
            "HORIZONTAL_INSERT_CONTACT_ADVANCE_STEP",
            "AXIAL_FORCE_TARGET",
            "AXIAL_ADMITTANCE_MAX_UP_STEP",
        )
        original = {name: getattr(base, name) for name in names}
        original_upright = base.limited_upright_correction
        desired_yaw = float(self.step307_cumulative_residual[2])
        desired_orientation = np.asarray(
            [math.cos(desired_yaw / 2.0), math.sin(desired_yaw / 2.0), 0.0, 0.0]
        )

        def desired_correction(quaternion: np.ndarray, max_angle: float) -> tuple[np.ndarray, float]:
            return quaternion_error_to_target(quaternion, desired_orientation, max_angle)

        try:
            base.HORIZONTAL_INSERT_FREE_ADVANCE_STEP = original["HORIZONTAL_INSERT_FREE_ADVANCE_STEP"] * speed_scale
            base.HORIZONTAL_INSERT_NEAR_SEAT_ADVANCE_STEP = original["HORIZONTAL_INSERT_NEAR_SEAT_ADVANCE_STEP"] * speed_scale
            base.HORIZONTAL_INSERT_FINAL_CRAWL_STEP = original["HORIZONTAL_INSERT_FINAL_CRAWL_STEP"] * speed_scale
            base.HORIZONTAL_INSERT_CONTACT_ADVANCE_STEP = (
                original["HORIZONTAL_INSERT_CONTACT_ADVANCE_STEP"]
                * speed_scale
                / damping_scale
            )
            base.AXIAL_FORCE_TARGET = force_target
            base.AXIAL_ADMITTANCE_MAX_UP_STEP = (
                original["AXIAL_ADMITTANCE_MAX_UP_STEP"] / damping_scale
            )
            base.limited_upright_correction = desired_correction
            super()._step_horizontal_force_insert()
        finally:
            for name, value in original.items():
                setattr(base, name, value)
            base.limited_upright_correction = original_upright

    def policy_log(self, return_code: int) -> dict[str, Any]:
        decisions = max(1, self.step307_decision_count)
        finite_rows = [row for row in self.step307_rows if row.get("action")]
        actions = np.asarray([row["action"] for row in finite_rows], dtype=float) if finite_rows else np.empty((0, 6))
        return {
            "schema": "step_30_7_visual_force_compliance_runtime_v1",
            "date": "2026-08-23",
            "mode": self.step307_mode,
            "fault": self.step307_fault,
            "return_code": int(return_code),
            "controller_done": bool(self.done),
            "controller_failed": bool(self.failed),
            "controller_failure_reason": self.failure_reason,
            "model_seed_selection_rule": "canonical_lowest_training_seed_independent_of_shared_sealed",
            "model_seed": CANONICAL_MODEL_SEED if self.step307_mode == "learned" else None,
            "model_path": self.step307_model_path.relative_to(ROOT).as_posix() if self.step307_model_path else None,
            "model_sha256": self.step307_model_sha256,
            "decision_rate_hz": 10,
            "policy_hold_frames": POLICY_HOLD_FRAMES,
            "policy_decision_count": self.step307_decision_count,
            "learned_decision_count": self.step307_learned_decision_count,
            "learned_authority_fraction": self.step307_learned_decision_count / decisions,
            "fallback_reasons": dict(sorted(self.step307_fallback_reasons.items())),
            "shield_intervention_count": self.step307_shield_interventions,
            "cumulative_residual_y_z_yaw": self.step307_cumulative_residual.tolist(),
            "action_min": actions.min(axis=0).tolist() if len(actions) else None,
            "action_max": actions.max(axis=0).tolist() if len(actions) else None,
            "maximum_axial_force_n": float(self.max_axial_bay_force),
            "maximum_lateral_force_n": float(self.max_lateral_bay_force),
            "minimum_new_clearance_m": float(self.min_new_insertion_clearance),
            "insertion_completion_mode": self.insertion_completion_mode,
            "visual_runtime": self.step307_runtime_metadata,
            "policy_observation_sources": {
                "visual": "truth_isolated_frozen_wrist_RGBD_runtime_aggregate",
                "proprioception": "robot_FK_tool_center_plus_frozen_nominal_grasp_transform",
                "force": "live_bay_contact_view",
                "previous_action": "held_six_dimensional_policy_action",
                "simulated_true_bay_pose": False,
                "simulated_true_battery_pose": False,
            },
            "policy_input_truth_accessed": self.step307_policy_input_truth_accessed,
            "traditional_final_authority": {
                "geometry_crossing_gate": True,
                "thirty_newton_axial_force_gate": True,
                "sustained_lateral_force_gate": True,
                "collision_and_clearance_gates": True,
                "IK_and_state_machine": True,
            },
            "rows": self.step307_rows,
        }


base.BatterySwapController = Step307Controller


def main() -> int:
    output = STEP_ARGS.policy_log
    if not output.is_absolute():
        output = ROOT / output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Step30.7 runtime log: {output}")
    return_code = 1
    try:
        torch.set_num_threads(1)
        return_code = int(base.main())
        return return_code
    finally:
        if INSTANCES:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(INSTANCES[-1].policy_log(return_code), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"STEP30_7_POLICY_LOG: {output}")


if __name__ == "__main__":
    raise SystemExit(main())
