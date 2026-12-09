#!/usr/bin/env python3
"""Measurement-only clamp-force authority diagnostic for Step19.17-v10-R3.

R2 proved that the USD drive attributes changed, but its instantaneous
finger-centre-line projection was not an audited pad-local normal.  R3 pauses
axial extraction while the old pack remains guide-supported and measures a
pre-registered 50/45/40/35/50 N staircase in each pad's own local frame.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10r2_separated_load_transfer as r2  # noqa: E402


base = r2.diagnostic.v7.base
entry_control = r2.diagnostic.v7.entry_control
ParentController = r2.diagnostic.Step1917V10AdaptiveGripDiagnosticController

FORCE_STAGES_N = (50.0, 45.0, 40.0, 35.0, 50.0)
STAGE_STEPS = 60
SETTLE_STEPS = 20
SAMPLE_STEPS = STAGE_STEPS - SETTLE_STEPS
MAX_AXIAL_TRAVEL_M = 0.002
MAX_SLIP_M = 0.0012


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def _vector_median(values: list[np.ndarray]) -> np.ndarray:
    return np.median(np.asarray(values, dtype=float), axis=0)


def _angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    denominator = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1e-12)
    cosine = float(np.clip(abs(np.dot(first, second)) / denominator, 0.0, 1.0))
    return float(np.rad2deg(np.arccos(cosine)))


class Step1917V10R3ForceAuthorityDiagnosticController(ParentController):
    """Hold axial progress and audit commanded-force/contact-force authority."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step19_17_v10r3_stage_index = 0
        self.step19_17_v10r3_stage_step = 0
        self.step19_17_v10r3_samples: list[dict[str, object]] = []
        self.step19_17_v10r3_start_x: float | None = None
        self.step19_17_v10r3_max_axial_travel_m = 0.0
        self.step19_17_v10r3_max_slip_m = 0.0
        self.step19_17_v10r3_drive_readback_exact = True
        self.step19_17_v10r3_reported_plateaus = 0
        self.step19_17_v10r3_complete = False

    @staticmethod
    def _joint_observation(drive, coordinate_m: float) -> dict[str, float]:
        joint = base.UsdPhysics.PrismaticJoint(drive.GetPrim())
        lower = float(joint.GetLowerLimitAttr().Get())
        upper = float(joint.GetUpperLimitAttr().Get())
        return {
            "coordinate_m": float(coordinate_m),
            "lower_m": lower,
            "upper_m": upper,
            "lower_margin_m": float(coordinate_m - lower),
            "upper_margin_m": float(upper - coordinate_m),
            "target_m": float(drive.GetTargetPositionAttr().Get()),
            "max_force_n": float(drive.GetMaxForceAttr().Get()),
            "stiffness_n_per_m": float(drive.GetStiffnessAttr().Get()),
        }

    def _command_stage(self, force_n: float) -> None:
        self.gripper.command_close(force=force_n)
        expected_per_pad = 0.5 * force_n
        expected_stiffness = expected_per_pad / base.ROBOTIQ_PAD_DESIGN_COMPRESSION
        values = (
            float(self.gripper.left_drive.GetMaxForceAttr().Get()),
            float(self.gripper.right_drive.GetMaxForceAttr().Get()),
            float(self.gripper.left_drive.GetStiffnessAttr().Get()),
            float(self.gripper.right_drive.GetStiffnessAttr().Get()),
        )
        exact = bool(
            np.isclose(values[0], expected_per_pad)
            and np.isclose(values[1], expected_per_pad)
            and np.isclose(values[2], expected_stiffness)
            and np.isclose(values[3], expected_stiffness)
        )
        self.step19_17_v10r3_drive_readback_exact &= exact
        print(
            "  STEP19_17_V10R3_FORCE_COMMAND: "
            f"stage={self.step19_17_v10r3_stage_index}, force_n={force_n:.1f}, "
            f"left/right_max_force_n={values[0]:.3f}/{values[1]:.3f}, "
            f"left/right_stiffness_n_per_m={values[2]:.1f}/{values[3]:.1f}, "
            f"readback_exact={exact}"
        )
        if not exact:
            self._fail("Step19.17-v10-R3 force command failed USD drive readback")

    def _observation(self) -> dict[str, object]:
        force_matrix = np.asarray(
            self.old_bay_contact_view.get_contact_force_matrix(dt=1.0 / 60.0),
            dtype=float,
        ).reshape(-1, 3)
        if force_matrix.shape[0] < 7 or not np.all(np.isfinite(force_matrix[:7])):
            self._fail("Malformed Step19.17-v10-R3 pad/guide contact matrix")
            return {}

        left_position, left_orientation = self.gripper.left_finger.get_world_pose()
        right_position, right_orientation = self.gripper.right_finger.get_world_pose()
        palm_position, palm_orientation = self.gripper.palm.get_world_pose()
        left_rotation = base.quats_to_rot_matrices(np.asarray(left_orientation, dtype=float))
        right_rotation = base.quats_to_rot_matrices(np.asarray(right_orientation, dtype=float))
        palm_rotation = base.quats_to_rot_matrices(np.asarray(palm_orientation, dtype=float))
        left_axis = np.asarray(left_rotation[:, 1], dtype=float)
        right_axis = np.asarray(right_rotation[:, 1], dtype=float)
        line_axis = np.asarray(right_position - left_position, dtype=float)
        line_axis /= max(float(np.linalg.norm(line_axis)), 1e-12)
        left_force = np.asarray(force_matrix[1], dtype=float)
        right_force = np.asarray(force_matrix[2], dtype=float)
        left_local_normal = abs(float(np.dot(left_force, left_axis)))
        right_local_normal = abs(float(np.dot(right_force, right_axis)))
        line_total = abs(float(np.dot(left_force, line_axis))) + abs(
            float(np.dot(right_force, line_axis))
        )

        left_local = palm_rotation.T @ (left_position - palm_position)
        right_local = palm_rotation.T @ (right_position - palm_position)
        left_joint = self._joint_observation(self.gripper.left_drive, float(left_local[1]))
        right_joint = self._joint_observation(self.gripper.right_drive, float(right_local[1]))
        expected_force = FORCE_STAGES_N[self.step19_17_v10r3_stage_index]
        expected_per_pad = 0.5 * expected_force
        expected_stiffness = expected_per_pad / base.ROBOTIQ_PAD_DESIGN_COMPRESSION
        expected_target = 0.5 * self.gripper.target_aperture + 0.5 * base.FINGER_THICKNESS
        readback_exact = bool(
            np.isclose(left_joint["max_force_n"], expected_per_pad)
            and np.isclose(right_joint["max_force_n"], expected_per_pad)
            and np.isclose(left_joint["stiffness_n_per_m"], expected_stiffness)
            and np.isclose(right_joint["stiffness_n_per_m"], expected_stiffness)
            and np.isclose(left_joint["target_m"], expected_target)
            and np.isclose(right_joint["target_m"], -expected_target)
        )
        self.step19_17_v10r3_drive_readback_exact &= readback_exact

        battery_position, _ = self.old_battery.get_world_pose()
        if self.step19_17_v10r3_start_x is None:
            self.step19_17_v10r3_start_x = float(battery_position[0])
        axial_travel = abs(float(battery_position[0]) - self.step19_17_v10r3_start_x)
        slip = self._instantaneous_slip_m()
        self.step19_17_v10r3_max_axial_travel_m = max(
            self.step19_17_v10r3_max_axial_travel_m, axial_travel
        )
        self.step19_17_v10r3_max_slip_m = max(self.step19_17_v10r3_max_slip_m, slip)
        return {
            "left_force": left_force,
            "right_force": right_force,
            "left_axis": left_axis,
            "right_axis": right_axis,
            "left_local_normal_n": left_local_normal,
            "right_local_normal_n": right_local_normal,
            "local_normal_total_n": left_local_normal + right_local_normal,
            "line_normal_total_n": line_total,
            "left_axis_line_angle_deg": _angle_deg(left_axis, line_axis),
            "right_axis_line_angle_deg": _angle_deg(right_axis, line_axis),
            "aperture_m": float(self.gripper.measured_aperture),
            "slip_m": slip,
            "axial_travel_m": axial_travel,
            "left_joint": left_joint,
            "right_joint": right_joint,
            "drive_readback_exact": readback_exact,
        }

    def _report_plateau(self) -> None:
        samples = self.step19_17_v10r3_samples
        if len(samples) != SAMPLE_STEPS:
            self._fail(
                "Step19.17-v10-R3 plateau has an unexpected sample count: "
                f"{len(samples)}"
            )
            return
        left_force = _vector_median([row["left_force"] for row in samples])
        right_force = _vector_median([row["right_force"] for row in samples])
        left_axis = _vector_median([row["left_axis"] for row in samples])
        right_axis = _vector_median([row["right_axis"] for row in samples])
        left_joint = [row["left_joint"] for row in samples]
        right_joint = [row["right_joint"] for row in samples]
        force_n = FORCE_STAGES_N[self.step19_17_v10r3_stage_index]

        def vec(values: np.ndarray) -> str:
            return "/".join(f"{float(value):.4f}" for value in values)

        print(
            "STEP19_17_V10R3_PLATEAU_RESULT: "
            f"stage={self.step19_17_v10r3_stage_index}, force_n={force_n:.1f}, "
            f"samples={len(samples)}, "
            f"left/right/local_total_median_n="
            f"{_median([row['left_local_normal_n'] for row in samples]):.4f}/"
            f"{_median([row['right_local_normal_n'] for row in samples]):.4f}/"
            f"{_median([row['local_normal_total_n'] for row in samples]):.4f}, "
            f"line_total_median_n={_median([row['line_normal_total_n'] for row in samples]):.4f}, "
            f"left_force_median_xyz_n={vec(left_force)}, "
            f"right_force_median_xyz_n={vec(right_force)}, "
            f"left_axis_median_xyz={vec(left_axis)}, "
            f"right_axis_median_xyz={vec(right_axis)}, "
            f"left/right_axis_line_angle_max_deg="
            f"{max(float(row['left_axis_line_angle_deg']) for row in samples):.4f}/"
            f"{max(float(row['right_axis_line_angle_deg']) for row in samples):.4f}, "
            f"aperture_median_mm={_median([row['aperture_m'] for row in samples]) * 1000.0:.4f}, "
            f"left/right_joint_median_mm="
            f"{_median([row['coordinate_m'] for row in left_joint]) * 1000.0:.4f}/"
            f"{_median([row['coordinate_m'] for row in right_joint]) * 1000.0:.4f}, "
            f"left/right_target_median_mm="
            f"{_median([row['target_m'] for row in left_joint]) * 1000.0:.4f}/"
            f"{_median([row['target_m'] for row in right_joint]) * 1000.0:.4f}, "
            f"left/right_lower_margin_min_mm="
            f"{min(float(row['lower_margin_m']) for row in left_joint) * 1000.0:.4f}/"
            f"{min(float(row['lower_margin_m']) for row in right_joint) * 1000.0:.4f}, "
            f"left/right_upper_margin_min_mm="
            f"{min(float(row['upper_margin_m']) for row in left_joint) * 1000.0:.4f}/"
            f"{min(float(row['upper_margin_m']) for row in right_joint) * 1000.0:.4f}, "
            f"left/right_max_force_median_n="
            f"{_median([row['max_force_n'] for row in left_joint]):.4f}/"
            f"{_median([row['max_force_n'] for row in right_joint]):.4f}, "
            f"left/right_stiffness_median_n_per_m="
            f"{_median([row['stiffness_n_per_m'] for row in left_joint]):.2f}/"
            f"{_median([row['stiffness_n_per_m'] for row in right_joint]):.2f}, "
            f"max_slip_mm={max(float(row['slip_m']) for row in samples) * 1000.0:.4f}, "
            f"max_axial_travel_mm={max(float(row['axial_travel_m']) for row in samples) * 1000.0:.4f}, "
            f"drive_readback_exact={all(bool(row['drive_readback_exact']) for row in samples)}"
        )
        self.step19_17_v10r3_reported_plateaus += 1

    def _report_complete(self) -> None:
        if self.step19_17_v10r3_complete:
            return
        self.step19_17_v10r3_complete = True
        print(
            "STEP19_17_V10R3_FORCE_AUTHORITY_RESULT: "
            f"outcome=measurement_complete, plateaus={self.step19_17_v10r3_reported_plateaus}, "
            f"max_axial_travel_mm={self.step19_17_v10r3_max_axial_travel_m * 1000.0:.4f}, "
            f"max_grasp_slip_mm={self.step19_17_v10r3_max_slip_m * 1000.0:.4f}, "
            f"drive_readback_exact={self.step19_17_v10r3_drive_readback_exact}, "
            f"load_transfer_handoff={self.step19_17_v10_load_transfer_handoff}, "
            "measurement_only=True, learning_change=False, full_task_success_claim=False"
        )

    def step(self) -> None:
        if self.state != "extract_old":
            super().step()
            return
        if self.step19_17_v10r3_stage_step == 0:
            self._command_stage(FORCE_STAGES_N[self.step19_17_v10r3_stage_index])
            if self.failed:
                return

        # Freeze only the extraction-axis increment.  Parent guide centering,
        # contact safety, IK, grasp-slip and truth-isolation checks remain live.
        original_axial_step = base.OLD_EXTRACTION_UP_STEP
        original_active_step = entry_control.ACTIVE_AXIAL_STEP_M
        base.OLD_EXTRACTION_UP_STEP = 0.0
        entry_control.ACTIVE_AXIAL_STEP_M = 0.0
        try:
            super().step()
        finally:
            base.OLD_EXTRACTION_UP_STEP = original_axial_step
            entry_control.ACTIVE_AXIAL_STEP_M = original_active_step
        if self.failed:
            self._report_complete()
            return
        if self.old_extraction_load_transfer_executed:
            self._fail("Step19.17-v10-R3 unexpectedly entered the 235 N load-transfer handoff")
            self._report_complete()
            return

        self.step19_17_v10r3_stage_step += 1
        if self.step19_17_v10r3_stage_step > SETTLE_STEPS:
            observation = self._observation()
            if self.failed:
                self._report_complete()
                return
            self.step19_17_v10r3_samples.append(observation)
        if self.step19_17_v10r3_stage_step < STAGE_STEPS:
            return

        self._report_plateau()
        if self.failed:
            self._report_complete()
            return
        self.step19_17_v10r3_stage_index += 1
        self.step19_17_v10r3_stage_step = 0
        self.step19_17_v10r3_samples = []
        if self.step19_17_v10r3_stage_index < len(FORCE_STAGES_N):
            return
        self._report_complete()
        self._fail(
            "STEP19_17_V10R3_DIAGNOSTIC_COMPLETE: five frozen clamp-force "
            "plateaus measured with axial extraction paused"
        )


r2.diagnostic.ADAPTIVE_ENABLED = False
r2.diagnostic.ARM_NAME = "current_50n"
base.BatterySwapController = Step1917V10R3ForceAuthorityDiagnosticController


def main() -> int:
    print(
        "STEP19_17_V10R3_FORCE_AUTHORITY_DIAGNOSTIC: "
        "force_sequence_n=50/45/40/35/50, stage/settle/sample_steps=60/20/40, "
        "axial_command_step_mm=0.000, pad_axis=each_finger_local_y, "
        "joint_coordinate=palm_local_y, full_contact_vectors=True, "
        f"max_axial_travel_mm={MAX_AXIAL_TRAVEL_M * 1000.0:.1f}, "
        f"max_slip_mm={MAX_SLIP_M * 1000.0:.1f}, "
        "late_load_transfer_overlap_mm=15.0, measurement_only=True, "
        "mechanical_bias_change=False, safety_threshold_change=False, "
        "learning_change=False, attachment=False, full_task_success_claim=False"
    )
    return r2.diagnostic.v7.main()


if __name__ == "__main__":
    raise SystemExit(main())
