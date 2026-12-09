#!/usr/bin/env python3
"""R3-R2 ordering repair: make the frozen stage command reach physics."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10r3_force_authority_diagnostic as r3  # noqa: E402


base = r3.base
entry_control = r3.entry_control
ParentController = r3.ParentController


class Step1917V10R3R2PostParentForceController(
    r3.Step1917V10R3ForceAuthorityDiagnosticController
):
    """Reassert the same frozen force after Step19.16's 235 N parent write."""

    def _reassert_stage_after_parent(self, *, report: bool) -> None:
        force_n = r3.FORCE_STAGES_N[self.step19_17_v10r3_stage_index]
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
        if report or not exact:
            print(
                "  STEP19_17_V10R3R2_POST_PARENT_FORCE: "
                f"stage={self.step19_17_v10r3_stage_index}, force_n={force_n:.1f}, "
                f"left/right_max_force_n={values[0]:.3f}/{values[1]:.3f}, "
                f"left/right_stiffness_n_per_m={values[2]:.1f}/{values[3]:.1f}, "
                f"readback_exact={exact}, next_world_physics_authority=True"
            )
        if not exact:
            self._fail("Step19.17-v10-R3-R2 post-parent force readback failed")

    def step(self) -> None:
        if self.state != "extract_old":
            ParentController.step(self)
            return

        # The world physics step has already used the command reasserted at
        # the end of the preceding controller call.  Keep the full parent
        # safety/centering logic, then overwrite only its legacy 235 N command
        # before the next world physics step.
        original_axial_step = base.OLD_EXTRACTION_UP_STEP
        original_active_step = entry_control.ACTIVE_AXIAL_STEP_M
        base.OLD_EXTRACTION_UP_STEP = 0.0
        entry_control.ACTIVE_AXIAL_STEP_M = 0.0
        try:
            ParentController.step(self)
        finally:
            base.OLD_EXTRACTION_UP_STEP = original_axial_step
            entry_control.ACTIVE_AXIAL_STEP_M = original_active_step
        if self.failed:
            self._report_complete()
            return
        if self.old_extraction_load_transfer_executed:
            self._fail("Step19.17-v10-R3-R2 unexpectedly entered the 235 N load-transfer handoff")
            self._report_complete()
            return

        self._reassert_stage_after_parent(report=self.step19_17_v10r3_stage_step == 0)
        if self.failed:
            self._report_complete()
            return
        self.step19_17_v10r3_stage_step += 1
        if self.step19_17_v10r3_stage_step > r3.SETTLE_STEPS:
            observation = self._observation()
            if self.failed:
                self._report_complete()
                return
            self.step19_17_v10r3_samples.append(observation)
        if self.step19_17_v10r3_stage_step < r3.STAGE_STEPS:
            return

        self._report_plateau()
        if self.failed:
            self._report_complete()
            return
        self.step19_17_v10r3_stage_index += 1
        self.step19_17_v10r3_stage_step = 0
        self.step19_17_v10r3_samples = []
        if self.step19_17_v10r3_stage_index < len(r3.FORCE_STAGES_N):
            # Make the new plateau authoritative for the immediately following
            # physics step, without one stale-force transition frame.
            self._reassert_stage_after_parent(report=True)
            return
        self._report_complete()
        self._fail(
            "STEP19_17_V10R3_DIAGNOSTIC_COMPLETE: five frozen clamp-force "
            "plateaus measured with post-parent authority and axial extraction paused"
        )


base.BatterySwapController = Step1917V10R3R2PostParentForceController


def main() -> int:
    print(
        "STEP19_17_V10R3R2_POST_PARENT_FORCE_AUTHORITY: "
        "only_change=force_command_order_after_step19_16_parent, "
        "force_sequence_n=50/45/40/35/50, every_physics_step_reassertion=True, "
        "measurement_change=False, mechanical_bias_change=False, "
        "safety_threshold_change=False, learning_change=False, attachment=False, "
        "full_task_success_claim=False"
    )
    return r3.main()


if __name__ == "__main__":
    raise SystemExit(main())
