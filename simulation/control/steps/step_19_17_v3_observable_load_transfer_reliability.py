#!/usr/bin/env python3
"""Step19.17-v3 observable-reference load-transfer reliability candidate."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_30_7_visual_force_compliance_integration_v9 as current  # noqa: E402
from steps import step_19_16_visible_physical_friction_grasp as physical  # noqa: E402
from tools import step_30_9r2_parent_preserving_fallback as visual  # noqa: E402


CONTACT_CLOSE_FORCE_N = 50.0
NEW_TRANSPORT_FORCE_N = 120.0
EXTRACTION_CLEARANCE_GUARD_M = 0.00030
EXTRACTION_CLEARANCE_RELEASE_M = 0.00040
PRECENTER_MAX_STEP_M = 0.00010
SUPPORT_UNLOAD_STEP_M = 0.00008
LOAD_TRANSFER_OVERLAP_M = 0.040


physical.apply_baseline()
physical.STEP19_16_CONTACT_CLOSE_FORCE_N = CONTACT_CLOSE_FORCE_N
base = physical.base
base.localize_multiview_shadow = visual.localize_multiview_shadow
base.OLD_EXTRACTION_CLEARANCE_GUARD = EXTRACTION_CLEARANCE_GUARD_M
base.OLD_EXTRACTION_CLEARANCE_RELEASE = EXTRACTION_CLEARANCE_RELEASE_M
base.OLD_EXTRACTION_CENTERING_MAX_STEP = PRECENTER_MAX_STEP_M
base.OLD_EXTRACTION_SUPPORT_UNLOAD_STEP = SUPPORT_UNLOAD_STEP_M
base.OLD_EXTRACTION_LOAD_TRANSFER_OVERLAP = LOAD_TRANSFER_OVERLAP_M


ParentController = base.BatterySwapController


class Step1917V3ObservableLoadTransferController(ParentController):
    """Retain friction-only transport while using the existing observable transfer branch."""

    def step(self) -> None:
        if self.state == "lift_new" and self.gripper.commanded_force < NEW_TRANSPORT_FORCE_N:
            self.gripper.command_close(force=NEW_TRANSPORT_FORCE_N)
            print(
                "  STEP19_17_V3_NEW_TRANSPORT_MARGIN: "
                f"force_n={NEW_TRANSPORT_FORCE_N:.1f}, "
                f"rated_max_n={base.ROBOTIQ_2F85_MAX_COMMAND_FORCE:.1f}, attachment=False"
            )
        super().step()


base.BatterySwapController = Step1917V3ObservableLoadTransferController


def main() -> int:
    print(
        "STEP19_17_V3_OBSERVABLE_LOAD_TRANSFER: "
        f"contact_close_force_n={CONTACT_CLOSE_FORCE_N:.1f}, "
        f"new_transport_force_n={NEW_TRANSPORT_FORCE_N:.1f}, "
        f"clearance_guard/release_mm={EXTRACTION_CLEARANCE_GUARD_M * 1000.0:.2f}/"
        f"{EXTRACTION_CLEARANCE_RELEASE_M * 1000.0:.2f}, "
        f"precenter/unload_step_mm={PRECENTER_MAX_STEP_M * 1000.0:.2f}/"
        f"{SUPPORT_UNLOAD_STEP_M * 1000.0:.2f}, "
        f"load_transfer_overlap_mm={LOAD_TRANSFER_OVERLAP_M * 1000.0:.1f}, "
        "direction_authority=accepted_visual_reference_plus_measured_support_force, "
        "true_clearance_new_control=False, safety_threshold_change=False, learning_change=False, attachment=False"
    )
    return current.main()


if __name__ == "__main__":
    raise SystemExit(main())
