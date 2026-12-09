#!/usr/bin/env python3
"""GUI-only Step19.16 review: pause after each verified friction contact."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_19_16_current_system_check as current  # noqa: E402
from steps import step_19_16_visible_physical_friction_grasp as physical  # noqa: E402


class Step1916GUIContactReviewController(physical.VisiblePhysicalFrictionController):
    """Pause rendering after old/new opposed-pad contact for human inspection."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._step19_16_reviewed_contacts: set[str] = set()

    def _print_friction_contact(self, battery) -> None:
        super()._print_friction_contact(battery)
        label = "old" if battery is self.old_battery else "new"
        if label in self._step19_16_reviewed_contacts:
            return
        self._step19_16_reviewed_contacts.add(label)
        world = physical.base.World.instance()
        if world is None:
            self._fail("Step19.16 GUI review could not access the World singleton")
            return
        world.pause()
        print(
            "STEP19_16_GUI_CONTACT_REVIEW_PAUSE: "
            f"battery={label}, physics_paused=True, "
            "inspect_visible_dark_pads_then_click_Play_to_continue"
        )


physical.base.BatterySwapController = Step1916GUIContactReviewController


def main() -> int:
    return current.main()


if __name__ == "__main__":
    raise SystemExit(main())

