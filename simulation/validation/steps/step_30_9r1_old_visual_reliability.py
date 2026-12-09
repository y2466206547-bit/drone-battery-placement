#!/usr/bin/env python3
"""Step30.9-R1 current system with strict late-route old-visual consensus."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_30_7_visual_force_compliance_integration_v9 as current  # noqa: E402
from steps import step_19_16_visible_physical_friction_grasp as physical  # noqa: E402
from tools import step_30_9r1_late_route_consensus as visual  # noqa: E402


# Adopt both already-reviewed physical contact and the versioned visual repair.
physical.apply_baseline()
physical.base.localize_multiview_shadow = visual.localize_multiview_shadow


def main() -> int:
    return current.main()


if __name__ == "__main__":
    raise SystemExit(main())
