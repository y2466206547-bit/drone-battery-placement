#!/usr/bin/env python3
"""Run Step19.16 on the current adopted visual and safety controller chain."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from steps import step_30_7_visual_force_compliance_integration_v9 as current  # noqa: E402
from steps import step_19_16_visible_physical_friction_grasp as physical  # noqa: E402


physical.apply_baseline()


def main() -> int:
    return current.main()


if __name__ == "__main__":
    raise SystemExit(main())

