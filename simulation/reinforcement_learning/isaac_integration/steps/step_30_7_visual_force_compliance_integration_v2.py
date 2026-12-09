#!/usr/bin/env python3
"""Step-30.7 v2 bootstrap: add project root, then run the frozen v1 integration."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from steps.step_30_7_visual_force_compliance_integration import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
