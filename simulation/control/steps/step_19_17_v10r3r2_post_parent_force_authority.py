#!/usr/bin/env python3
"""Run the Step19.17-v10-R3-R2 post-parent force-authority diagnostic."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10r3r2_post_parent_force_authority as r3r2  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(r3r2.main())
