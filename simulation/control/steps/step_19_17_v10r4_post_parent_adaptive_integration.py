#!/usr/bin/env python3
"""Run the final Step19.17-v10-R4 adaptive integration diagnostic."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10r4_post_parent_adaptive_integration as r4  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(r4.main())
