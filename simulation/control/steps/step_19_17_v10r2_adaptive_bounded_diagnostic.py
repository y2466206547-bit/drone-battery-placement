#!/usr/bin/env python3
"""Step19.17-v10-R2 adaptive arm with shared late load transfer."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10r2_separated_load_transfer as r2  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(r2.main("adaptive_bounded", True))

