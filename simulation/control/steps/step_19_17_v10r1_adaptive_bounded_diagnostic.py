#!/usr/bin/env python3
"""Step19.17-v10-R1 candidate; v10 plus explicit project-root import path."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from tools import step_19_17_v10_adaptive_grip_diagnostic as diagnostic  # noqa: E402


diagnostic.ADAPTIVE_ENABLED = True
diagnostic.ARM_NAME = "adaptive_bounded"


if __name__ == "__main__":
    raise SystemExit(diagnostic.main())

