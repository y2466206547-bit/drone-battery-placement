#!/usr/bin/env python3
"""Run the frozen Step-25.1 LfD protocol builder."""

from __future__ import annotations

import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "steps/experiments/step_25_1_lfd_protocol_freeze.py"


def main() -> int:
    namespace = runpy.run_path(str(SNAPSHOT))
    return int(namespace["main"]())


if __name__ == "__main__":
    raise SystemExit(main())
