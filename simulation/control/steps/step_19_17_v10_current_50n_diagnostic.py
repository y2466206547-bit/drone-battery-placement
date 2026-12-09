#!/usr/bin/env python3
"""Step19.17-v10 paired control: frozen 50 N post-unlock grip."""

from tools import step_19_17_v10_adaptive_grip_diagnostic as diagnostic


diagnostic.ADAPTIVE_ENABLED = False
diagnostic.ARM_NAME = "current_50n"


if __name__ == "__main__":
    raise SystemExit(diagnostic.main())

