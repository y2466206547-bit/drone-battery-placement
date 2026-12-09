#!/usr/bin/env python3
"""Step19.17-v10 candidate: bounded post-unlock adaptive grip force."""

from tools import step_19_17_v10_adaptive_grip_diagnostic as diagnostic


diagnostic.ADAPTIVE_ENABLED = True
diagnostic.ARM_NAME = "adaptive_bounded"


if __name__ == "__main__":
    raise SystemExit(diagnostic.main())

