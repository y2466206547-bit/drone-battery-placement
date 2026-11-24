#!/usr/bin/env bash
set -euo pipefail
cat >&2 <<'MSG'
RDK 0.8 bindings are obsolete for robot software 3.9.x.
Use Python 3.10 or 3.12 and install the official flexivrdk==1.7.0 package:
  python -m pip install -r requirements.txt
See README.md. No local C++ binding build is needed.
MSG
exit 1
