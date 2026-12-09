#!/usr/bin/env python3
"""Step-30.7 v9: bounded +0.8-mm old-battery visual Y support."""
from __future__ import annotations
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path: sys.path.remove(str(ROOT))
sys.path.insert(0,str(ROOT))
from steps import step_30_7_visual_force_compliance_integration_v7 as v7
from tools import step_23_7_wrist_old_battery_multiview_shadow as shadow
from tools import step_28_4_wrist_old_battery_dense_consensus as dense
STEP30_7_V9_RAW_Y_LIMIT_M=0.00075
shadow.STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M=STEP30_7_V9_RAW_Y_LIMIT_M
dense.STEP_27_3_MAX_STABLE_PREGRASP_RAW_Y_M=STEP30_7_V9_RAW_Y_LIMIT_M
def main(): return v7.main()
if __name__=="__main__": raise SystemExit(main())
