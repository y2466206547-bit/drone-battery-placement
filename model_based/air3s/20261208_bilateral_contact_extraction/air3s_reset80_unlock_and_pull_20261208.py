"""Use new rear RGB-D to unlock, then perform one 80 mm extraction stroke."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import air3s_unlock_hold_20261208 as unlock
from air3s_reset80_pull_20261208 import pull_80
from teaching.devices import Flexiv

OUT=Path('/tmp/air3s-reset80-unlock-20261208')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preparation',type=Path)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    arm=Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    unlock.OUT=OUT
    unlock.planner.capture=args.preparation
    report=unlock.planner.plan(arm)
    print('CHECKED_UNLOCK',json.dumps(dict(goal=report['route'][0]['goal'],
          approach_axial_mm=report['approach_axial_mm'],shift_world_mm=report['registered_bilateral_shift_world_mm'],
          min_margins=report['route'][0]['minimum_clearances'])),flush=True)
    before=set(OUT.glob('*'))
    unlock.execute(arm,report,args.preparation)
    created=set(OUT.glob('*'))-before
    if len(created)!=1:
        raise RuntimeError('Cannot identify the completed unlock run')
    held=created.pop()
    r=json.loads((held/'result.json').read_text())
    jaw=r['gripper']
    if r['state']!='held_contact' or not 148<=jaw['position_raw']<=153 or jaw['requested_position_raw']!=154:
        raise RuntimeError(f'Contact does not agree with the checked dual-tip opening: {jaw}')
    print('VERIFIED_TAB_CONTACT',jaw['position_raw'],flush=True)
    pull_80(arm,held,args.preparation)
