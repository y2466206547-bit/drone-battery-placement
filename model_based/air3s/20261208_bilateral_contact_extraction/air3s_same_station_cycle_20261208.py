"""Run the archived bilateral Model-Based cycle with a new stationary capture."""
import argparse
import json
from pathlib import Path

import air3s_modelbased_bilateral_repeat_plan_20261208 as planner
import air3s_modelbased_bilateral_repeat_20261208 as cycle


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('capture',type=Path)
    args.add_argument('--move',action='store_true')
    options=args.parse_args()
    planner.capture=options.capture
    planner.output=Path('/tmp')/f'air3s_bilateral_cycle_{options.capture.name}_plan.json'
    cycle.capture=options.capture
    cycle.output=planner.output
    cycle.OUT=Path('/tmp/air3s-modelbased-bilateral-cycle-20261208')
    cycle.PREVIOUS_RELEASE=planner.ARCHIVE/'20261208T040628.043471Z'
    arm=planner.Flexiv('Rizon4-REPLACE-ME',['192.0.2.10'],capture_tool=True)
    result=planner.plan(arm)
    planner.output.write_text(json.dumps(result,indent=2)+'\n')
    print('CHECKED',planner.output, 'approach_mm',round(result['approach_axial_mm'],2),
          'contact',result['contact_xyz_m'],
          'route_margins',[phase['minimum_clearances'] for phase in result['route']],flush=True)
    del arm
    if options.move:
        cycle.main()


if __name__=='__main__':
    main()
