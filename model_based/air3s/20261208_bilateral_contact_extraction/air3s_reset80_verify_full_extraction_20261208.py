"""Measure the exit gap and preserve the user-accepted grip as a rear-view reference."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from policy.deployment.hand_eye import from_wxyz,inverse
from teaching.check_table_depth import NativeDepthRegion,camera_model


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('completed_pull',type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    final=args.completed_pull/'final'
    commissioning=root/'real_robot_data/commissioning'
    data=read(args.completed_pull/'result.json')
    measured=read(commissioning/'20261208T072805.417877Z/lower_flank_review.json')['geometry']
    guide=np.asarray(read(args.completed_pull/'plan.json')['guide_forward_world'])
    camera=read(final/'manifest.json')['devices']['camera']
    cal=root/'drone-battery-placement/hand-eye-calibration/captures/flexiv-checker-grid-20261127T082744Z/hand-eye-candidate.json'
    hand=np.asarray(read(cal)['T_camera_to_gripper'])
    intrinsics=camera_model(camera['rgb'])
    regions={'upper_mouth':(310,304,53,12),'left_mouth':(287,313,11,18),
             'upper_leading_cover':(311,330,45,9),'rear_battery_face':(291,415,90,48)}
    bounds={key:NativeDepthRegion(camera,intrinsics,r) for key,r in regions.items()}
    measurements=[]
    for row in map(json.loads,(final/'camera.jsonl').read_text().splitlines()):
        raw=cv2.imread(str(final/row['depth_file']),cv2.IMREAD_UNCHANGED)*row['depth_mm_per_unit']
        world_camera=from_wxyz(row['tcp_pose_m_wxyz'])@hand
        values={}
        for key,region in bounds.items():
            points=region.points(raw)[0]
            if len(points)<25:
                raise RuntimeError(f'Insufficient depth for {key}')
            world=points@world_camera[:3,:3].T+world_camera[:3,3]*1000.
            projection=world@guide
            values[key]=dict(points=len(points),axis_quantiles_mm=np.quantile(projection,[.1,.5,.9]).tolist())
        measurements.append(values)
    mouth=min(s[key]['axis_quantiles_mm'][0] for s in measurements for key in ('upper_mouth','left_mouth'))
    tail=max(s['rear_battery_face']['axis_quantiles_mm'][2] for s in measurements)
    battery_length_mm=118.35
    upper_battery_tip=tail+battery_length_mm
    gap=mouth-upper_battery_tip
    if gap<=3. or not data['stopped'] or data['jaw']['gOBJ']!=2:
        raise RuntimeError('Final exit clearance or held grip could not be verified')
    outcome=dict(jaw_opening_raw=data['jaw']['position_raw'],
                 simulated=False,robot_mode=data['mode'],stopped=data['stopped'],
                 combined_second_pull_tcp_mm=data['combined_tcp_withdrawal_mm'],
                 full_battery_length_mm=battery_length_mm,
                 near_mouth_axis_coordinate_mm=mouth,
                 conservative_battery_tip_coordinate_mm=upper_battery_tip,
                 estimated_axial_gap_mm=gap,num_registered_frames=len(measurements),
                 region_measurements=measurements,
                 scope='Exit gap estimate from the stopped RGB-D port rim and tail, with full measured battery length including the connector.')
    (args.completed_pull/'exit_geometry.json').write_text(json.dumps(outcome,indent=2)+'\n')
    marked=cv2.imread(str(final/'rgb/002.png'))
    colours=((10,220,245),(10,220,245),(70,225,100),(70,225,100))
    for color,(x,y,w,h) in zip(colours,regions.values()):
        cv2.rectangle(marked,(x,y),(x+w,y+h),color,1)
    cv2.imwrite(str(args.completed_pull/'exit_geometry_rois.png'),marked)

    # Reconstruct the demonstrated body/TCP transform in the accepted round.
    # Archive the rear image before closure so a rear-only pose method can be
    # validated later against this matched physical setup.
    b=np.asarray(measured['current_frame']).copy()
    b[:3,3]=np.asarray(measured['rear_center_mm'])*.001
    before=commissioning/'20261208T084708.052637Z'
    accepted=commissioning/'20261208T084935.841789Z'
    tcp_before=from_wxyz(read(before/'result.json')['tcp'])
    tcp_after=from_wxyz(read(accepted/'result.json')['tcp'])
    reference=dict(scope='One accepted held grip as a body-frame reference. Rear-only pose application has not yet been validated.',
                   body_axes=['lateral_left','up','toward_battery_front'],
                   origin='rear shell centre from the RGB-D views of the same supported battery',
                   preclose_rear_capture=before.name,closed_rear_capture=accepted.name,
                   stopped_raw_grip=read(accepted/'result.json')['jaw']['position_raw'],
                   T_world_battery_used=b.tolist(),T_battery_tcp_confirmed=(inverse(b)@tcp_after).tolist(),
                   T_camera_battery_before_close=(inverse(tcp_before@hand)@b).tolist(),
                   T_world_tcp_before_close=tcp_before.tolist(),T_world_tcp_at_contact=tcp_after.tolist(),
                   visual_feedback='Operator accepted actual fit. Initial contact was slightly high and settled onto the lower shell.',
                   first_extraction_final_capture=args.completed_pull.name,
                   estimated_exit_gap_mm=gap)
    (args.completed_pull/'successful_rear_grip_reference.json').write_text(json.dumps(reference,indent=2)+'\n')
    print(json.dumps({k:v for k,v in outcome.items() if k!='region_measurements'},indent=2))


if __name__=='__main__':
    main()
